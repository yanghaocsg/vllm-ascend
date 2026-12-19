# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card Ascend NPU parity tests for circular-ring GDN ReplaySSM spec decode."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.gdn.gdn_replayssm_spec import (  # noqa: E402
    commit_gdn_replayssm_spec,
    gdn_replayssm_spec_decode,
    reset_gdn_replayssm_spec_cursors,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402


def _ref_spec_step_fp64(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    qsl: torch.Tensor,
    ssm_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
) -> torch.Tensor:
    T = mixed_qkv.shape[0]
    B = qsl.shape[0] - 1
    ratio = HV // H
    q = mixed_qkv[:, : H * K].view(T, H, K).double()
    k = mixed_qkv[:, H * K : 2 * H * K].view(T, H, K).double()
    v = mixed_qkv[:, 2 * H * K :].view(T, HV, V).double()
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = -torch.exp(A_log.double()) * F.softplus(a.double() + dt_bias.double())
    alpha = torch.exp(g)
    beta = torch.sigmoid(b.double())

    out = torch.zeros((T, HV, V), dtype=torch.float64)
    for n in range(B):
        slot = int(ssm_indices[n].item())
        bos, eos = int(qsl[n].item()), int(qsl[n + 1].item())
        if slot <= 0:
            continue
        acc = int(num_accepted[n].item())
        s_cur = state[slot].clone()
        s_committed = s_cur.clone()
        for idx_s, tok in enumerate(range(bos, eos)):
            for hv in range(HV):
                h = hv // ratio
                s_hv = s_cur[hv] * alpha[tok, hv]
                d = beta[tok, hv] * (v[tok, hv] - s_hv @ k[tok, h])
                s_hv = s_hv + torch.outer(d, k[tok, h])
                s_cur[hv] = s_hv
                out[tok, hv] = s_hv @ q[tok, h]
            if idx_s + 1 == acc:
                s_committed = s_cur.clone()
        state[slot] = s_committed
    return out


@pytest.mark.parametrize("state_dtype,use_cube_bmm,use_compact_buf", [
    (torch.float32, True, False),
    (torch.bfloat16, True, True),
    (torch.float32, False, True),
])
def test_gdn_replayssm_spec_partial_accept_and_wraparound(state_dtype, use_cube_bmm, use_compact_buf):
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    torch.manual_seed(123)

    B, H, HV, K, V = 6, 4, 8, 128, 128
    L = 16
    max_spec_len = 4  # MTP K=3
    slots = B + 6
    buf_slots = (B + 2) if use_compact_buf else slots

    backing = torch.zeros((slots, HV * V * K + 128), device=device, dtype=state_dtype)
    state = backing[:, : HV * V * K].view(slots, HV, V, K)
    state[1 : B + 2].normal_(0, 0.05)
    ref_state = state.cpu().double().clone()

    d_cache = torch.zeros((buf_slots, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((buf_slots, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((buf_slots, HV, L), device=device, dtype=torch.float32)

    wp = torch.zeros((buf_slots,), device=device, dtype=torch.int32)
    cbase = torch.zeros((buf_slots,), device=device, dtype=torch.int32)
    ifl = torch.zeros((buf_slots,), device=device, dtype=torch.int8)

    ssm_idx = torch.arange(2, B + 2, device=device, dtype=torch.int32)
    ssm_idx[-1] = 0
    buf_idx = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    buf_idx[-1] = 0

    reset_gdn_replayssm_spec_cursors(
        wp, cbase, ifl, torch.ones(B, device=device, dtype=torch.int32), buf_idx,
        max_cache_len=L, max_spec_len=max_spec_len,
    )

    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.3 - 1.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.2
    scale = K**-0.5

    # Run 12 speculative verify steps with varying partial acceptances (crossing multiple L=16 flushes + wraparound!)
    accept_schedule = [
        [1, 2, 3, 4, 2, 1],
        [4, 1, 2, 3, 4, 1],
        [2, 4, 1, 2, 3, 1],
        [3, 3, 4, 1, 2, 1],
        [4, 4, 3, 4, 4, 1],
        [1, 2, 2, 3, 1, 1],
        [3, 4, 4, 2, 3, 1],
        [2, 1, 3, 4, 2, 1],
        [4, 3, 2, 1, 4, 1],
        [3, 2, 4, 3, 2, 1],
        [2, 4, 1, 4, 3, 1],
        [1, 3, 3, 2, 4, 1],
    ]
    qsl = torch.arange(0, B + 1, device=device, dtype=torch.int32) * max_spec_len
    T = B * max_spec_len

    for step, acc_list in enumerate(accept_schedule):
        mixed_qkv = torch.randn(T, 2 * H * K + HV * V, device=device, dtype=torch.bfloat16) * 0.2
        a = torch.randn(T, HV, device=device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(T, HV, device=device, dtype=torch.bfloat16) * 0.2
        out = torch.empty((T, HV, V), device=device, dtype=torch.bfloat16)
        nacc = torch.tensor(acc_list, device=device, dtype=torch.int32)

        gdn_replayssm_spec_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            checkpoint_state=state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            out=out,
            query_start_loc=qsl,
            ssm_state_indices=ssm_idx,
            buf_state_indices=buf_idx if use_compact_buf else None,
            write_pos=wp,
            cache_base=cbase,
            is_flush=ifl,
            max_cache_len=L,
            max_spec_len=max_spec_len,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            launch_mode="both",
            use_cube_bmm_flush=use_cube_bmm,
        )
        commit_gdn_replayssm_spec(
            wp, cbase, ifl, nacc, buf_idx if use_compact_buf else ssm_idx,
            max_cache_len=L, max_spec_len=max_spec_len,
        )
        ref_out = _ref_spec_step_fp64(
            mixed_qkv.cpu(), a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu(),
            ref_state, qsl.cpu(), ssm_idx.cpu(), nacc.cpu(), H, HV, K, V, scale,
        )
        assert (out[(B - 1) * max_spec_len :] == 0).all()
        tol = 3.5e-2 if state_dtype == torch.bfloat16 else 2e-2
        torch.testing.assert_close(out.cpu().double(), ref_out, atol=tol, rtol=tol)

    assert (backing[:, HV * V * K :] == 0).all()
