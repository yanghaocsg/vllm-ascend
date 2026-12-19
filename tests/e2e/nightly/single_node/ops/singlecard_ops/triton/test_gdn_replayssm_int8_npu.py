# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card Ascend NPU parity & slow-decay anti-drift tests for INT8/Decoupled GDN ReplaySSM."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.gdn.gdn_replayssm_int8 import (  # noqa: E402
    commit_gdn_replayssm_spec,
    dequantize_gdn_state_int8,
    gdn_replayssm_int8_decode,
    gdn_replayssm_spec_int8_decode,
    quantize_gdn_state_int8,
)
from vllm_ascend.ops.triton.gdn.gdn_replayssm_spec import reset_gdn_replayssm_spec_cursors  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402


def _gdn_ref_step_fp64(mixed_qkv, a, b, A_log, dt_bias, state, idx, H, HV, K, V, scale):
    B = mixed_qkv.shape[0]
    ratio = HV // H
    q = mixed_qkv[:, : H * K].view(B, H, K).double()
    k = mixed_qkv[:, H * K : 2 * H * K].view(B, H, K).double()
    v = mixed_qkv[:, 2 * H * K :].view(B, HV, V).double()
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = -torch.exp(A_log.double()) * F.softplus(a.double() + dt_bias.double())
    alpha = torch.exp(g)
    beta = torch.sigmoid(b.double())
    out = torch.zeros((B, HV, V), dtype=torch.float64)
    for n in range(B):
        s_id = int(idx[n].item())
        if s_id <= 0:
            continue
        for hv in range(HV):
            h = hv // ratio
            s = state[s_id, hv] * alpha[n, hv]
            d = beta[n, hv] * (v[n, hv] - s @ k[n, h])
            s = s + torch.outer(d, k[n, h])
            state[s_id, hv] = s
            out[n, hv] = s @ q[n, h]
    return out


@pytest.mark.parametrize("anchor_dtype", [None, torch.float32, torch.bfloat16, torch.float16])
def test_gdn_replayssm_int8_slow_decay_anti_drift(anchor_dtype):
    """Verify 64-step (4x L=16 flushes) accuracy under Qwen4-like slow-decay alpha_0 >= 0.99 heads."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    torch.manual_seed(7)

    B, H, HV, K, V, L = 4, 4, 8, 128, 128, 16
    slots = B + 2
    init_fp32 = torch.randn((slots, HV, V, K), device=device, dtype=torch.float32) * 0.1
    ref_state = init_fp32.cpu().double().clone()

    state_q, state_sc = quantize_gdn_state_int8(init_fp32)
    state_anchor = init_fp32.to(anchor_dtype).clone() if anchor_dtype is not None else None
    d_cache = torch.zeros((slots, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((slots, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((slots, HV, L), device=device, dtype=torch.float32)

    # Slow-decay regime mimicking Qwen4-35B-A3B's 35.6% heads with alpha_0 >= 0.99!
    A_log = torch.full((HV,), -5.0, device=device, dtype=torch.float32)
    dt_bias = torch.zeros((HV,), device=device, dtype=torch.float32)
    idx = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    scale = K**-0.5

    cos_sims = []
    for step in range(4 * L):
        mixed_qkv = torch.randn((B, 2 * H * K + HV * V), device=device, dtype=torch.bfloat16) * 0.2
        a = torch.randn((B, HV), device=device, dtype=torch.bfloat16) * 0.2
        b = torch.randn((B, HV), device=device, dtype=torch.bfloat16) * 0.2
        wp = torch.full((B,), step % L, device=device, dtype=torch.int32)
        ifl = torch.full((B,), 1 if (step % L) == (L - 1) else 0, device=device, dtype=torch.int8)
        out = torch.empty((B, HV, V), device=device, dtype=torch.bfloat16)

        gdn_replayssm_int8_decode(
            mixed_qkv, a, b, A_log, dt_bias,
            state_q, state_sc, d_cache, k_cache, g_cache,
            out, idx, wp, ifl, scale=scale,
            state_anchor=state_anchor, seed=12345 + step,
        )
        ref_out = _gdn_ref_step_fp64(
            mixed_qkv.cpu(), a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu(),
            ref_state, idx.cpu(), H, HV, K, V, scale,
        )
        cos = F.cosine_similarity(out.cpu().float().flatten(), ref_out.float().flatten(), dim=0).item()
        cos_sims.append(cos)

    assert min(cos_sims) > 0.999, f"anchor={anchor_dtype}: min cos_sim={min(cos_sims)}"
    # Decoupled high-precision anchor eliminates cumulative state drift!
    if state_anchor is not None:
        final_st = state_anchor[1 : B + 1].cpu().double()
        ref_st = ref_state[1 : B + 1]
        rel_l2 = (final_st - ref_st).norm().item() / ref_st.norm().item()
        max_rel = 0.01 if anchor_dtype == torch.float32 else 0.025
        assert rel_l2 < max_rel, f"anchor={anchor_dtype}: final state rel_l2={rel_l2}"
    else:
        final_st = dequantize_gdn_state_int8(state_q[1 : B + 1], state_sc[1 : B + 1]).cpu().double()
        ref_st = ref_state[1 : B + 1]
        st_cos = F.cosine_similarity(final_st.float().flatten(), ref_st.float().flatten(), dim=0).item()
        assert st_cos > 0.999, f"compact INT8+SR state cos={st_cos}"


@pytest.mark.parametrize("use_cube_bmm,use_anchor", [(True, False), (False, False), (True, True)])
def test_gdn_replayssm_spec_int8_parity(use_cube_bmm, use_anchor):
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    torch.manual_seed(99)

    B, H, HV, K, V, L, max_spec_len = 4, 4, 8, 128, 128, 16, 4
    slots = B + 4
    buf_slots = B + 2
    init_fp32 = torch.randn((slots, HV, V, K), device=device, dtype=torch.float32) * 0.05
    ref_state = init_fp32.cpu().double().clone()

    ssm_idx = torch.arange(2, B + 2, device=device, dtype=torch.int32)
    buf_idx = torch.arange(1, B + 1, device=device, dtype=torch.int32)

    state_q = torch.zeros((buf_slots, HV, V, K), device=device, dtype=torch.int8)
    state_sc = torch.ones((buf_slots, HV, V), device=device, dtype=torch.float32)
    sq_init, sc_init = quantize_gdn_state_int8(init_fp32[ssm_idx.long()])
    state_q[buf_idx.long()] = sq_init
    state_sc[buf_idx.long()] = sc_init

    state_anchor = init_fp32.clone() if use_anchor else None
    d_cache = torch.zeros((buf_slots, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((buf_slots, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((buf_slots, HV, L), device=device, dtype=torch.float32)
    wp = torch.zeros((buf_slots,), device=device, dtype=torch.int32)
    cbase = torch.zeros((buf_slots,), device=device, dtype=torch.int32)
    ifl = torch.zeros((buf_slots,), device=device, dtype=torch.int8)
    reset_gdn_replayssm_spec_cursors(
        wp, cbase, ifl, torch.ones(B, device=device, dtype=torch.int32), buf_idx,
        max_cache_len=L, max_spec_len=max_spec_len,
    )

    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.2 - 1.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.1
    qsl = torch.arange(0, B + 1, device=device, dtype=torch.int32) * max_spec_len
    T = B * max_spec_len
    scale = K**-0.5

    for step in range(8):
        mixed_qkv = torch.randn((T, 2 * H * K + HV * V), device=device, dtype=torch.bfloat16) * 0.2
        a = torch.randn((T, HV), device=device, dtype=torch.bfloat16) * 0.2
        b = torch.randn((T, HV), device=device, dtype=torch.bfloat16) * 0.2
        out = torch.empty((T, HV, V), device=device, dtype=torch.bfloat16)
        nacc = torch.tensor([1 + ((step + i) % 4) for i in range(B)], device=device, dtype=torch.int32)

        gdn_replayssm_spec_int8_decode(
            mixed_qkv, a, b, A_log, dt_bias,
            state_q, state_sc, d_cache, k_cache, g_cache,
            out, qsl, ssm_idx, wp, cbase, ifl,
            max_cache_len=L, max_spec_len=max_spec_len, scale=scale,
            use_cube_bmm_flush=use_cube_bmm, state_anchor=state_anchor,
            buf_state_indices=buf_idx, seed=1000 + step,
        )
        commit_gdn_replayssm_spec(
            wp, cbase, ifl, nacc, buf_idx, max_cache_len=L, max_spec_len=max_spec_len,
        )

        # Sequential FP64 reference with partial accept
        ratio = HV // H
        q = mixed_qkv.cpu()[:, : H * K].view(T, H, K).double()
        k = mixed_qkv.cpu()[:, H * K : 2 * H * K].view(T, H, K).double()
        v = mixed_qkv.cpu()[:, 2 * H * K :].view(T, HV, V).double()
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        g = -torch.exp(A_log.cpu().double()) * F.softplus(a.cpu().double() + dt_bias.cpu().double())
        alpha = torch.exp(g)
        beta = torch.sigmoid(b.cpu().double())
        ref_out = torch.zeros((T, HV, V), dtype=torch.float64)
        for n in range(B):
            sid = int(ssm_idx[n].item())
            bos, eos = int(qsl[n].item()), int(qsl[n + 1].item())
            acc = int(nacc[n].item())
            s_cur = ref_state[sid].clone()
            s_com = s_cur.clone()
            for idx_s, tok in enumerate(range(bos, eos)):
                for hv in range(HV):
                    h = hv // ratio
                    s_hv = s_cur[hv] * alpha[tok, hv]
                    d = beta[tok, hv] * (v[tok, hv] - s_hv @ k[tok, h])
                    s_hv = s_hv + torch.outer(d, k[tok, h])
                    s_cur[hv] = s_hv
                    ref_out[tok, hv] = s_hv @ q[tok, h]
                if idx_s + 1 == acc:
                    s_com = s_cur.clone()
            ref_state[sid] = s_com

        cos = F.cosine_similarity(out.cpu().float().flatten(), ref_out.float().flatten(), dim=0).item()
        assert cos > 0.999, f"step={step}, cube={use_cube_bmm}, anchor={use_anchor}: cos={cos}"
