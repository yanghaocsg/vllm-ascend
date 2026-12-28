# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card Atlas A3 NPU parity tests for Unified Periodic-Checkpoint ReplaySSM (V2).

Covers BOTH standard decode (Q=1, 40 steps crossing 2.5x L=16 flush cycles) and
speculative decode (MTP3 Q=4, 16 steps with variable acceptance 1..4 across 3+
bank-0/bank-1 flush cycles) in both FP32 and BF16 checkpoint precisions, against
an exact FP64 serial mathematical golden reference.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.attention.gdn_replayssm_state import (
    UnifiedReplaySSMCoordinator,
    _lookup_ascendc_ring_out_op,
)


def _l2norm_fp64(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _golden_step_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    scale: float,
    accepted: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    B, Q, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    ratio = HV // H

    qf = _l2norm_fp64(q.double()) * scale
    kf = _l2norm_fp64(k.double())
    vf = v.double()
    af = a.double()
    bf = torch.sigmoid(b.double())
    al = A_log.double()
    dt = dt_bias.double()

    outs = torch.zeros((B, Q, HV, V), dtype=torch.float64)
    new_states = state.clone()
    for bi in range(B):
        S = state[bi].clone()
        acc = accepted[bi]
        committed = S.clone()
        for t in range(Q):
            x = af[bi, t] + dt
            sp = torch.where(x <= 20.0, torch.log1p(torch.exp(torch.clamp(x, max=20.0))), x)
            decay = torch.exp(-torch.exp(al) * sp)
            S = S * decay[:, None, None]

            k_t = kf[bi, t].repeat_interleave(ratio, dim=0)
            q_t = qf[bi, t].repeat_interleave(ratio, dim=0)
            v_t = vf[bi, t]
            beta_t = bf[bi, t]

            proj = torch.einsum("hvk,hk->hv", S, k_t)
            delta = beta_t[:, None] * (v_t - proj)
            S = S + torch.einsum("hv,hk->hvk", delta, k_t)
            outs[bi, t] = torch.einsum("hvk,hk->hv", S, q_t)
            if t + 1 == acc:
                committed = S.clone()
        new_states[bi] = committed
    return outs, new_states


@pytest.mark.parametrize("backend", ["triton", "ascendc_ring"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_unified_replayssm_normal_decode_parity_npu(backend: str, state_dtype: torch.dtype):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU required")
    if backend == "ascendc_ring" and _lookup_ascendc_ring_out_op() is None:
        pytest.skip("Ascend C FastRing operator not built in this environment")

    device = torch.device("npu:0")
    torch.manual_seed(2026)
    B, H, HV, K, V, steps = 8, 16, 32, 128, 128, 40
    scale = K**-0.5

    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.4 - 2.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.3
    init_state_cpu = torch.randn(B, HV, V, K, dtype=torch.float32) * 0.05

    state_pool = torch.zeros((B + 2, HV, V, K), dtype=state_dtype, device=device)
    state_indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    state_pool[state_indices.long()] = init_state_cpu.to(device=device, dtype=state_dtype)

    coord = UnifiedReplaySSMCoordinator(backend=backend, ring_window=16, max_compact_slots=32, null_block_id=0)
    ref_state = init_state_cpu.double()

    for _ in range(steps):
        mq = torch.randn(B, 2 * H * K + HV * V, dtype=torch.bfloat16, device=device) * 0.5
        a = torch.randn(B, HV, dtype=torch.bfloat16, device=device) * 0.5
        b = torch.randn(B, HV, dtype=torch.bfloat16, device=device) * 0.5

        out = coord.forward_normal_decode(
            "layer0",
            mixed_qkv=mq,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_state=state_pool,
            state_indices=state_indices,
            num_k_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            scale=scale,
        )
        q_dim = H * K
        ref_out, ref_state = _golden_step_fp64(
            mq[:, :q_dim].view(B, 1, H, K).cpu(),
            mq[:, q_dim : 2 * q_dim].view(B, 1, H, K).cpu(),
            mq[:, 2 * q_dim :].view(B, 1, HV, V).cpu(),
            a.view(B, 1, HV).cpu(),
            b.view(B, 1, HV).cpu(),
            A_log.cpu(),
            dt_bias.cpu(),
            ref_state,
            scale,
            [1] * B,
        )
        cos = F.cosine_similarity(out.float().cpu().reshape(-1), ref_out.squeeze(1).float().reshape(-1), dim=0).item()
        assert cos >= 0.999


@pytest.mark.parametrize("backend", ["triton", "ascendc_ring"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_unified_replayssm_mtp3_spec_parity_npu(backend: str, state_dtype: torch.dtype):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU required")
    if backend == "ascendc_ring" and _lookup_ascendc_ring_out_op() is None:
        pytest.skip("Ascend C FastRing operator not built in this environment")

    device = torch.device("npu:0")
    torch.manual_seed(2027)
    B, Q, H, HV, K, V, steps = 8, 4, 16, 32, 128, 128, 16
    scale = K**-0.5

    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.4 - 2.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.3
    init_state_cpu = torch.randn(B, HV, V, K, dtype=torch.float32) * 0.05

    state_pool = torch.zeros((B + 2, HV, V, K), dtype=state_dtype, device=device)
    state_indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    state_pool[state_indices.long()] = init_state_cpu.to(device=device, dtype=state_dtype)
    qsl = torch.arange(0, (B + 1) * Q, Q, dtype=torch.int32, device=device)

    coord = UnifiedReplaySSMCoordinator(backend=backend, ring_window=16, max_compact_slots=32, null_block_id=0)
    ref_state = init_state_cpu.double()

    for step in range(steps):
        mq = torch.randn(B * Q, 2 * H * K + HV * V, dtype=torch.bfloat16, device=device) * 0.5
        a = torch.randn(B * Q, HV, dtype=torch.bfloat16, device=device) * 0.5
        b = torch.randn(B * Q, HV, dtype=torch.bfloat16, device=device) * 0.5
        accepted = [((step + bi) % Q) + 1 for bi in range(B)]

        out = coord.forward_spec_verify(
            "layer0",
            mixed_qkv=mq,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            checkpoint_state=state_pool,
            query_start_loc=qsl,
            state_indices=state_indices,
            max_spec_len=Q,
            num_k_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            scale=scale,
        )
        coord.commit_spec(
            torch.tensor(accepted, dtype=torch.int32, device=device),
            state_indices=state_indices,
            max_spec_len=Q,
        )

        q_dim = H * K
        ref_out, ref_state = _golden_step_fp64(
            mq[:, :q_dim].view(B, Q, H, K).cpu(),
            mq[:, q_dim : 2 * q_dim].view(B, Q, H, K).cpu(),
            mq[:, 2 * q_dim :].view(B, Q, HV, V).cpu(),
            a.view(B, Q, HV).cpu(),
            b.view(B, Q, HV).cpu(),
            A_log.cpu(),
            dt_bias.cpu(),
            ref_state,
            scale,
            accepted,
        )
        cos = F.cosine_similarity(out.float().cpu().reshape(-1), ref_out.float().reshape(-1), dim=0).item()
        assert cos >= 0.999
