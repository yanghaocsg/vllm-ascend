# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone single-card Atlas A3 NPU operator parity tests for RecurrentGatedDeltaRuleFastRing (V2).

Exercises ``torch.ops._C_ascend.npu_recurrent_gated_delta_rule_fast_ring_out`` directly
with zero dependency on model/framework integration, covering:
  - Standard decode (Q=1, TilingKey 2/3): 40 steps crossing 2.5x L=16 2-bank flush windows
  - Speculative decode (MTP3 Q=4, TilingKey 0/1): 16 steps with variable acceptance 1..4
  - Both FP32 and BF16 persistent checkpoint states against an exact FP64 serial golden.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


def _lookup_fast_ring_out_op():
    for ns_name in ("_C_ascend", "custom"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None:
            op = getattr(ns, "npu_recurrent_gated_delta_rule_fast_ring_out", None)
            if op is not None:
                return op
    return None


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


@pytest.mark.parametrize("seq_len", [1, 4])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_gated_delta_rule_fast_ring_parity_npu(seq_len: int, state_dtype: torch.dtype):
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU required")
    op = _lookup_fast_ring_out_op()
    if op is None:
        pytest.skip("RecurrentGatedDeltaRuleFastRing Ascend C operator not built in this environment")

    device = torch.device("npu:0")
    torch.manual_seed(2026 + seq_len)
    B, H, HV, K, V, L = 8, 16, 32, 128, 128, 16
    steps = 40 if seq_len == 1 else 16
    scale = K**-0.5

    A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.4 - 2.0
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device) * 0.3
    init_state_cpu = torch.randn(B, HV, V, K, dtype=torch.float32) * 0.05

    state_pool = torch.zeros((B + 2, HV, V, K), dtype=state_dtype, device=device)
    state_indices = torch.arange(1, B + 1, dtype=torch.int32, device=device)
    buf_indices = state_indices.clone()
    state_pool[state_indices.long()] = init_state_cpu.to(device=device, dtype=state_dtype)

    d_cache = torch.zeros((B + 2, HV, 2 * L, V), dtype=torch.float16, device=device)
    k_cache = torch.zeros((B + 2, H, 2 * L, K), dtype=torch.float16, device=device)
    g_cache = torch.ones((B + 2, HV, 2 * L), dtype=torch.float32, device=device)
    actual_seq_lens = torch.full((B,), seq_len, dtype=torch.int32, device=device)
    out = torch.empty((B * seq_len, HV, V), dtype=torch.bfloat16, device=device)

    cursors = [0] * B
    ref_state = init_state_cpu.double()

    for step in range(steps):
        q = torch.randn(B * seq_len, H, K, dtype=torch.bfloat16, device=device) * 0.5
        k = torch.randn(B * seq_len, H, K, dtype=torch.bfloat16, device=device) * 0.5
        v = torch.randn(B * seq_len, HV, V, dtype=torch.bfloat16, device=device) * 0.5
        a = torch.randn(B * seq_len, HV, dtype=torch.bfloat16, device=device) * 0.5
        b = torch.randn(B * seq_len, HV, dtype=torch.bfloat16, device=device) * 0.5
        accepted = [1] * B if seq_len == 1 else [((step + bi) % seq_len) + 1 for bi in range(B)]

        wp_list, fl_list = [], []
        for bi in range(B):
            raw = cursors[bi]
            bank = 1 if raw >= L else 0
            pos = raw - bank * L
            fl = 1 if (pos + seq_len) >= L else 0
            wp_list.append(raw)
            fl_list.append(fl)

        wp_t = torch.tensor(wp_list, dtype=torch.int32, device=device)
        fl_t = torch.tensor(fl_list, dtype=torch.int32, device=device)

        op(
            q, k, v, b,
            state_pool, d_cache, k_cache, g_cache,
            actual_seq_lens, state_indices, buf_indices, wp_t, fl_t, out,
            g=None, a=a, A_log=A_log, dt_bias=dt_bias,
            scale_value=float(scale),
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            seq_len_mode=0,
            null_block_id=0,
        )

        # Advance 2-bank ping-pong cursors in O(1)
        for bi in range(B):
            raw = cursors[bi]
            bank = 1 if raw >= L else 0
            pos = raw - bank * L
            if fl_list[bi]:
                cursors[bi] = (1 - bank) * L + accepted[bi]
            else:
                cursors[bi] = bank * L + pos + accepted[bi]

        ref_out, ref_state = _golden_step_fp64(
            q.view(B, seq_len, H, K).cpu(),
            k.view(B, seq_len, H, K).cpu(),
            v.view(B, seq_len, HV, V).cpu(),
            a.view(B, seq_len, HV).cpu(),
            b.view(B, seq_len, HV).cpu(),
            A_log.cpu(),
            dt_bias.cpu(),
            ref_state,
            scale,
            accepted,
        )
        cos = F.cosine_similarity(out.float().cpu().reshape(-1), ref_out.float().reshape(-1), dim=0).item()
        assert cos >= 0.999
