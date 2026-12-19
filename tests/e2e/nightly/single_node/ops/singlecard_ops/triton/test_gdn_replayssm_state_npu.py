# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend NPU E2E tests for operator-owned GDN ReplaySSM coordinator and state."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.attention.gdn_replayssm_state import (
    clear_gdn_replayssm_registry,
    gdn_replayssm_commit_spec,
    gdn_replayssm_on_prefill,
    gdn_replayssm_run_decode,
    gdn_replayssm_run_spec_verify,
    get_or_create_gdn_replayssm_state,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _ref_step(ssm_state, idx, mq, a, b, A_log, dt_bias, H, HV, K, V):
    B = mq.shape[0]
    ratio = HV // H
    q = mq[:, : H * K].view(B, H, K).float()
    k = mq[:, H * K : 2 * H * K].view(B, H, K).float()
    v = mq[:, 2 * H * K :].view(B, HV, V).float()
    q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * (K**-0.5)
    k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    q = q.repeat_interleave(ratio, dim=1)
    k = k.repeat_interleave(ratio, dim=1)
    alpha = (-A_log.exp() * F.softplus(a.float() + dt_bias)).exp()
    beta = b.float().sigmoid()
    out = torch.zeros((B, HV, V), device=mq.device, dtype=torch.float32)
    for i in range(B):
        s_id = int(idx[i].item())
        if s_id <= 0:
            continue
        s = ssm_state[s_id].float() * alpha[i, :, None, None]
        d = beta[i, :, None] * (v[i] - torch.einsum("hvk,hk->hv", s, k[i]))
        s = s + torch.einsum("hv,hk->hvk", d, k[i])
        ssm_state[s_id] = s.to(ssm_state.dtype)
        out[i] = torch.einsum("hvk,hk->hv", s, q[i])
    return out


@pytest.mark.parametrize("state_mode", ["checkpoint", "int8", "decoupled"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_gdn_replayssm_coordinator_multilayer_compact_slots_npu(state_mode, batch_size):
    """Verify multi-layer shared device cursors, B=1 BiShengHIR safety, and compact slots on NPU."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    clear_gdn_replayssm_registry()
    torch.manual_seed(11 + batch_size)

    H, HV, K, V, L = 4, 8, 128, 128, 8
    num_kv_blocks = 256  # Large hybrid KV pool >> max_num_seqs
    vcfg = NS(
        cache_config=NS(use_replayssm=True, replayssm_buffer_len=L),
        scheduler_config=NS(max_num_seqs=8),
        additional_config={
            "replayssm_config": {
                "state_mode": state_mode,
                "buffer_len": L,
                "max_compact_slots": 8,
            }
        },
    )

    layers = []
    states = []
    ref_states = []
    for li in range(2):
        A_log = torch.randn((HV,), device=device, dtype=torch.float32) * 0.2 - 2.0
        dt_bias = torch.randn((HV,), device=device, dtype=torch.float32) * 0.1
        layers.append(
            NS(
                prefix=f"model.layers.{li}.linear_attn",
                vllm_config=vcfg,
                tp_size=1,
                num_k_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
                A_log=A_log,
                dt_bias=dt_bias,
            )
        )
        s = torch.randn((num_kv_blocks, HV, V, K), device=device, dtype=torch.float32) * 0.05
        s[0].zero_()
        states.append(s)
        ref_states.append(s.clone())

    active_slots = torch.tensor([50 + i * 37 for i in range(batch_size)], device=device, dtype=torch.int32)
    for li in range(2):
        gdn_replayssm_on_prefill(layers[li], states[li], active_slots)

    st0 = get_or_create_gdn_replayssm_state(layers[0], states[0])
    st1 = get_or_create_gdn_replayssm_state(layers[1], states[1])
    assert st0.coordinator is st1.coordinator
    assert st0.coordinator.use_compact_map is True
    assert st0.coordinator.num_buf_slots == 9

    # Run 2 full periodic windows (2*L steps) across both layers.
    for _step in range(2 * L):
        for li in range(2):
            mq = torch.randn((batch_size, 2 * H * K + HV * V), device=device, dtype=torch.bfloat16) * 0.2
            a = torch.randn((batch_size, HV), device=device, dtype=torch.bfloat16) * 0.1
            b = torch.randn((batch_size, HV), device=device, dtype=torch.bfloat16) * 0.1
            out = gdn_replayssm_run_decode(layers[li], mq, a, b, states[li], active_slots, batch_size)
            ref = _ref_step(ref_states[li], active_slots, mq, a, b, layers[li].A_log, layers[li].dt_bias, H, HV, K, V)
            cos = F.cosine_similarity(out.squeeze(0).float().flatten(), ref.flatten(), dim=0).item()
            assert cos > (0.9999 if state_mode == "checkpoint" else 0.997), f"mode={state_mode} cos={cos}"

    # After 2*L exact flushes, checkpoint/decoupled ssm_state must match reference closely.
    if state_mode in ("checkpoint", "decoupled"):
        for li in range(2):
            for s_id in active_slots.tolist():
                rel = (states[li][s_id] - ref_states[li][s_id]).norm() / ref_states[li][s_id].norm()
                assert rel.item() < (0.01 if state_mode == "checkpoint" else 0.02)

    clear_gdn_replayssm_registry()


@pytest.mark.parametrize("state_mode", ["checkpoint", "int8", "decoupled"])
def test_gdn_replayssm_coordinator_spec_ring_multilayer_npu(state_mode):
    """Verify multi-layer circular-ring speculative verify + O(1) commit on compact slots."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    clear_gdn_replayssm_registry()
    torch.manual_seed(77)

    B, Q, H, HV, K, V, L = 4, 4, 4, 8, 128, 128, 16
    num_kv_blocks = 256
    vcfg = NS(
        cache_config=NS(use_replayssm=True, replayssm_buffer_len=L),
        scheduler_config=NS(max_num_seqs=8),
        additional_config={
            "replayssm_config": {
                "state_mode": state_mode,
                "buffer_len": L,
                "spec_circular_ring": True,
                "max_compact_slots": 8,
            }
        },
    )

    layers, states, ref_states = [], [], []
    for li in range(2):
        layers.append(
            NS(
                prefix=f"model.layers.{li}.linear_attn",
                vllm_config=vcfg,
                tp_size=1,
                num_k_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
                A_log=torch.randn((HV,), device=device, dtype=torch.float32) * 0.2 - 2.0,
                dt_bias=torch.randn((HV,), device=device, dtype=torch.float32) * 0.1,
            )
        )
        s = torch.randn((num_kv_blocks, HV, V, K), device=device, dtype=torch.float32) * 0.05
        s[0].zero_()
        states.append(s)
        ref_states.append(s.clone())

    active_slots = torch.tensor([31, 95, 160, 222], device=device, dtype=torch.int32)
    qsl = torch.arange(0, B + 1, device=device, dtype=torch.int32) * Q
    for li in range(2):
        gdn_replayssm_on_prefill(layers[li], states[li], active_slots)

    accept_schedule = [
        [3, 4, 1, 2],
        [4, 2, 4, 3],
        [2, 4, 3, 4],
        [4, 3, 4, 1],
        [3, 4, 2, 4],
        [4, 1, 4, 3],
    ]
    for acc_list in accept_schedule:
        acc_t = torch.tensor(acc_list, device=device, dtype=torch.int32)
        for li in range(2):
            mq = torch.randn((B * Q, 2 * H * K + HV * V), device=device, dtype=torch.bfloat16) * 0.2
            a = torch.randn((B * Q, HV), device=device, dtype=torch.bfloat16) * 0.1
            b = torch.randn((B * Q, HV), device=device, dtype=torch.bfloat16) * 0.1
            out = gdn_replayssm_run_spec_verify(layers[li], mq, a, b, states[li], qsl, active_slots, Q)

            # Reference: verify all Q tokens from current accepted checkpoint, then commit accepted prefix.
            ref_outs = []
            saved = ref_states[li].clone()
            for q_pos in range(Q):
                tok_idx = torch.arange(B, device=device) * Q + q_pos
                ref_outs.append(
                    _ref_step(
                        ref_states[li],
                        active_slots,
                        mq[tok_idx],
                        a[tok_idx],
                        b[tok_idx],
                        layers[li].A_log,
                        layers[li].dt_bias,
                        H,
                        HV,
                        K,
                        V,
                    )
                )
            ref_all = torch.stack(ref_outs, dim=1).reshape(B * Q, HV, V)
            cos = F.cosine_similarity(out.squeeze(0).float().flatten(), ref_all.flatten(), dim=0).item()
            assert cos > (0.9998 if state_mode == "checkpoint" else 0.995), f"spec mode={state_mode} cos={cos}"

            # Recompute exact accepted checkpoint in ref_states[li].
            ref_states[li].copy_(saved)
            for bi in range(B):
                s_id = active_slots[bi : bi + 1]
                for q_pos in range(acc_list[bi]):
                    tok = bi * Q + q_pos
                    _ref_step(
                        ref_states[li],
                        s_id,
                        mq[tok : tok + 1],
                        a[tok : tok + 1],
                        b[tok : tok + 1],
                        layers[li].A_log,
                        layers[li].dt_bias,
                        H,
                        HV,
                        K,
                        V,
                    )
        # Commit once across layers (leader layer advances shared circular-ring cursors in O(1)).
        for li in range(2):
            gdn_replayssm_commit_spec(layers[li], states[li], active_slots, acc_t, Q)

    clear_gdn_replayssm_registry()


def test_gdn_replayssm_coordinator_npugraph_capture_replay():
    """Verify multi-layer shared device cursors capture and replay inside torch.npu.NPUGraph."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    clear_gdn_replayssm_registry()
    torch.manual_seed(99)

    B, H, HV, K, V, L = 4, 4, 8, 128, 128, 8
    vcfg = NS(
        cache_config=NS(use_replayssm=True, replayssm_buffer_len=L),
        scheduler_config=NS(max_num_seqs=8),
        additional_config={"replayssm_config": {"state_mode": "checkpoint", "buffer_len": L, "max_compact_slots": 8}},
    )
    layers, states, ref_states = [], [], []
    for li in range(2):
        layers.append(
            NS(
                prefix=f"model.layers.{li}.linear_attn",
                vllm_config=vcfg,
                tp_size=1,
                num_k_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
                A_log=torch.randn((HV,), device=device, dtype=torch.float32) * 0.2 - 2.0,
                dt_bias=torch.randn((HV,), device=device, dtype=torch.float32) * 0.1,
            )
        )
        s = torch.randn((128, HV, V, K), device=device, dtype=torch.float32) * 0.05
        s[0].zero_()
        states.append(s)
        ref_states.append(s.clone())

    active_slots = torch.tensor([12, 45, 78, 101], device=device, dtype=torch.int32)
    for li in range(2):
        gdn_replayssm_on_prefill(layers[li], states[li], active_slots)

    # Static input/output buffers for NPUGraph capture & replay.
    static_mq = [torch.randn((B, 2 * H * K + HV * V), device=device, dtype=torch.bfloat16) * 0.2 for _ in range(2)]
    static_a = [torch.randn((B, HV), device=device, dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    static_b = [torch.randn((B, HV), device=device, dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    static_out = [torch.empty((1, B, HV, V), device=device, dtype=torch.bfloat16) for _ in range(2)]

    # Warmup kernels before capture, then reset cursors and restore initial states.
    for li in range(2):
        gdn_replayssm_run_decode(layers[li], static_mq[li], static_a[li], static_b[li], states[li], active_slots, B)
    torch.npu.synchronize()
    for li in range(2):
        states[li].copy_(ref_states[li])
        gdn_replayssm_on_prefill(layers[li], states[li], active_slots)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for li in range(2):
            static_out[li].copy_(
                gdn_replayssm_run_decode(
                    layers[li], static_mq[li], static_a[li], static_b[li], states[li], active_slots, B
                )
            )
    # Restore state/cursors after capture side effects, then replay L+2 steps across a flush boundary.
    for li in range(2):
        states[li].copy_(ref_states[li])
        gdn_replayssm_on_prefill(layers[li], states[li], active_slots)
    torch.npu.synchronize()

    for _step in range(L + 2):
        for li in range(2):
            static_mq[li].copy_(torch.randn_like(static_mq[li]) * 0.2)
            static_a[li].copy_(torch.randn_like(static_a[li]) * 0.1)
            static_b[li].copy_(torch.randn_like(static_b[li]) * 0.1)
        graph.replay()
        torch.npu.synchronize()
        for li in range(2):
            ref = _ref_step(
                ref_states[li],
                active_slots,
                static_mq[li],
                static_a[li],
                static_b[li],
                layers[li].A_log,
                layers[li].dt_bias,
                H,
                HV,
                K,
                V,
            )
            cos = F.cosine_similarity(static_out[li].squeeze(0).float().flatten(), ref.flatten(), dim=0).item()
            assert cos > 0.9999, f"NPUGraph replay step={_step} layer={li} cos={cos}"

    clear_gdn_replayssm_registry()
