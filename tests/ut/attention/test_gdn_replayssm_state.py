# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-owned ReplaySSM coordinator and compact active-slot contract tests."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.attention.gdn_replayssm_state import (
    GDNReplaySSMCoordinator,
    clear_gdn_replayssm_registry,
    get_or_create_gdn_replayssm_state,
)


def _make_dummy_layer(prefix: str, vllm_config, *, num_k_heads: int = 8, num_v_heads: int = 16, tp_size: int = 1):
    return NS(
        prefix=prefix,
        vllm_config=vllm_config,
        tp_size=tp_size,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=128,
        head_v_dim=128,
    )


def _make_vllm_config(state_mode: str = "checkpoint", buffer_len: int = 16, max_num_seqs: int = 4):
    return NS(
        cache_config=NS(use_replayssm=True, replayssm_buffer_len=buffer_len),
        scheduler_config=NS(max_num_seqs=max_num_seqs),
        additional_config={"replayssm_config": {"state_mode": state_mode, "buffer_len": buffer_len}},
    )


def test_compact_active_slot_table_bounds_ring_memory_and_evicts_lru():
    coord = GDNReplaySSMCoordinator(
        num_kv_blocks=4096,
        buffer_len=16,
        max_active_slots=3,
        device=torch.device("cpu"),
    )
    assert coord.use_compact_map is True
    assert coord.num_buf_slots == 4  # null slot 0 + 3 active slots

    bufs = coord.map_slots_on_prefill(torch.tensor([0, 100, 200, 300], dtype=torch.int32))
    assert bufs[0].item() == 0
    assert sorted(bufs[1:].tolist()) == [1, 2, 3]
    assert coord.slot_to_buf[100].item() == bufs[1].item()

    # Touching slot 100 refreshes it; adding slot 400 must evict LRU slot 200.
    coord.map_slots_on_prefill(torch.tensor([100], dtype=torch.int32))
    evicted_buf = coord.slot_to_buf[200].item()
    new_bufs = coord.map_slots_on_prefill(torch.tensor([400], dtype=torch.int32))
    assert new_bufs[0].item() == evicted_buf
    assert coord.slot_to_buf[200].item() == 0
    assert coord.slot_to_buf[400].item() == evicted_buf


def test_shared_cross_layer_cursor_advances_once_per_step_and_wraps_at_L():
    coord = GDNReplaySSMCoordinator(
        num_kv_blocks=16,
        buffer_len=4,
        max_active_slots=16,
        device=torch.device("cpu"),
    )
    assert coord.use_compact_map is False

    idx = torch.tensor([0, 2, 5], dtype=torch.int32)
    for expected_wp, expected_fl in [(0, 0), (1, 0), (2, 0), (3, 1), (0, 0)]:
        snap_l0 = coord.advance_decode_step("layers.0", idx)
        snap_l1 = coord.advance_decode_step("layers.1", idx)
        snap_l2 = coord.advance_decode_step("layers.2", idx)
        assert snap_l1 is snap_l0 and snap_l2 is snap_l0
        assert snap_l0.buf_indices.tolist() == [0, 2, 5]
        assert snap_l0.write_pos.tolist() == [0, expected_wp, expected_wp]
        assert snap_l0.is_flush.tolist() == [0, expected_fl, expected_fl]

    # Resetting slot 2 leaves slot 5's cursor untouched.
    coord.reset_slots(torch.tensor([2], dtype=torch.int32))
    snap = coord.advance_decode_step("layers.0", idx)
    assert snap.write_pos.tolist() == [0, 0, 1]


@pytest.mark.parametrize(
    ("state_mode", "expect_int8"),
    [
        ("checkpoint", False),
        ("int8", True),
        ("decoupled", True),
    ],
)
def test_operator_registry_allocates_int8_buffers_only_when_requested_and_syncs_on_prefill(state_mode, expect_int8):
    clear_gdn_replayssm_registry()
    vcfg = _make_vllm_config(state_mode=state_mode, buffer_len=8, max_num_seqs=4)
    l0 = _make_dummy_layer("layers.0", vcfg)
    l1 = _make_dummy_layer("layers.1", vcfg)
    # Simulate a large hybrid KV pool (256 physical blocks >> max_num_seqs=4).
    ssm_state = torch.randn((256, 16, 128, 128), dtype=torch.float32) * 0.05

    st0 = get_or_create_gdn_replayssm_state(l0, ssm_state)
    st1 = get_or_create_gdn_replayssm_state(l1, ssm_state)
    assert st0.coordinator is st1.coordinator
    assert st0.coordinator.use_compact_map is True
    assert st0.d_cache.shape[0] == st0.coordinator.num_buf_slots < 256
    assert (st0.state_q is not None) is expect_int8
    assert (st0.state_scale is not None) is expect_int8

    # Prefill handoff maps compact slots, resets cursors, and quantizes INT8 read-copy.
    prefill_slots = torch.tensor([0, 42, 127], dtype=torch.int32)
    st0.on_prefill(ssm_state, prefill_slots)
    st1.on_prefill(ssm_state, prefill_slots)
    if expect_int8:
        assert st0.state_q is not None and st0.state_scale is not None
        b42 = st0.coordinator.slot_to_buf[42].item()
        assert b42 > 0
        recon = st0.state_q[b42].float() * st0.state_scale[b42].unsqueeze(-1)
        rel_err = (recon - ssm_state[42]).norm() / ssm_state[42].norm()
        assert rel_err.item() < 0.02

    clear_gdn_replayssm_registry()
