# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Unified Periodic-Checkpoint ReplaySSM (Ascend C FastRing V2) framework wiring."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention.gdn_replayssm_state import (
    UnifiedReplaySSMCoordinator,
    compute_ascendc_ring_next_cursor,
    compute_ascendc_ring_step_state,
    ensure_ascendc_ring_op_available,
    gdn_replayssm_commit_spec,
    gdn_replayssm_on_prefill,
    gdn_replayssm_reset_slots_by_prefix,
    reset_gdn_replayssm_registry,
)
from vllm_ascend.models.qwen_gdn_recoverssm import (
    uses_gdn_periodic_replayssm,
    validate_qwen_gdn_periodic_replayssm,
)
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter


def _make_gdn_config(
    *,
    use_replayssm: bool = True,
    num_spec: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    mamba_ssm_cache_dtype: str = "float32",
    mamba_cache_dtype: str = "bfloat16",
    stochastic_rounding: bool = False,
    tp_size: int = 1,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
):
    hf = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        architectures=["Qwen3_5MoeForCausalLM"],
        linear_num_key_heads=num_k_heads,
        linear_num_value_heads=num_v_heads,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=dtype, hf_text_config=hf, hf_config=hf),
        cache_config=SimpleNamespace(
            use_replayssm=use_replayssm,
            mamba_ssm_cache_dtype=mamba_ssm_cache_dtype,
            mamba_cache_dtype=mamba_cache_dtype,
            use_kda_recoverssm=False,
        ),
        mamba_config=SimpleNamespace(enable_stochastic_rounding=stochastic_rounding),
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec) if num_spec > 0 else None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=None,
    )


def test_periodic_replayssm_config_routing(monkeypatch):
    cfg_normal = _make_gdn_config(use_replayssm=True, num_spec=0)
    cfg_spec = _make_gdn_config(use_replayssm=True, num_spec=3)
    cfg_off = _make_gdn_config(use_replayssm=False, num_spec=0)

    monkeypatch.delenv("VLLM_ASCEND_GDN_PERIODIC_REPLAYSSM", raising=False)
    assert uses_gdn_periodic_replayssm(cfg_normal) is True
    assert uses_gdn_periodic_replayssm(cfg_spec) is False
    assert uses_gdn_periodic_replayssm(cfg_off) is False

    monkeypatch.setenv("VLLM_ASCEND_GDN_PERIODIC_REPLAYSSM", "1")
    assert uses_gdn_periodic_replayssm(cfg_spec) is True


def test_validate_periodic_replayssm_checks():
    fake_profile = MagicMock()
    fake_profile.supports.return_value = False
    with patch("vllm_ascend.models.qwen_gdn_recoverssm.get_current_hardware_profile", return_value=fake_profile):
        validate_qwen_gdn_periodic_replayssm(_make_gdn_config(num_spec=0))
        validate_qwen_gdn_periodic_replayssm(_make_gdn_config(num_spec=3, mamba_ssm_cache_dtype="bfloat16"))

        with pytest.raises(ValueError, match="stochastic rounding"):
            validate_qwen_gdn_periodic_replayssm(_make_gdn_config(stochastic_rounding=True))
        with pytest.raises(ValueError, match="BF16 activations"):
            validate_qwen_gdn_periodic_replayssm(_make_gdn_config(dtype=torch.float16))
        with pytest.raises(ValueError, match="integral GQA"):
            validate_qwen_gdn_periodic_replayssm(_make_gdn_config(num_k_heads=3, num_v_heads=8))
        with pytest.raises(ValueError, match="num_speculative_tokens"):
            validate_qwen_gdn_periodic_replayssm(_make_gdn_config(num_spec=8))

    fake_profile.supports.return_value = True
    with patch("vllm_ascend.models.qwen_gdn_recoverssm.get_current_hardware_profile", return_value=fake_profile):
        with pytest.raises(ValueError, match="310P"):
            validate_qwen_gdn_periodic_replayssm(_make_gdn_config(num_spec=0))


def test_ascendc_op_lookup_and_coordinator_validation():
    fake_op = object()
    with patch("vllm_ascend.attention.gdn_replayssm_state._lookup_ascendc_ring_out_op", return_value=fake_op):
        assert ensure_ascendc_ring_op_available() is fake_op
    with patch("vllm_ascend.attention.gdn_replayssm_state._lookup_ascendc_ring_out_op", return_value=None):
        with pytest.raises(RuntimeError, match="npu_recurrent_gated_delta_rule_fast_ring_out"):
            ensure_ascendc_ring_op_available()
    with pytest.raises(ValueError, match="power of 2"):
        UnifiedReplaySSMCoordinator(ring_window=12)
    with pytest.raises(ValueError, match="max_compact_slots"):
        UnifiedReplaySSMCoordinator(max_compact_slots=1)


def test_two_bank_ring_cursor_boundary_and_spec_commit():
    L = 16
    raw = 0
    flushes = []
    # Normal Q=1 across 40 steps: steady-state 2-bank flush period is L-1 = 15
    for step in range(40):
        bank, pos, fl = compute_ascendc_ring_step_state(raw, 1, L)
        assert 0 <= pos < L
        if fl:
            flushes.append((step, bank, pos))
        raw = compute_ascendc_ring_next_cursor(raw, fl, 1, L)
        next_bank = 1 if raw >= L else 0
        next_pos = raw - next_bank * L
        assert 1 <= next_pos < L
        if fl:
            assert next_bank == 1 - bank and next_pos == 1

    assert flushes == [(15, 0, 15), (30, 1, 15)]

    # Speculative MTP3 (Q=4) with variable acceptances including 0..4 across bank swaps
    raw = 0
    for acc in [4, 4, 4, 3, 2, 0, 4, 4, 4, 4, 1, 4, 3]:
        bank, pos, fl = compute_ascendc_ring_step_state(raw, 4, L)
        assert pos + 4 <= L or fl == 1
        raw = compute_ascendc_ring_next_cursor(raw, fl, acc, L)
        next_bank = 1 if raw >= L else 0
        next_pos = raw - next_bank * L
        if fl:
            assert next_bank == 1 - bank and next_pos == acc
        else:
            assert next_bank == bank and next_pos == pos + acc


def test_multi_group_prefill_pd_reset_and_o1_commit_adapter():
    reset_gdn_replayssm_registry()
    state_g0 = torch.zeros((16, 4, 8, 8), dtype=torch.float32)
    state_g1 = torch.zeros((16, 4, 8, 8), dtype=torch.float32)
    meta_g0, meta_g1 = object(), object()
    layer_g0 = SimpleNamespace(
        prefix="model.layers.0.linear_attn",
        num_k_heads=2,
        num_v_heads=4,
        tp_size=1,
        head_k_dim=8,
        head_v_dim=8,
    )
    layer_g1 = SimpleNamespace(
        prefix="model.layers.10.linear_attn",
        num_k_heads=2,
        num_v_heads=4,
        tp_size=1,
        head_k_dim=8,
        head_v_dim=8,
    )

    gdn_replayssm_on_prefill(layer_g0, state_g0, torch.tensor([0, 3, 5], dtype=torch.int32), meta_g0)
    gdn_replayssm_on_prefill(layer_g1, state_g1, torch.tensor([2], dtype=torch.int32), meta_g1)

    # Simulate PD Decode (kv_consumer) recycling slot 3 via add_request after previous req finishes
    from vllm_ascend.attention import gdn_replayssm_state as rmod

    coord0 = rmod._GROUP_COORDS[rmod._PREFIX_TO_GROUP[layer_g0.prefix]]
    b3 = coord0.host_slot_map[3]
    coord0.ascendc_cursor[b3] = 23
    gdn_replayssm_reset_slots_by_prefix(layer_g0.prefix, [3])
    assert int(coord0.ascendc_cursor[b3].item()) == 0
    assert coord0.stats["pd_add_req_resets"] == 1

    # Verify gdn_recoverssm_commit skips heavy _triton_commit when use_periodic_replayssm=True
    plan = SimpleNamespace(
        commit_lens=torch.tensor([3, 2], dtype=torch.int32),
        state_commit_lens=torch.zeros(2, dtype=torch.int32),
        boundary_commit_lens=torch.zeros(2, dtype=torch.int32),
        final_state_indices=torch.zeros(2, dtype=torch.int32),
        boundary_state_indices=torch.zeros(2, dtype=torch.int32),
        boundary_recovery_lens=torch.zeros(2, dtype=torch.int32),
    )
    ref_cache = SimpleNamespace(
        conv=torch.zeros((16, 32, 4), dtype=torch.bfloat16),
        checkpoint=state_g0,
        checkpoint_base_addr=state_g0.data_ptr(),
        replay=torch.zeros((16, 4, 4, 17), dtype=torch.float32),
    )
    ctx = SimpleNamespace(
        layer_caches=(ref_cache,),
        commit_plan=plan,
        commit_layout=None,
        spec_query_len=4,
        conv_history_len=3,
        conv_shared_dim_stride=4,
        _conv_cache_address_stride_table=torch.zeros((4, 1), dtype=torch.int64),
        _state_commit_cache_address_stride_table=torch.zeros((2, 2, 1), dtype=torch.int64),
        first_layer_prefix=layer_g0.prefix,
        use_periodic_replayssm=True,
    )

    with (
        patch.object(gdn_recoverssm_adapter, "prepare_commit_plan") as m_plan,
        patch.object(gdn_recoverssm_adapter, "compact_conv_state") as m_conv,
        patch.object(gdn_recoverssm_adapter, "_triton_commit") as m_heavy,
        patch("vllm_ascend.attention.gdn_replayssm_state.gdn_replayssm_commit_spec") as m_o1,
    ):
        gdn_recoverssm_adapter.gdn_recoverssm_commit(
            ctx,
            torch.tensor([2, 1], dtype=torch.int32),
            torch.tensor([3, 5], dtype=torch.int32),
            torch.tensor([0, 4, 8], dtype=torch.int32),
            request_indices=None,
            block_table=None,
            num_computed_tokens=None,
            mamba_block_size=None,
            commit_conv=True,
        )
        m_plan.assert_called_once()
        m_conv.assert_called_once()
        m_o1.assert_called_once()
        m_heavy.assert_not_called()

    gdn_replayssm_commit_spec(
        "nonexistent.layer", 0, torch.tensor([1], dtype=torch.int32), torch.tensor([1], dtype=torch.int32), 4
    )
    reset_gdn_replayssm_registry()
