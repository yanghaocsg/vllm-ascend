# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration and routing boundary tests for Qwen GDN Periodic ReplaySSM."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models import qwen_gdn_recoverssm as cfg_mod


def _make_standard_config(
    *,
    model_type: str = "qwen3_5_moe_text",
    architectures: list[str] | None = None,
    num_spec: int | None = 0,
    use_replayssm: bool = True,
    buffer_len: int | None = None,
    additional_config: dict | None = None,
):
    if architectures is None:
        architectures = ["Qwen3_5MoeForCausalLM"]
    cache = NS(
        use_replayssm=use_replayssm,
        use_kda_recoverssm=False,
        enable_prefix_caching=False,
        mamba_ssm_cache_dtype="auto",
        mamba_cache_dtype="auto",
    )
    if buffer_len is not None:
        cache.replayssm_buffer_len = buffer_len
    return NS(
        model_config=NS(
            dtype=torch.bfloat16,
            hf_config=NS(architectures=architectures),
            hf_text_config=NS(
                model_type=model_type,
                linear_num_key_heads=16,
                linear_num_value_heads=32,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        speculative_config=None if num_spec is None else NS(method="mtp", num_speculative_tokens=num_spec),
        cache_config=cache,
        mamba_config=NS(enable_stochastic_rounding=False),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        kv_transfer_config=None,
        additional_config=additional_config,
    )


@pytest.mark.parametrize(
    ("model_type", "architectures"),
    [
        ("qwen3_5_text", ["Qwen3_5ForCausalLM"]),
        ("qwen3_5_moe_text", ["Qwen3_5MoeForCausalLM"]),
        ("qwen3_next", ["Qwen3NextForCausalLM"]),
        ("qwen4_exp_text", ["Qwen4ExpForCausalLM"]),
        ("qwen4_moe_text", ["Qwen4MoeForConditionalGeneration"]),
    ],
)
@pytest.mark.parametrize("num_spec", [None, 0])
def test_standard_decode_routes_to_periodic_replayssm_and_keeps_2page_layout(model_type, architectures, num_spec):
    cfg = _make_standard_config(model_type=model_type, architectures=architectures, num_spec=num_spec)
    assert cfg_mod.uses_gdn_periodic_replayssm(cfg) is True
    assert cfg_mod._uses_gdn_recoverssm(cfg) is False
    cfg_mod.validate_qwen_gdn_periodic_replayssm(cfg)
    assert len(cfg_mod.gdn_mamba_state_shape_from_config(cfg)) == 2
    assert len(cfg_mod.gdn_mamba_state_dtype_from_config(cfg)) == 2


def test_speculative_default_stays_recoverssm_unless_circular_ring_opted_in():
    cfg_rec = _make_standard_config(num_spec=4)
    assert cfg_mod._uses_gdn_recoverssm(cfg_rec) is True
    assert cfg_mod.uses_gdn_periodic_replayssm(cfg_rec) is False
    assert len(cfg_mod.gdn_mamba_state_shape_from_config(cfg_rec)) == 3

    cfg_ring = _make_standard_config(
        num_spec=4,
        additional_config={"replayssm_config": {"spec_circular_ring": True, "buffer_len": 16, "state_mode": "int8"}},
    )
    assert cfg_mod.uses_gdn_periodic_replayssm(cfg_ring) is True
    assert cfg_mod._uses_gdn_recoverssm(cfg_ring) is False
    cfg_mod.validate_qwen_gdn_periodic_replayssm(cfg_ring)
    assert len(cfg_mod.gdn_mamba_state_shape_from_config(cfg_ring)) == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"additional_config": {"replayssm_config": {"buffer_len": 12}}}, "power of two"),
        ({"additional_config": {"replayssm_config": {"buffer_len": 2}}}, "power of two"),
        ({"additional_config": {"replayssm_config": {"buffer_len": 128}}}, "power of two"),
        ({"additional_config": {"replayssm_config": {"state_mode": "fp4"}}}, "state_mode"),
        (
            {"num_spec": 4, "additional_config": {"replayssm_config": {"spec_circular_ring": True, "buffer_len": 8}}},
            r"2 \* \(num_speculative_tokens \+ 1\)",
        ),
    ],
)
def test_periodic_validation_rejects_invalid_options(kwargs, match):
    cfg = _make_standard_config(**kwargs)
    with pytest.raises(ValueError, match=match):
        cfg_mod.validate_qwen_gdn_periodic_replayssm(cfg)


def test_periodic_validation_allows_stochastic_rounding_and_decoupled_fp16_anchor():
    cfg = _make_standard_config(
        additional_config={"replayssm_config": {"state_mode": "decoupled", "buffer_len": 16}},
    )
    cfg.mamba_config.enable_stochastic_rounding = True
    cfg.cache_config.mamba_ssm_cache_dtype = "float16"
    cfg_mod.validate_qwen_gdn_periodic_replayssm(cfg)

    cfg_ckpt = _make_standard_config(
        additional_config={"replayssm_config": {"state_mode": "checkpoint", "buffer_len": 16}},
    )
    cfg_ckpt.cache_config.mamba_ssm_cache_dtype = "float16"
    with pytest.raises(ValueError, match="SSM cache dtype"):
        cfg_mod.validate_qwen_gdn_periodic_replayssm(cfg_ckpt)


def test_310p_rejects_periodic_replayssm(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile

    profile = get_hardware_profile(AscendDeviceType._310P)
    monkeypatch.setattr(cfg_mod, "get_current_hardware_profile", lambda: profile)
    cfg = _make_standard_config(num_spec=0)
    with pytest.raises(ValueError, match=r"--use-replayssm.*310P"):
        cfg_mod.validate_qwen_gdn_periodic_replayssm(cfg)


def test_platform_validator_routes_standard_to_periodic_and_spec_to_recoverssm(monkeypatch):
    from vllm_ascend.patch.platform import patch_replayssm_config

    original_validate = Mock(side_effect=lambda c: c)
    monkeypatch.setattr(patch_replayssm_config, "_original_validate", original_validate)

    cfg_std = _make_standard_config(num_spec=0)
    out_std = patch_replayssm_config.validate_mamba_cached_kernel(cfg_std)
    assert out_std is cfg_std
    assert cfg_std.cache_config.use_kda_recoverssm is False
    original_validate.assert_not_called()

    cfg_spec = _make_standard_config(num_spec=4)
    out_spec = patch_replayssm_config.validate_mamba_cached_kernel(cfg_spec)
    assert out_spec is cfg_spec
    assert cfg_spec.cache_config.use_kda_recoverssm is True
    original_validate.assert_not_called()
