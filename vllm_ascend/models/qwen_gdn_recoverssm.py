# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen GDN RecoverSSM configuration and paged record layout.

Keep this module free of worker/operator imports: platform validation runs
before NPU workers and their custom operators are initialized.
"""

from typing import TYPE_CHECKING, Any

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.recoverssm_config import is_qwen4_exp_gdn_model

if TYPE_CHECKING:
    from vllm.config import VllmConfig


_GDN_MODEL_TYPES = frozenset(
    {
        "qwen3_5_moe_text",
        "qwen3_5_text",
        "qwen3_next",
    }
)


_GDN_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)


def is_gdn_model(config: "VllmConfig") -> bool:
    """Return whether the model has a supported Qwen GDN descriptor path.

    Keep this capability check local to the GDN path.  KDA's selector and
    validation remain untouched, so adding another GDN model type can not
    change the KDA RecoverSSM path.
    """
    if is_qwen4_exp_gdn_model(config):
        return True
    model = config.model_config
    hf = getattr(model, "hf_text_config", None) if model is not None else None
    if hf is None:
        return False
    architectures = getattr(getattr(model, "hf_config", hf), "architectures", None)
    return getattr(hf, "model_type", None) in _GDN_MODEL_TYPES and (
        not architectures or any(architecture in _GDN_ARCHITECTURES for architecture in architectures)
    )


_VALID_REPLAYSSM_STATE_MODES = frozenset({"checkpoint", "int8", "decoupled"})
_DEFAULT_REPLAYSSM_BUFFER_LEN = 16
_MIN_REPLAYSSM_BUFFER_LEN = 4
_MAX_REPLAYSSM_BUFFER_LEN = 64


def get_gdn_replayssm_options(vllm_config: "VllmConfig | None") -> dict[str, Any]:
    """Read optional Ascend GDN Periodic ReplaySSM settings without worker imports."""
    cache = getattr(vllm_config, "cache_config", None) if vllm_config is not None else None
    additional = getattr(vllm_config, "additional_config", None) if vllm_config is not None else None
    replay_cfg = additional.get("replayssm_config", {}) if isinstance(additional, dict) else {}
    if not isinstance(replay_cfg, dict):
        replay_cfg = {}

    raw_buf = replay_cfg.get("buffer_len", getattr(cache, "replayssm_buffer_len", _DEFAULT_REPLAYSSM_BUFFER_LEN))
    buffer_len = _DEFAULT_REPLAYSSM_BUFFER_LEN if raw_buf is None else int(raw_buf)
    state_mode = str(replay_cfg.get("state_mode", "checkpoint")).lower()
    spec_circular_ring = bool(replay_cfg.get("spec_circular_ring", False))
    max_compact_slots = replay_cfg.get("max_compact_slots", None)
    if max_compact_slots is not None:
        max_compact_slots = int(max_compact_slots)
    return {
        "buffer_len": buffer_len,
        "state_mode": state_mode,
        "spec_circular_ring": spec_circular_ring,
        "max_compact_slots": max_compact_slots,
    }


def _uses_gdn_recoverssm(vllm_config: "VllmConfig") -> bool:
    spec = vllm_config.speculative_config
    num_spec = spec.num_speculative_tokens if spec is not None else 0
    return (
        vllm_config.cache_config.use_replayssm
        and is_gdn_model(vllm_config)
        and (num_spec or 0) > 0
        and not get_gdn_replayssm_options(vllm_config)["spec_circular_ring"]
    )


def uses_gdn_periodic_replayssm(vllm_config: "VllmConfig") -> bool:
    """Return whether Qwen GDN should use periodic-checkpoint ReplaySSM.

    Active when ``--use-replayssm`` is enabled on a supported Qwen GDN model
    either for standard decode (``num_spec == 0``) or when circular-ring
    speculative ReplaySSM is explicitly selected via
    ``additional_config["replayssm_config"]["spec_circular_ring"] = True``.
    """
    cache = getattr(vllm_config, "cache_config", None)
    if cache is None or not getattr(cache, "use_replayssm", False) or not is_gdn_model(vllm_config):
        return False
    spec = getattr(vllm_config, "speculative_config", None)
    num_spec = (spec.num_speculative_tokens or 0) if spec is not None else 0
    if num_spec == 0:
        return True
    return get_gdn_replayssm_options(vllm_config)["spec_circular_ring"]


def validate_qwen_gdn_periodic_replayssm(config: "VllmConfig") -> None:
    """Validate Qwen GDN periodic-checkpoint ReplaySSM configuration."""
    if get_current_hardware_profile().supports(HardwareCapability.GDN_COMPATIBILITY):
        raise ValueError("Qwen GDN Periodic ReplaySSM (--use-replayssm) is not supported on Ascend 310P")

    opts = get_gdn_replayssm_options(config)
    buf_len = opts["buffer_len"]
    if (
        buf_len < _MIN_REPLAYSSM_BUFFER_LEN
        or buf_len > _MAX_REPLAYSSM_BUFFER_LEN
        or (buf_len & (buf_len - 1)) != 0
    ):
        raise ValueError(
            f"Qwen GDN Periodic ReplaySSM buffer_len must be a power of two in "
            f"[{_MIN_REPLAYSSM_BUFFER_LEN}, {_MAX_REPLAYSSM_BUFFER_LEN}], got {buf_len}"
        )

    state_mode = opts["state_mode"]
    if state_mode not in _VALID_REPLAYSSM_STATE_MODES:
        raise ValueError(
            f"Qwen GDN Periodic ReplaySSM state_mode must be one of "
            f"{sorted(_VALID_REPLAYSSM_STATE_MODES)}, got {state_mode!r}"
        )

    spec = getattr(config, "speculative_config", None)
    num_spec = (spec.num_speculative_tokens or 0) if spec is not None else 0
    if num_spec > 0 and buf_len < 2 * (num_spec + 1):
        raise ValueError(
            f"Qwen GDN Periodic ReplaySSM circular-ring buffer_len ({buf_len}) must be at least "
            f"2 * (num_speculative_tokens + 1) = {2 * (num_spec + 1)}"
        )

    cache = config.cache_config
    allowed_ssm_dtypes = ("auto", "float32", "bfloat16", "float16") if state_mode == "decoupled" else (
        "auto",
        "float32",
        "bfloat16",
    )
    if config.model_config.dtype != torch.bfloat16 or cache.mamba_ssm_cache_dtype not in allowed_ssm_dtypes:
        raise ValueError(
            "Qwen GDN Periodic ReplaySSM requires BF16 activations and "
            f"SSM cache dtype in {allowed_ssm_dtypes}"
        )
    if cache.mamba_cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("Qwen GDN Periodic ReplaySSM requires BF16 convolution state")

    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("Qwen GDN Periodic ReplaySSM requires PP=PCP=DCP=1")

    transfer = config.kv_transfer_config
    if transfer is not None and transfer.kv_connector not in ("MooncakeConnectorV2", "MooncakePullConnector"):
        raise ValueError(
            "Qwen GDN Periodic ReplaySSM KV transfer requires MooncakeConnectorV2 or MooncakePullConnector"
        )

    hf = config.model_config.hf_text_config
    if (
        hf.linear_num_key_heads % parallel.tensor_parallel_size
        or hf.linear_num_value_heads % parallel.tensor_parallel_size
    ):
        raise ValueError("Qwen GDN Periodic ReplaySSM TP size must divide key and value heads")
    if hf.linear_num_key_heads < 1 or hf.linear_num_value_heads % hf.linear_num_key_heads:
        raise ValueError("Qwen GDN Periodic ReplaySSM requires integral GQA")


def validate_qwen_gdn_recoverssm(config: "VllmConfig") -> None:
    if get_current_hardware_profile().supports(HardwareCapability.GDN_COMPATIBILITY):
        raise ValueError("Qwen GDN RecoverSSM (--use-replayssm) is not supported on Ascend 310P")
    spec = config.speculative_config
    if spec is None or spec.num_speculative_tokens < 1:
        raise ValueError("Qwen GDN RecoverSSM requires speculative decoding with at least one speculative token")
    cache = config.cache_config
    if config.mamba_config.enable_stochastic_rounding:
        raise ValueError("Qwen GDN RecoverSSM does not support stochastic rounding")
    if config.model_config.dtype != torch.bfloat16 or cache.mamba_ssm_cache_dtype not in (
        "auto",
        "float32",
        "bfloat16",
    ):
        raise ValueError("Qwen GDN RecoverSSM requires BF16 activations and BF16 or FP32 SSM state")
    if cache.mamba_cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("Qwen GDN RecoverSSM requires BF16 convolution state")
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
    ) != (1, 1, 1):
        raise ValueError("Qwen GDN RecoverSSM requires PP=PCP=DCP=1")
    transfer = config.kv_transfer_config
    if transfer is not None and transfer.kv_connector not in ("MooncakeConnectorV2", "MooncakePullConnector"):
        raise ValueError("Qwen GDN RecoverSSM KV transfer requires MooncakeConnectorV2 or MooncakePullConnector")
    hf = config.model_config.hf_text_config
    if (
        hf.linear_num_key_heads % parallel.tensor_parallel_size
        or hf.linear_num_value_heads % parallel.tensor_parallel_size
    ):
        raise ValueError("Qwen GDN RecoverSSM TP size must divide key and value heads")
    if hf.linear_num_key_heads < 1 or hf.linear_num_value_heads % hf.linear_num_key_heads:
        raise ValueError("Qwen GDN RecoverSSM requires integral GQA")


def gdn_mamba_state_dtype_from_config(vllm_config: "VllmConfig") -> tuple[torch.dtype, ...]:
    # Keep platform configuration validation independent of layer imports.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        vllm_config.model_config.dtype,
        vllm_config.cache_config.mamba_cache_dtype,
        vllm_config.cache_config.mamba_ssm_cache_dtype,
    )
    return (*dtypes, torch.float32) if _uses_gdn_recoverssm(vllm_config) else dtypes


def gdn_mamba_state_shape_from_config(vllm_config: "VllmConfig") -> tuple[tuple[int, ...], ...]:
    # Imported only when descriptors are requested, not during selector validation.
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    hf = vllm_config.model_config.hf_text_config
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    spec = vllm_config.speculative_config
    num_spec = (spec.num_speculative_tokens or 0) if spec is not None else 0
    shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_size,
        hf.linear_num_key_heads,
        hf.linear_num_value_heads,
        hf.linear_key_head_dim,
        hf.linear_value_head_dim,
        hf.linear_conv_kernel_dim,
        num_spec,
    )
    if _uses_gdn_recoverssm(vllm_config):
        shapes = (
            *shapes,
            (hf.linear_num_value_heads // tp_size, num_spec + 1, hf.linear_value_head_dim + hf.linear_key_head_dim + 1),
        )
    return shapes
