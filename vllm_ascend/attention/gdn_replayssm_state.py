# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-owned runtime state and coordinator for GDN Periodic ReplaySSM.

Encapsulates all periodic-checkpoint ring buffers, optional compressed INT8
read copies, compact active-slot mapping (``slot_to_buf``), and zero-sync
cross-layer cursor advancement so attention callers remain free of backend
selection, kernel ownership, and cache lifecycle details.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Any
from weakref import finalize

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen_gdn_recoverssm import get_gdn_replayssm_options
from vllm_ascend.ops.triton.gdn.gdn_replayssm_decode import gdn_replayssm_decode
from vllm_ascend.ops.triton.gdn.gdn_replayssm_int8 import (
    gdn_replayssm_int8_decode,
    gdn_replayssm_spec_int8_decode,
    quantize_gdn_state_int8,
)
from vllm_ascend.ops.triton.gdn.gdn_replayssm_spec import (
    commit_gdn_replayssm_spec,
    gdn_replayssm_spec_decode,
)
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states


class GDNReplaySSMMode(str, Enum):
    """Execution mode for GDN periodic-checkpoint ReplaySSM."""

    DISABLED = "disabled"
    RECOVERSSM = "recoverssm"
    PERIODIC_CHECKPOINT = "checkpoint"
    PERIODIC_INT8 = "int8"
    PERIODIC_DECOUPLED = "decoupled"


@triton.jit
def _gdn_advance_shared_cursors_kernel(
    state_indices_ptr,
    slot_to_buf_ptr,
    slot_step_ptr,
    buf_indices_out_ptr,
    write_pos_out_ptr,
    is_flush_out_ptr,
    n_seqs,
    USE_COMPACT_MAP: tl.constexpr,
    BUFFER_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Map state indices -> compact ring slots and advance shared step cursors on device.

    Uses ``BLOCK >= 16`` to stay safe under Ascend BiShengHIR for ``B == 1``
    ACLGraph captures without any host-device synchronization.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n_seqs

    state_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID).to(tl.int64)
    valid_state = mask & (state_idx > NULL_BLOCK_ID)

    if USE_COMPACT_MAP:
        buf_idx = tl.load(slot_to_buf_ptr + state_idx, mask=valid_state, other=NULL_BLOCK_ID).to(tl.int64)
    else:
        buf_idx = tl.where(valid_state, state_idx, NULL_BLOCK_ID)

    valid_buf = valid_state & (buf_idx > NULL_BLOCK_ID)
    cur_step = tl.load(slot_step_ptr + buf_idx, mask=valid_buf, other=0)
    fl = (cur_step >= (BUFFER_LEN - 1)).to(tl.int8)
    next_step = tl.where(cur_step >= (BUFFER_LEN - 1), 0, cur_step + 1)

    tl.store(buf_indices_out_ptr + offs, buf_idx.to(tl.int32), mask=mask)
    tl.store(write_pos_out_ptr + offs, cur_step.to(tl.int32), mask=mask)
    tl.store(is_flush_out_ptr + offs, tl.where(valid_buf, fl, 0), mask=mask)
    tl.store(slot_step_ptr + buf_idx, next_step.to(tl.int32), mask=valid_buf)


@triton.jit
def _gdn_reset_slot_steps_kernel(
    buf_indices_ptr,
    slot_step_ptr,
    cache_base_ptr,
    is_flush_flags_ptr,
    n_slots,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reset circular ring cursors for prefilled or recycled compact buffer slots."""
    offs = tl.arange(0, BLOCK)
    mask = offs < n_slots
    buf_idx = tl.load(buf_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID).to(tl.int64)
    valid = mask & (buf_idx > NULL_BLOCK_ID)
    tl.store(slot_step_ptr + buf_idx, 0, mask=valid)
    tl.store(cache_base_ptr + buf_idx, 0, mask=valid)
    tl.store(is_flush_flags_ptr + buf_idx, 0, mask=valid)


@dataclass
class _DecodeStepSnapshot:
    """Shared per-step device cursor tensors reused across all GDN layers."""

    buf_indices: torch.Tensor
    write_pos: torch.Tensor
    is_flush: torch.Tensor


class GDNReplaySSMCoordinator:
    """Cross-layer shared cursor & compact active-slot manager for GDN ReplaySSM.

    Under vLLM's hybrid KV-cache manager, ``ssm_state.shape[0]`` (physical KV
    blocks) can be 10x-60x larger than ``max_num_seqs``. Maintaining a compact
    active-slot pool sized ``O(max_num_seqs)`` and sharing a single device
    cursor table across all GDN layers cuts 30-layer ring memory from >11 GiB
    to ~1.7 GiB while eliminating per-layer cursor kernel launches.
    """

    def __init__(
        self,
        *,
        num_kv_blocks: int,
        buffer_len: int,
        max_active_slots: int,
        device: torch.device,
        null_block_id: int = 0,
    ) -> None:
        if num_kv_blocks < 1:
            raise ValueError("GDN ReplaySSM requires at least the null page")
        if buffer_len < 2 or (buffer_len & (buffer_len - 1)) != 0:
            raise ValueError(f"GDN ReplaySSM buffer_len must be a power of two >= 2, got {buffer_len}")

        self.num_kv_blocks = int(num_kv_blocks)
        self.buffer_len = int(buffer_len)
        self.device = device
        self.null_block_id = int(null_block_id)

        # Slot 0 is reserved for null_block_id. Use identity mapping when the
        # physical block pool already fits within the compact budget.
        compact_total = min(self.num_kv_blocks, max(2, int(max_active_slots) + 1))
        self.use_compact_map = compact_total < self.num_kv_blocks
        self.num_buf_slots = compact_total

        self.slot_to_buf = torch.zeros((self.num_kv_blocks,), dtype=torch.int32, device=device)
        if not self.use_compact_map:
            self.slot_to_buf.copy_(torch.arange(self.num_kv_blocks, dtype=torch.int32, device=device))

        self.slot_step = torch.zeros((self.num_buf_slots,), dtype=torch.int32, device=device)
        self.cache_base = torch.zeros((self.num_buf_slots,), dtype=torch.int32, device=device)
        self.spec_is_flush = torch.zeros((self.num_buf_slots,), dtype=torch.int8, device=device)

        # Host-side LRU table used only on eager prefill / new-slot registration
        # (never touched on the decode hot path or during ACLGraph replay).
        self._state_to_buf_host: OrderedDict[int, int] = OrderedDict()
        self._free_bufs: list[int] = list(range(self.num_buf_slots - 1, 0, -1))
        self._buf_to_state_host: dict[int, int] = {}

        # Reusable step buffers indexed by batch size so ACLGraph addresses stay stable.
        self._step_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._leader_layer_key: str | None = None
        self._current_step: _DecodeStepSnapshot | None = None
        self._step_counter: int = 0

    def _get_step_buffers(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bufs = self._step_bufs.get(batch_size)
        if bufs is None:
            bufs = (
                torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                torch.empty((batch_size,), dtype=torch.int8, device=self.device),
            )
            self._step_bufs[batch_size] = bufs
        return bufs

    def register_layer(self, layer_key: str) -> None:
        if self._leader_layer_key is None:
            self._leader_layer_key = layer_key

    def is_leader_layer(self, layer_key: str) -> bool:
        if self._leader_layer_key is None:
            self._leader_layer_key = layer_key
        return self._leader_layer_key == layer_key

    def map_slots_on_prefill(self, state_indices: torch.Tensor) -> torch.Tensor:
        """Assign compact ring slots for prefilled state indices and return ``buf_indices``."""
        if state_indices.numel() == 0:
            return torch.empty((0,), dtype=torch.int32, device=self.device)
        if not self.use_compact_map:
            return state_indices.to(torch.int32).contiguous()

        host_states = state_indices.detach().to("cpu", non_blocking=False).tolist()
        assigned_bufs: list[int] = []
        updates_state: list[int] = []
        updates_buf: list[int] = []

        for s_idx in host_states:
            s_int = int(s_idx)
            if s_int <= self.null_block_id or s_int >= self.num_kv_blocks:
                assigned_bufs.append(self.null_block_id)
                continue
            existing = self._state_to_buf_host.get(s_int)
            if existing is not None:
                self._state_to_buf_host.move_to_end(s_int)
                assigned_bufs.append(existing)
                continue
            if self._free_bufs:
                buf_id = self._free_bufs.pop()
            else:
                evicted_state, buf_id = self._state_to_buf_host.popitem(last=False)
                self._buf_to_state_host.pop(buf_id, None)
                updates_state.append(evicted_state)
                updates_buf.append(self.null_block_id)
            self._state_to_buf_host[s_int] = buf_id
            self._buf_to_state_host[buf_id] = s_int
            updates_state.append(s_int)
            updates_buf.append(buf_id)
            assigned_bufs.append(buf_id)

        if updates_state:
            s_tensor = torch.tensor(updates_state, dtype=torch.int64, device=self.device)
            b_tensor = torch.tensor(updates_buf, dtype=torch.int32, device=self.device)
            self.slot_to_buf.index_copy_(0, s_tensor, b_tensor)

        return torch.tensor(assigned_bufs, dtype=torch.int32, device=self.device)

    def reset_slots(self, buf_indices: torch.Tensor) -> None:
        """Reset shared ring cursors for the given compact buffer indices."""
        n_slots = int(buf_indices.numel())
        if n_slots == 0:
            return
        buf_i32 = buf_indices.to(torch.int32).contiguous()
        if self.device.type == "cpu":
            valid = buf_i32 > self.null_block_id
            if bool(valid.any()):
                v = buf_i32[valid].long()
                self.slot_step.index_fill_(0, v, 0)
                self.cache_base.index_fill_(0, v, 0)
                self.spec_is_flush.index_fill_(0, v, 0)
            return

        BLOCK = max(16, triton.next_power_of_2(n_slots))
        _gdn_reset_slot_steps_kernel[(1,)](
            buf_i32,
            self.slot_step,
            self.cache_base,
            self.spec_is_flush,
            n_slots,
            NULL_BLOCK_ID=self.null_block_id,
            BLOCK=BLOCK,
        )

    def advance_decode_step(self, layer_key: str, state_indices: torch.Tensor) -> _DecodeStepSnapshot:
        """Advance shared step cursors once on the leader layer; reuse across sibling layers."""
        self.register_layer(layer_key)
        batch_size = int(state_indices.numel())
        if not self.is_leader_layer(layer_key) and self._current_step is not None:
            if self._current_step.buf_indices.shape[0] == batch_size:
                return self._current_step

        self._step_counter += 1
        buf_out, wp_out, fl_out = self._get_step_buffers(batch_size)
        if batch_size == 0:
            snap = _DecodeStepSnapshot(buf_indices=buf_out, write_pos=wp_out, is_flush=fl_out)
            self._current_step = snap
            return snap

        s_i32 = state_indices.to(torch.int32).contiguous()
        if self.device.type == "cpu":
            valid_state = s_i32 > self.null_block_id
            if self.use_compact_map:
                safe_s = torch.where(valid_state, s_i32, torch.zeros_like(s_i32)).long()
                mapped = self.slot_to_buf.index_select(0, safe_s)
                buf_out.copy_(torch.where(valid_state, mapped, torch.full_like(mapped, self.null_block_id)))
            else:
                buf_out.copy_(torch.where(valid_state, s_i32, torch.full_like(s_i32, self.null_block_id)))
            valid_buf = valid_state & (buf_out > self.null_block_id)
            safe_b = torch.where(valid_buf, buf_out, torch.zeros_like(buf_out)).long()
            cur = self.slot_step.index_select(0, safe_b)
            fl = (cur >= (self.buffer_len - 1)).to(torch.int8)
            wp_out.copy_(torch.where(valid_buf, cur, torch.zeros_like(cur)))
            fl_out.copy_(torch.where(valid_buf, fl, torch.zeros_like(fl)))
            if bool(valid_buf.any()):
                v_idx = buf_out[valid_buf].long()
                v_cur = cur[valid_buf]
                v_next = torch.where(v_cur >= (self.buffer_len - 1), torch.zeros_like(v_cur), v_cur + 1)
                self.slot_step.index_copy_(0, v_idx, v_next)
        else:
            BLOCK = max(16, triton.next_power_of_2(batch_size))
            _gdn_advance_shared_cursors_kernel[(1,)](
                s_i32,
                self.slot_to_buf,
                self.slot_step,
                buf_out,
                wp_out,
                fl_out,
                batch_size,
                USE_COMPACT_MAP=self.use_compact_map,
                BUFFER_LEN=self.buffer_len,
                NULL_BLOCK_ID=self.null_block_id,
                BLOCK=BLOCK,
            )

        snap = _DecodeStepSnapshot(buf_indices=buf_out, write_pos=wp_out, is_flush=fl_out)
        self._current_step = snap
        return snap


class GDNReplaySSMLayerState:
    """Per-layer ring buffer and optional INT8 read-copy state for GDN ReplaySSM."""

    def __init__(
        self,
        *,
        layer_key: str,
        coordinator: GDNReplaySSMCoordinator,
        mode: GDNReplaySSMMode,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        device: torch.device,
    ) -> None:
        self.layer_key = layer_key
        self.coordinator = coordinator
        self.mode = mode
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.device = device

        slots = coordinator.num_buf_slots
        buf_len = coordinator.buffer_len
        self.d_cache = torch.zeros(
            (slots, self.num_v_heads, buf_len, self.head_v_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.k_cache = torch.zeros(
            (slots, self.num_k_heads, buf_len, self.head_k_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.g_cache = torch.zeros((slots, self.num_v_heads, buf_len), dtype=torch.float32, device=device)

        self.state_q: torch.Tensor | None = None
        self.state_scale: torch.Tensor | None = None
        if mode in (GDNReplaySSMMode.PERIODIC_INT8, GDNReplaySSMMode.PERIODIC_DECOUPLED):
            self.state_q = torch.zeros(
                (slots, self.num_v_heads, self.head_v_dim, self.head_k_dim),
                dtype=torch.int8,
                device=device,
            )
            self.state_scale = torch.ones(
                (slots, self.num_v_heads, self.head_v_dim),
                dtype=torch.float32,
                device=device,
            )

        coordinator.register_layer(layer_key)

    def sync_int8_from_checkpoint(
        self,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        buf_indices: torch.Tensor,
    ) -> None:
        """Populate compact INT8 state from padded checkpoint slots without full-pool copies."""
        if self.state_q is None or self.state_scale is None or state_indices.numel() == 0:
            return
        valid = (state_indices > self.coordinator.null_block_id) & (buf_indices > self.coordinator.null_block_id)
        if not bool(valid.any()):
            return
        v_states = state_indices[valid].contiguous()
        v_bufs = buf_indices[valid].long().contiguous()
        if ssm_state.device.type == "cpu":
            gathered = ssm_state.index_select(0, v_states.long())
        else:
            has_init = torch.ones((v_states.numel(),), dtype=torch.bool, device=ssm_state.device)
            gathered = gather_ssm_states(ssm_state, v_states, has_init)
        q_i8, sc = quantize_gdn_state_int8(gathered)
        self.state_q.index_copy_(0, v_bufs, q_i8)
        self.state_scale.index_copy_(0, v_bufs, sc)

    def on_prefill(self, ssm_state: torch.Tensor, prefill_state_indices: torch.Tensor) -> None:
        """Reset ring cursor and sync INT8 read-copy after prefill updates ``ssm_state``."""
        if prefill_state_indices.numel() == 0:
            return
        if self.coordinator.is_leader_layer(self.layer_key):
            buf_indices = self.coordinator.map_slots_on_prefill(prefill_state_indices)
            self.coordinator.reset_slots(buf_indices)
            self._last_prefill_bufs = buf_indices
        else:
            if self.coordinator.use_compact_map:
                valid = prefill_state_indices > self.coordinator.null_block_id
                safe_s = torch.where(valid, prefill_state_indices, torch.zeros_like(prefill_state_indices)).long()
                buf_indices = torch.where(
                    valid,
                    self.coordinator.slot_to_buf.index_select(0, safe_s),
                    torch.full_like(prefill_state_indices, self.coordinator.null_block_id, dtype=torch.int32),
                )
            else:
                buf_indices = prefill_state_indices.to(torch.int32)
        self.sync_int8_from_checkpoint(ssm_state, prefill_state_indices, buf_indices)

    def run_standard_decode(
        self,
        *,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        scale: float | None = None,
    ) -> torch.Tensor:
        """Execute one periodic-checkpoint ReplaySSM standard decode step."""
        batch_size = mixed_qkv.shape[0]
        out = torch.empty(
            (batch_size, self.num_v_heads, self.head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        if batch_size == 0:
            return out.unsqueeze(0)

        snap = self.coordinator.advance_decode_step(self.layer_key, state_indices)
        seed = 12345 + self.coordinator._step_counter

        if self.mode == GDNReplaySSMMode.PERIODIC_CHECKPOINT:
            gdn_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                initial_state=ssm_state,
                d_cache=self.d_cache,
                k_cache=self.k_cache,
                g_cache=self.g_cache,
                out=out,
                ssm_state_indices=state_indices,
                write_pos=snap.write_pos,
                is_flush=snap.is_flush,
                scale=scale,
                use_qk_l2norm_in_kernel=True,
                buf_state_indices=snap.buf_indices,
                null_block_id=self.coordinator.null_block_id,
            )
        else:
            assert self.state_q is not None and self.state_scale is not None
            anchor = ssm_state if self.mode == GDNReplaySSMMode.PERIODIC_DECOUPLED else None
            gdn_replayssm_int8_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                state_q=self.state_q,
                state_scale=self.state_scale,
                d_cache=self.d_cache,
                k_cache=self.k_cache,
                g_cache=self.g_cache,
                out=out,
                ssm_state_indices=state_indices,
                write_pos=snap.write_pos,
                is_flush=snap.is_flush,
                scale=scale,
                use_qk_l2norm_in_kernel=True,
                state_anchor=anchor,
                buf_state_indices=snap.buf_indices,
                null_block_id=self.coordinator.null_block_id,
                seed=seed,
            )
        return out.unsqueeze(0)

    def run_spec_verify(
        self,
        *,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        max_spec_len: int,
        scale: float | None = None,
    ) -> torch.Tensor:
        """Execute circular-ring speculative verify + conditional flush."""
        total_tokens = mixed_qkv.shape[0]
        out = torch.empty(
            (total_tokens, self.num_v_heads, self.head_v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        if total_tokens == 0:
            return out.unsqueeze(0)

        if self.coordinator.use_compact_map:
            valid = state_indices > self.coordinator.null_block_id
            safe_s = torch.where(valid, state_indices, torch.zeros_like(state_indices)).long()
            buf_indices = torch.where(
                valid,
                self.coordinator.slot_to_buf.index_select(0, safe_s),
                torch.full_like(state_indices, self.coordinator.null_block_id, dtype=torch.int32),
            )
        else:
            buf_indices = state_indices.to(torch.int32)

        if self.mode == GDNReplaySSMMode.PERIODIC_CHECKPOINT:
            gdn_replayssm_spec_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                checkpoint_state=ssm_state,
                d_cache=self.d_cache,
                k_cache=self.k_cache,
                g_cache=self.g_cache,
                out=out,
                query_start_loc=query_start_loc,
                ssm_state_indices=state_indices,
                write_pos=self.coordinator.slot_step,
                cache_base=self.coordinator.cache_base,
                is_flush=self.coordinator.spec_is_flush,
                max_cache_len=self.coordinator.buffer_len,
                max_spec_len=max_spec_len,
                scale=scale,
                buf_state_indices=buf_indices,
                null_block_id=self.coordinator.null_block_id,
            )
        else:
            assert self.state_q is not None and self.state_scale is not None
            anchor = ssm_state if self.mode == GDNReplaySSMMode.PERIODIC_DECOUPLED else None
            self.coordinator._step_counter += 1
            gdn_replayssm_spec_int8_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                state_q=self.state_q,
                state_scale=self.state_scale,
                d_cache=self.d_cache,
                k_cache=self.k_cache,
                g_cache=self.g_cache,
                out=out,
                query_start_loc=query_start_loc,
                ssm_state_indices=state_indices,
                write_pos=self.coordinator.slot_step,
                cache_base=self.coordinator.cache_base,
                is_flush=self.coordinator.spec_is_flush,
                max_cache_len=self.coordinator.buffer_len,
                max_spec_len=max_spec_len,
                scale=scale,
                state_anchor=anchor,
                buf_state_indices=buf_indices,
                null_block_id=self.coordinator.null_block_id,
                seed=12345 + self.coordinator._step_counter,
            )
        return out.unsqueeze(0)

    def commit_spec(
        self,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        max_spec_len: int,
    ) -> None:
        """Advance shared circular-ring cursors in O(1) after rejection sampling."""
        if not self.coordinator.is_leader_layer(self.layer_key):
            return
        if self.coordinator.use_compact_map:
            valid = state_indices > self.coordinator.null_block_id
            safe_s = torch.where(valid, state_indices, torch.zeros_like(state_indices)).long()
            buf_indices = torch.where(
                valid,
                self.coordinator.slot_to_buf.index_select(0, safe_s),
                torch.full_like(state_indices, self.coordinator.null_block_id, dtype=torch.int32),
            )
        else:
            buf_indices = state_indices.to(torch.int32)
        commit_gdn_replayssm_spec(
            write_pos=self.coordinator.slot_step,
            cache_base=self.coordinator.cache_base,
            is_flush=self.coordinator.spec_is_flush,
            num_accepted=num_accepted_tokens,
            buf_state_indices=buf_indices,
            max_cache_len=self.coordinator.buffer_len,
            max_spec_len=max_spec_len,
            null_block_id=self.coordinator.null_block_id,
        )


# Operator-owned registries keyed by (vllm_config_id, device, num_kv_blocks, buffer_len)
# and layer id (with weakref finalizers when supported) so attention layers never
# own kernels or caches directly.
_COORDINATORS: dict[tuple[int, str, int, int], GDNReplaySSMCoordinator] = {}
_LAYER_STATES: dict[int, GDNReplaySSMLayerState] = {}


def _resolve_mode(vllm_config: Any) -> GDNReplaySSMMode:
    opts = get_gdn_replayssm_options(vllm_config)
    mode_str = opts["state_mode"]
    if mode_str == "int8":
        return GDNReplaySSMMode.PERIODIC_INT8
    if mode_str == "decoupled":
        return GDNReplaySSMMode.PERIODIC_DECOUPLED
    return GDNReplaySSMMode.PERIODIC_CHECKPOINT


def _resolve_max_active_slots(vllm_config: Any, num_kv_blocks: int) -> int:
    opts = get_gdn_replayssm_options(vllm_config)
    override = opts.get("max_compact_slots")
    if override is not None:
        return int(override)
    sched = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = int(getattr(sched, "max_num_seqs", 256) or 256)
    # Add headroom for in-flight prefill/eviction overlap without scaling with KV blocks.
    return min(num_kv_blocks - 1, max_num_seqs + 32)


def get_or_create_gdn_replayssm_state(layer: Any, ssm_state: torch.Tensor) -> GDNReplaySSMLayerState:
    """Resolve the operator-owned ReplaySSM layer state for a GDN attention layer."""
    layer_id = id(layer)
    state = _LAYER_STATES.get(layer_id)
    num_kv_blocks = int(ssm_state.shape[0])
    if (
        state is not None
        and state.device == ssm_state.device
        and state.coordinator.num_kv_blocks == num_kv_blocks
    ):
        return state

    vllm_config = getattr(layer, "vllm_config", None)
    opts = get_gdn_replayssm_options(vllm_config)
    buffer_len = int(opts["buffer_len"])
    mode = _resolve_mode(vllm_config)
    max_active_slots = _resolve_max_active_slots(vllm_config, num_kv_blocks)

    coord_key = (id(vllm_config), str(ssm_state.device), num_kv_blocks, buffer_len)
    coordinator = _COORDINATORS.get(coord_key)
    if coordinator is None:
        coordinator = GDNReplaySSMCoordinator(
            num_kv_blocks=num_kv_blocks,
            buffer_len=buffer_len,
            max_active_slots=max_active_slots,
            device=ssm_state.device,
        )
        _COORDINATORS[coord_key] = coordinator

    tp_size = max(1, int(getattr(layer, "tp_size", 1)))
    layer_key = str(getattr(layer, "prefix", f"layer_{layer_id}"))
    state = GDNReplaySSMLayerState(
        layer_key=layer_key,
        coordinator=coordinator,
        mode=mode,
        num_k_heads=int(layer.num_k_heads) // tp_size,
        num_v_heads=int(layer.num_v_heads) // tp_size,
        head_k_dim=int(layer.head_k_dim),
        head_v_dim=int(layer.head_v_dim),
        device=ssm_state.device,
    )
    _LAYER_STATES[layer_id] = state
    try:
        finalize(layer, _LAYER_STATES.pop, layer_id, None)
    except TypeError:
        pass
    return state


def clear_gdn_replayssm_registry() -> None:
    """Clear operator-owned coordinator and layer state caches (used in tests/teardown)."""
    _COORDINATORS.clear()
    _LAYER_STATES.clear()


def gdn_replayssm_on_prefill(
    layer: Any,
    ssm_state: torch.Tensor,
    prefill_state_indices: torch.Tensor,
) -> None:
    """Notify the ReplaySSM operator that prefill updated ``ssm_state`` slots."""
    state = get_or_create_gdn_replayssm_state(layer, ssm_state)
    state.on_prefill(ssm_state, prefill_state_indices)


def gdn_replayssm_run_decode(
    layer: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_decode_tokens: int,
) -> torch.Tensor:
    """Execute periodic-checkpoint ReplaySSM for standard non-spec GDN decode."""
    state = get_or_create_gdn_replayssm_state(layer, ssm_state)
    seq_indices = state_indices[:num_decode_tokens]
    if seq_indices.ndim == 2:
        seq_indices = seq_indices[:, 0]
    recurrent_dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
    return state.run_standard_decode(
        mixed_qkv=mixed_qkv[:num_decode_tokens],
        a=a[:num_decode_tokens],
        b=b[:num_decode_tokens],
        A_log=layer.A_log,
        dt_bias=recurrent_dt_bias,
        ssm_state=ssm_state,
        state_indices=seq_indices.contiguous(),
        scale=float(layer.head_k_dim) ** -0.5,
    )


def gdn_replayssm_run_spec_verify(
    layer: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    max_spec_len: int,
) -> torch.Tensor:
    """Execute circular-ring periodic ReplaySSM speculative verify for a GDN layer."""
    state = get_or_create_gdn_replayssm_state(layer, ssm_state)
    seq_indices = state_indices[:, 0] if state_indices.ndim == 2 else state_indices
    recurrent_dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
    return state.run_spec_verify(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=layer.A_log,
        dt_bias=recurrent_dt_bias,
        ssm_state=ssm_state,
        query_start_loc=query_start_loc,
        state_indices=seq_indices.contiguous(),
        max_spec_len=max_spec_len,
        scale=float(layer.head_k_dim) ** -0.5,
    )


def gdn_replayssm_commit_spec(
    layer: Any,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    max_spec_len: int,
) -> None:
    """Advance shared circular-ring cursors in O(1) after rejection sampling."""
    state = get_or_create_gdn_replayssm_state(layer, ssm_state)
    seq_indices = state_indices[:, 0] if state_indices.ndim == 2 else state_indices
    state.commit_spec(seq_indices.contiguous(), num_accepted_tokens, max_spec_len)


__all__ = [
    "GDNReplaySSMMode",
    "GDNReplaySSMCoordinator",
    "GDNReplaySSMLayerState",
    "get_or_create_gdn_replayssm_state",
    "clear_gdn_replayssm_registry",
    "gdn_replayssm_on_prefill",
    "gdn_replayssm_run_decode",
    "gdn_replayssm_run_spec_verify",
    "gdn_replayssm_commit_spec",
]
