# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-owned Unified Periodic-Checkpoint ReplaySSM state coordinator for GDN.

Supports BOTH standard decode (Q=1) and speculative decode (Q=num_spec+1) under a
single 1-slot checkpoint + compact O(max_num_seqs) ring buffer contract:

- ``ascendc_ring`` (V2 default when built): single Ascend C operator
  ``RecurrentGatedDeltaRuleFastRing`` with 2-bank ping-pong ring (``LTotal = 2 * L``)
  and dual TilingKey dispatch (specialized ``Q=1`` kernel + general ``Q>=2`` verify).
- ``triton`` (fallback / explicit): RSI-v3 ``gdn_replayssm_decode`` for ``Q=1`` and
  circular-ring ``gdn_replayssm_spec_decode`` for ``Q>=2``.

All backend selection, ring cache allocation, cursor tables, and ACLGraph-safe static
scratch buffers stay owned by this module rather than callers.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.gdn.gdn_replayssm_decode import _is_npu_capturing, gdn_replayssm_decode
from vllm_ascend.ops.triton.gdn.gdn_replayssm_spec import gdn_replayssm_spec_decode

_VALID_BACKENDS = ("auto", "ascendc_ring", "triton")
NULL_BLOCK_ID = 0


def _lookup_ascendc_ring_out_op():
    """Return the registered Ascend C FastRing out-variant op if available, else None."""
    for ns_name in ("_C_ascend", "custom"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is None:
            continue
        op = getattr(ns, "npu_recurrent_gated_delta_rule_fast_ring_out", None)
        if op is not None:
            return op
    return None


def resolve_replayssm_backend(requested: str | None = None) -> str:
    """Resolve the active unified ReplaySSM backend (``ascendc_ring`` or ``triton``)."""
    mode = (requested or os.environ.get("VLLM_ASCEND_GDN_REPLAYSSM_BACKEND", "auto")).strip().lower()
    if mode not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported VLLM_ASCEND_GDN_REPLAYSSM_BACKEND={mode!r}; expected one of {_VALID_BACKENDS}")
    if mode == "auto":
        return "ascendc_ring" if _lookup_ascendc_ring_out_op() is not None else "triton"
    if mode == "ascendc_ring" and _lookup_ascendc_ring_out_op() is None:
        raise RuntimeError(
            "VLLM_ASCEND_GDN_REPLAYSSM_BACKEND=ascendc_ring requested, but "
            "npu_recurrent_gated_delta_rule_fast_ring_out is not registered in torch.ops._C_ascend or torch.ops.custom"
        )
    return mode


def compute_ascendc_ring_step_state(raw_pos: int, seq_len: int, ring_window: int) -> tuple[int, int, int]:
    """Pure-Python reference for 2-bank AscendC FastRing flush detection.

    Returns ``(cur_bank, cur_pos, is_flush)``. Flushing when ``cur_pos + seq_len >= ring_window``
    prevents bank-0 boundary collisions across consecutive flush cycles.
    """
    cur_bank = 1 if raw_pos >= ring_window else 0
    cur_pos = raw_pos - cur_bank * ring_window
    is_flush = 1 if (cur_pos + seq_len) >= ring_window else 0
    return cur_bank, cur_pos, is_flush


def compute_ascendc_ring_next_cursor(raw_pos: int, is_flush: int, num_accepted: int, ring_window: int) -> int:
    """Pure-Python reference for 2-bank AscendC FastRing O(1) cursor advance / commit."""
    cur_bank = 1 if raw_pos >= ring_window else 0
    cur_pos = raw_pos - cur_bank * ring_window
    if is_flush:
        next_bank = 1 - cur_bank
        next_pos = num_accepted
    else:
        next_bank = cur_bank
        next_pos = cur_pos + num_accepted
    return next_bank * ring_window + next_pos


@triton.jit
def _map_state_to_buf_kernel(
    state_indices_ptr,
    slot_to_buf_ptr,
    buf_out_ptr,
    n_seqs,
    NULL_BLOCK_ID_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_seqs
    s_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_s = mask & (s_idx > NULL_BLOCK_ID_C)
    b_idx = tl.load(slot_to_buf_ptr + s_idx, mask=valid_s, other=NULL_BLOCK_ID_C)
    tl.store(buf_out_ptr + offs, tl.where(valid_s, b_idx, NULL_BLOCK_ID_C).to(tl.int32), mask=mask)


@triton.jit
def _triton_advance_normal_cursors_kernel(
    state_indices_ptr,
    slot_to_buf_ptr,
    slot_step_ptr,
    buf_out_ptr,
    wp_out_ptr,
    fl_out_ptr,
    n_seqs,
    BUFFER_LEN_C: tl.constexpr,
    NULL_BLOCK_ID_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n_seqs
    s_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_s = mask & (s_idx > NULL_BLOCK_ID_C)
    b_idx = tl.load(slot_to_buf_ptr + s_idx, mask=valid_s, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_b = valid_s & (b_idx > NULL_BLOCK_ID_C)
    cur_step = tl.load(slot_step_ptr + b_idx, mask=valid_b, other=0)
    fl = (cur_step >= (BUFFER_LEN_C - 1)).to(tl.int8)
    nxt = tl.where(cur_step >= (BUFFER_LEN_C - 1), 0, cur_step + 1)
    tl.store(buf_out_ptr + offs, tl.where(valid_b, b_idx, NULL_BLOCK_ID_C).to(tl.int32), mask=mask)
    tl.store(wp_out_ptr + offs, tl.where(valid_b, cur_step, 0).to(tl.int32), mask=mask)
    tl.store(fl_out_ptr + offs, tl.where(valid_b, fl, 0), mask=mask)
    tl.store(slot_step_ptr + b_idx, nxt.to(tl.int32), mask=valid_b)


@triton.jit
def _triton_commit_by_state_idx_kernel(
    state_indices_ptr,
    slot_to_buf_ptr,
    write_pos_ptr,
    cache_base_ptr,
    is_flush_ptr,
    num_accepted_ptr,
    n_rows,
    MAX_CACHE_LEN: tl.constexpr,
    MAX_SPEC_LEN: tl.constexpr,
    CACHE_BUF_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID_C: tl.constexpr,
):
    """ACLGraph-replay-safe O(1) Triton spec cursor commit indexed by live state_indices."""
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    s_idx = tl.load(state_indices_ptr + offs, mask=row_mask, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_s = row_mask & (s_idx > NULL_BLOCK_ID_C)
    blk = tl.load(slot_to_buf_ptr + s_idx, mask=valid_s, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid = valid_s & (blk > NULL_BLOCK_ID_C)

    write_pos = tl.load(write_pos_ptr + blk, mask=valid, other=0).to(tl.int32)
    cache_base = tl.load(cache_base_ptr + blk, mask=valid, other=0).to(tl.int32)
    is_flush_cur = tl.load(is_flush_ptr + blk, mask=valid, other=0).to(tl.int32)
    num_acc = tl.load(num_accepted_ptr + offs, mask=valid, other=0).to(tl.int32)

    flush_now = (num_acc > 0) & (is_flush_cur != 0)
    new_base = tl.where(flush_now, (cache_base + write_pos) & (CACHE_BUF_LEN - 1), cache_base)
    new_wp = tl.where(is_flush_cur != 0, num_acc, write_pos + num_acc).to(tl.int32)
    next_is_flush = ((new_wp + 2 * MAX_SPEC_LEN) > MAX_CACHE_LEN).to(tl.int8)

    tl.store(write_pos_ptr + blk, new_wp, mask=valid)
    tl.store(cache_base_ptr + blk, new_base, mask=valid)
    tl.store(is_flush_ptr + blk, next_is_flush, mask=valid)


@triton.jit
def _ascendc_ring_prepare_kernel(
    state_indices_ptr,
    slot_to_buf_ptr,
    cursor_ptr,
    last_wp_ptr,
    last_fl_ptr,
    seq_lens_ptr,
    buf_out_ptr,
    wp_out_ptr,
    fl_out_ptr,
    n_seqs,
    RING_WINDOW: tl.constexpr,
    AUTO_ADVANCE_ONE: tl.constexpr,
    SEQ_LEN_CONST: tl.constexpr,
    NULL_BLOCK_ID_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Prepare AscendC FastRing (buf_idx, raw_pos, is_flush) in one ACLGraph-safe kernel."""
    offs = tl.arange(0, BLOCK)
    mask = offs < n_seqs
    s_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_s = mask & (s_idx > NULL_BLOCK_ID_C)
    b_idx = tl.load(slot_to_buf_ptr + s_idx, mask=valid_s, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_b = valid_s & (b_idx > NULL_BLOCK_ID_C)
    raw_pos = tl.load(cursor_ptr + b_idx, mask=valid_b, other=0).to(tl.int32)
    cur_bank = tl.where(raw_pos >= RING_WINDOW, 1, 0)
    cur_pos = raw_pos - cur_bank * RING_WINDOW
    if SEQ_LEN_CONST > 0:
        sl = tl.full([BLOCK], SEQ_LEN_CONST, dtype=tl.int32)
    else:
        sl = tl.load(seq_lens_ptr + offs, mask=mask, other=1).to(tl.int32)
    do_fl = ((cur_pos + sl) >= RING_WINDOW).to(tl.int32)

    tl.store(buf_out_ptr + offs, tl.where(valid_b, b_idx, NULL_BLOCK_ID_C).to(tl.int32), mask=mask)
    tl.store(wp_out_ptr + offs, tl.where(valid_b, raw_pos, 0).to(tl.int32), mask=mask)
    tl.store(fl_out_ptr + offs, tl.where(valid_b, do_fl, 0).to(tl.int32), mask=mask)

    if AUTO_ADVANCE_ONE:
        next_bank = tl.where(do_fl != 0, 1 - cur_bank, cur_bank)
        next_pos = tl.where(do_fl != 0, 1, cur_pos + 1)
        next_raw = next_bank * RING_WINDOW + next_pos
        tl.store(cursor_ptr + b_idx, next_raw.to(tl.int32), mask=valid_b)
    else:
        tl.store(last_wp_ptr + b_idx, raw_pos.to(tl.int32), mask=valid_b)
        tl.store(last_fl_ptr + b_idx, do_fl.to(tl.int32), mask=valid_b)


@triton.jit
def _ascendc_ring_commit_kernel(
    state_indices_ptr,
    slot_to_buf_ptr,
    num_accepted_ptr,
    last_wp_ptr,
    last_fl_ptr,
    cursor_ptr,
    n_seqs,
    RING_WINDOW: tl.constexpr,
    NULL_BLOCK_ID_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """ACLGraph-replay-safe O(1) post-sampling cursor commit for AscendC FastRing."""
    offs = tl.arange(0, BLOCK)
    mask = offs < n_seqs
    s_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_s = mask & (s_idx > NULL_BLOCK_ID_C)
    b_idx = tl.load(slot_to_buf_ptr + s_idx, mask=valid_s, other=NULL_BLOCK_ID_C).to(tl.int64)
    valid_b = valid_s & (b_idx > NULL_BLOCK_ID_C)
    raw_pos = tl.load(last_wp_ptr + b_idx, mask=valid_b, other=0).to(tl.int32)
    fl_used = tl.load(last_fl_ptr + b_idx, mask=valid_b, other=0).to(tl.int32)
    n_acc = tl.load(num_accepted_ptr + offs, mask=valid_b, other=0).to(tl.int32)

    cur_bank = tl.where(raw_pos >= RING_WINDOW, 1, 0)
    cur_pos = raw_pos - cur_bank * RING_WINDOW
    fl = fl_used != 0
    next_bank = tl.where(fl, 1 - cur_bank, cur_bank)
    next_pos = tl.where(fl, n_acc, cur_pos + n_acc)
    next_raw = next_bank * RING_WINDOW + next_pos
    tl.store(cursor_ptr + b_idx, next_raw.to(tl.int32), mask=valid_b)


class UnifiedReplaySSMCoordinator:
    """Per-KV-cache-group coordinator for Unified Periodic-Checkpoint ReplaySSM."""

    def __init__(
        self,
        backend: str = "auto",
        *,
        ring_window: int = 16,
        max_compact_slots: int = 320,
        null_block_id: int = NULL_BLOCK_ID,
    ) -> None:
        if ring_window < 4 or (ring_window & (ring_window - 1)) != 0:
            raise ValueError(f"ring_window must be a power of 2 >= 4, got {ring_window}")
        if max_compact_slots < 2:
            raise ValueError(f"max_compact_slots must be >= 2, got {max_compact_slots}")

        self.backend = resolve_replayssm_backend(backend)
        self.ring_window = int(ring_window)
        self.max_compact_slots = int(max_compact_slots)
        self.null_block_id = int(null_block_id)

        self.initialized = False
        self.device: torch.device | None = None
        self.num_kv_blocks = 0
        self.compact_slots = 0
        self.first_layer_key: str | None = None
        self.layer_order: list[str] = []

        self.slot_to_buf: torch.Tensor | None = None
        self.host_slot_map: dict[int, int] = {}
        self.next_buf_id: int = 1

        self.slot_step: torch.Tensor | None = None
        self.spec_write_pos: torch.Tensor | None = None
        self.spec_cache_base: torch.Tensor | None = None
        self.spec_is_flush: torch.Tensor | None = None
        self.ascendc_cursor: torch.Tensor | None = None
        self.ascendc_last_wp: torch.Tensor | None = None
        self.ascendc_last_fl: torch.Tensor | None = None

        self.layer_caches: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._normal_step_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._normal_seq_lens_1: dict[int, torch.Tensor] = {}
        self._spec_step_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._spec_seq_lens_bufs: dict[int, torch.Tensor] = {}
        self._out_bufs: dict[tuple[int, int, int, torch.dtype], torch.Tensor] = {}
        self._cur_normal_snap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._cur_spec_snap: dict[str, Any] | None = None

        self.stats = {
            "backend": self.backend,
            "normal_decode_calls": 0,
            "spec_verify_calls": 0,
            "spec_commit_calls": 0,
            "prefill_resets": 0,
            "capture_calls": 0,
        }

    def ensure_layer(
        self,
        layer_key: str,
        ssm_state: torch.Tensor,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
    ) -> None:
        dev = ssm_state.device
        num_blocks = int(ssm_state.shape[0])
        if not self.initialized:
            self.device = dev
            self.num_kv_blocks = num_blocks
            self.first_layer_key = layer_key
            self.compact_slots = min(self.max_compact_slots, max(num_blocks, 2))

            s2b = torch.zeros((num_blocks,), device=dev, dtype=torch.int32)
            if num_blocks > 1:
                ids = torch.arange(1, num_blocks, device=dev, dtype=torch.int32)
                s2b[1:] = ((ids - 1) % (self.compact_slots - 1)) + 1
            self.slot_to_buf = s2b

            if self.backend == "triton":
                self.slot_step = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int32)
                self.spec_write_pos = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int32)
                self.spec_cache_base = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int32)
                self.spec_is_flush = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int8)
            else:
                self.ascendc_cursor = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int32)
                self.ascendc_last_wp = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int32)
                self.ascendc_last_fl = torch.zeros((self.compact_slots,), device=dev, dtype=torch.int32)
            self.initialized = True

        if layer_key not in self.layer_caches:
            self.layer_order.append(layer_key)
            if self.backend == "triton":
                d_c = torch.zeros(
                    (self.compact_slots, num_v_heads, self.ring_window, head_v_dim),
                    device=dev,
                    dtype=torch.bfloat16,
                )
                k_c = torch.zeros(
                    (self.compact_slots, num_k_heads, self.ring_window, head_k_dim),
                    device=dev,
                    dtype=torch.bfloat16,
                )
                g_c = torch.zeros(
                    (self.compact_slots, num_v_heads, self.ring_window),
                    device=dev,
                    dtype=torch.float32,
                )
            else:
                ring_total = 2 * self.ring_window
                d_c = torch.zeros(
                    (self.compact_slots, num_v_heads, ring_total, head_v_dim),
                    device=dev,
                    dtype=torch.float16,
                )
                k_c = torch.zeros(
                    (self.compact_slots, num_k_heads, ring_total, head_k_dim),
                    device=dev,
                    dtype=torch.float16,
                )
                g_c = torch.ones(
                    (self.compact_slots, num_v_heads, ring_total),
                    device=dev,
                    dtype=torch.float32,
                )
            self.layer_caches[layer_key] = (d_c, k_c, g_c)

    def on_prefill(self, layer_key: str, prefill_indices: torch.Tensor) -> None:
        """Reset ring cursors on prefill-to-decode handoff (leader layer only)."""
        if not self.initialized or layer_key != self.first_layer_key:
            return
        assert self.slot_to_buf is not None
        slots = [int(x) for x in prefill_indices.reshape(-1).tolist() if int(x) > self.null_block_id]
        if not slots:
            return
        for s in slots:
            b = self.host_slot_map.get(s)
            if b is None:
                b = self.next_buf_id
                self.next_buf_id = 1 if (self.next_buf_id + 1 >= self.compact_slots) else (self.next_buf_id + 1)
                self.host_slot_map[s] = b
            self.slot_to_buf[s] = b
            if self.backend == "triton":
                assert self.slot_step is not None
                assert self.spec_write_pos is not None
                assert self.spec_cache_base is not None
                assert self.spec_is_flush is not None
                self.slot_step[b] = 0
                self.spec_write_pos[b] = 0
                self.spec_cache_base[b] = 0
                self.spec_is_flush[b] = 0
            else:
                assert self.ascendc_cursor is not None
                assert self.ascendc_last_wp is not None
                assert self.ascendc_last_fl is not None
                self.ascendc_cursor[b] = 0
                self.ascendc_last_wp[b] = 0
                self.ascendc_last_fl[b] = 0
        self.stats["prefill_resets"] += len(slots)

    def get_out_buf(self, num_tokens: int, hv: int, v: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        key = (num_tokens, hv, v, dtype)
        t = self._out_bufs.get(key)
        if t is None:
            t = torch.empty((num_tokens, hv, v), device=device, dtype=dtype)
            self._out_bufs[key] = t
        return t

    def _prepare_normal_step(
        self,
        layer_key: str,
        state_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.slot_to_buf is not None
        B = int(state_indices.shape[0])
        if (
            layer_key == self.first_layer_key
            or self._cur_normal_snap is None
            or self._cur_normal_snap[0].shape[0] != B
        ):
            bufs = self._normal_step_bufs.get(B)
            if bufs is None:
                dev = state_indices.device
                fl_dtype = torch.int8 if self.backend == "triton" else torch.int32
                bufs = (
                    torch.empty((B,), device=dev, dtype=torch.int32),
                    torch.empty((B,), device=dev, dtype=torch.int32),
                    torch.empty((B,), device=dev, dtype=fl_dtype),
                )
                self._normal_step_bufs[B] = bufs
            buf_out, wp_out, fl_out = bufs
            blk = max(16, triton.next_power_of_2(max(1, B)))
            s_i32 = state_indices.to(torch.int32).contiguous()
            if self.backend == "triton":
                assert self.slot_step is not None
                _triton_advance_normal_cursors_kernel[(1,)](
                    s_i32,
                    self.slot_to_buf,
                    self.slot_step,
                    buf_out,
                    wp_out,
                    fl_out,
                    B,
                    BUFFER_LEN_C=self.ring_window,
                    NULL_BLOCK_ID_C=self.null_block_id,
                    BLOCK=blk,
                )
            else:
                assert self.ascendc_cursor is not None
                assert self.ascendc_last_wp is not None
                assert self.ascendc_last_fl is not None
                _ascendc_ring_prepare_kernel[(1,)](
                    s_i32,
                    self.slot_to_buf,
                    self.ascendc_cursor,
                    self.ascendc_last_wp,
                    self.ascendc_last_fl,
                    s_i32,
                    buf_out,
                    wp_out,
                    fl_out,
                    B,
                    RING_WINDOW=self.ring_window,
                    AUTO_ADVANCE_ONE=True,
                    SEQ_LEN_CONST=1,
                    NULL_BLOCK_ID_C=self.null_block_id,
                    BLOCK=blk,
                )
            self._cur_normal_snap = bufs
        return self._cur_normal_snap

    def forward_normal_decode(
        self,
        layer_key: str,
        *,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        scale: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.ensure_layer(layer_key, ssm_state, num_k_heads, num_v_heads, head_k_dim, head_v_dim)
        B = int(mixed_qkv.shape[0])
        if out is None:
            out = self.get_out_buf(B, num_v_heads, head_v_dim, mixed_qkv.dtype, mixed_qkv.device)

        self.stats["normal_decode_calls"] += 1
        if _is_npu_capturing():
            self.stats["capture_calls"] += 1

        s_i32 = state_indices.to(torch.int32).contiguous()
        d_c, k_c, g_c = self.layer_caches[layer_key]
        buf_idx, wp, fl = self._prepare_normal_step(layer_key, s_i32)

        if self.backend == "triton":
            gdn_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                initial_state=ssm_state,
                d_cache=d_c,
                k_cache=k_c,
                g_cache=g_c,
                out=out,
                ssm_state_indices=s_i32,
                buf_state_indices=buf_idx,
                write_pos=wp,
                is_flush=fl,
                scale=scale,
                use_qk_l2norm_in_kernel=True,
                has_flush=True,
                has_non_flush=True,
                use_cube_bmm_flush=False,
                null_block_id=self.null_block_id,
            )
            return out

        q_dim = num_k_heads * head_k_dim
        q3 = mixed_qkv[:, :q_dim].view(B, num_k_heads, head_k_dim)
        k3 = mixed_qkv[:, q_dim : 2 * q_dim].view(B, num_k_heads, head_k_dim)
        v3 = mixed_qkv[:, 2 * q_dim :].view(B, num_v_heads, head_v_dim)
        seq_lens = self._normal_seq_lens_1.get(B)
        if seq_lens is None:
            seq_lens = torch.ones((B,), device=mixed_qkv.device, dtype=torch.int32)
            self._normal_seq_lens_1[B] = seq_lens

        ring_out_op = _lookup_ascendc_ring_out_op()
        assert ring_out_op is not None
        ring_out_op(
            q3,
            k3,
            v3,
            b,
            ssm_state,
            d_c,
            k_c,
            g_c,
            seq_lens,
            s_i32,
            buf_idx,
            wp,
            fl,
            out,
            g=None,
            a=a,
            A_log=A_log,
            dt_bias=dt_bias,
            scale_value=float(scale),
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            seq_len_mode=3,
            null_block_id=self.null_block_id,
        )
        return out

    def _prepare_spec_step(
        self,
        layer_key: str,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        max_spec_len: int,
    ) -> dict[str, Any]:
        assert self.slot_to_buf is not None
        B = int(state_indices.shape[0])
        if (
            layer_key == self.first_layer_key
            or self._cur_spec_snap is None
            or self._cur_spec_snap["B"] != B
        ):
            dev = state_indices.device
            s_i32 = state_indices.to(torch.int32).contiguous()
            qsl_i32 = query_start_loc.to(torch.int32).contiguous()
            blk = max(16, triton.next_power_of_2(max(1, B)))

            if self.backend == "triton":
                bufs = self._spec_step_bufs.get(B)
                if bufs is None:
                    buf_out = torch.empty((B,), device=dev, dtype=torch.int32)
                    dummy = torch.empty((1,), device=dev, dtype=torch.int32)
                    bufs = (buf_out, dummy, dummy)
                    self._spec_step_bufs[B] = bufs
                buf_out = bufs[0]
                _map_state_to_buf_kernel[(1,)](
                    s_i32,
                    self.slot_to_buf,
                    buf_out,
                    B,
                    NULL_BLOCK_ID_C=self.null_block_id,
                    BLOCK=blk,
                )
                self._cur_spec_snap = {
                    "B": B,
                    "buf_indices": buf_out,
                    "state_indices": s_i32,
                    "query_start_loc": qsl_i32,
                    "max_spec_len": int(max_spec_len),
                }
            else:
                assert self.ascendc_cursor is not None
                assert self.ascendc_last_wp is not None
                assert self.ascendc_last_fl is not None
                bufs = self._spec_step_bufs.get(B)
                if bufs is None:
                    bufs = (
                        torch.empty((B,), device=dev, dtype=torch.int32),
                        torch.empty((B,), device=dev, dtype=torch.int32),
                        torch.empty((B,), device=dev, dtype=torch.int32),
                    )
                    self._spec_step_bufs[B] = bufs
                buf_out, wp_out, fl_out = bufs
                seq_lens = self._spec_seq_lens_bufs.get(B)
                if seq_lens is None:
                    seq_lens = torch.empty((B,), device=dev, dtype=torch.int32)
                    self._spec_seq_lens_bufs[B] = seq_lens
                torch.sub(qsl_i32[1:], qsl_i32[:-1], out=seq_lens)
                _ascendc_ring_prepare_kernel[(1,)](
                    s_i32,
                    self.slot_to_buf,
                    self.ascendc_cursor,
                    self.ascendc_last_wp,
                    self.ascendc_last_fl,
                    seq_lens,
                    buf_out,
                    wp_out,
                    fl_out,
                    B,
                    RING_WINDOW=self.ring_window,
                    AUTO_ADVANCE_ONE=False,
                    SEQ_LEN_CONST=0,
                    NULL_BLOCK_ID_C=self.null_block_id,
                    BLOCK=blk,
                )
                self._cur_spec_snap = {
                    "B": B,
                    "buf_indices": buf_out,
                    "write_pos": wp_out,
                    "is_flush": fl_out,
                    "seq_lens": seq_lens,
                    "state_indices": s_i32,
                    "query_start_loc": qsl_i32,
                    "max_spec_len": int(max_spec_len),
                }
        assert self._cur_spec_snap is not None
        return self._cur_spec_snap

    def forward_spec_verify(
        self,
        layer_key: str,
        *,
        mixed_qkv: torch.Tensor | None = None,
        q: torch.Tensor | None = None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        checkpoint_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        max_spec_len: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        scale: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.ensure_layer(layer_key, checkpoint_state, num_k_heads, num_v_heads, head_k_dim, head_v_dim)
        if mixed_qkv is not None:
            T = int(mixed_qkv.shape[0])
            in_dtype, in_dev = mixed_qkv.dtype, mixed_qkv.device
        else:
            assert q is not None and k is not None and v is not None
            T = int(q.shape[0])
            in_dtype, in_dev = q.dtype, q.device
        if out is None:
            out = self.get_out_buf(T, num_v_heads, head_v_dim, in_dtype, in_dev)

        self.stats["spec_verify_calls"] += 1
        if _is_npu_capturing():
            self.stats["capture_calls"] += 1

        snap = self._prepare_spec_step(layer_key, state_indices, query_start_loc, max_spec_len)
        d_c, k_c, g_c = self.layer_caches[layer_key]

        if self.backend == "triton":
            assert self.spec_write_pos is not None
            assert self.spec_cache_base is not None
            assert self.spec_is_flush is not None
            if mixed_qkv is None:
                assert q is not None and k is not None and v is not None
                mixed_qkv = torch.cat([q.reshape(T, -1), k.reshape(T, -1), v.reshape(T, -1)], dim=-1).contiguous()
            gdn_replayssm_spec_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                checkpoint_state=checkpoint_state,
                d_cache=d_c,
                k_cache=k_c,
                g_cache=g_c,
                out=out,
                query_start_loc=snap["query_start_loc"],
                ssm_state_indices=snap["state_indices"],
                write_pos=self.spec_write_pos,
                cache_base=self.spec_cache_base,
                is_flush=self.spec_is_flush,
                max_cache_len=self.ring_window,
                max_spec_len=max_spec_len,
                scale=scale,
                use_qk_l2norm_in_kernel=True,
                null_block_id=self.null_block_id,
                launch_mode="both",
                use_cube_bmm_flush=False,
                buf_state_indices=snap["buf_indices"],
            )
            return out

        if q is not None and k is not None and v is not None:
            q3, k3, v3 = q, k, v
        else:
            assert mixed_qkv is not None
            q_dim = num_k_heads * head_k_dim
            q3 = mixed_qkv[:, :q_dim].view(T, num_k_heads, head_k_dim)
            k3 = mixed_qkv[:, q_dim : 2 * q_dim].view(T, num_k_heads, head_k_dim)
            v3 = mixed_qkv[:, 2 * q_dim :].view(T, num_v_heads, head_v_dim)

        ring_out_op = _lookup_ascendc_ring_out_op()
        assert ring_out_op is not None
        ring_out_op(
            q3,
            k3,
            v3,
            b,
            checkpoint_state,
            d_c,
            k_c,
            g_c,
            snap["query_start_loc"],
            snap["state_indices"],
            snap["buf_indices"],
            snap["write_pos"],
            snap["is_flush"],
            out,
            g=None,
            a=a,
            A_log=A_log,
            dt_bias=dt_bias,
            scale_value=float(scale),
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            seq_len_mode=2,
            null_block_id=self.null_block_id,
        )
        return out

    def commit_spec(
        self,
        commit_lens: torch.Tensor,
        *,
        state_indices: torch.Tensor | None = None,
        max_spec_len: int | None = None,
    ) -> None:
        """ACLGraph-replay-safe O(1) post-sampling cursor commit shared across a KV group."""
        if not self.initialized:
            return
        n_rows = int(commit_lens.numel())
        if n_rows <= 0:
            return
        assert self.slot_to_buf is not None
        if state_indices is None:
            assert self._cur_spec_snap is not None
            state_indices = self._cur_spec_snap["state_indices"]
        s_i32 = state_indices[:n_rows].to(torch.int32).contiguous()
        cl_i32 = commit_lens[:n_rows].to(torch.int32).contiguous()
        blk = max(16, triton.next_power_of_2(max(1, n_rows)))
        self.stats["spec_commit_calls"] += 1

        if self.backend == "triton":
            assert self.spec_write_pos is not None
            assert self.spec_cache_base is not None
            assert self.spec_is_flush is not None
            msl = int(
                max_spec_len
                if max_spec_len is not None
                else (self._cur_spec_snap["max_spec_len"] if self._cur_spec_snap else 4)
            )
            _triton_commit_by_state_idx_kernel[(1,)](
                s_i32,
                self.slot_to_buf,
                self.spec_write_pos,
                self.spec_cache_base,
                self.spec_is_flush,
                cl_i32,
                n_rows,
                MAX_CACHE_LEN=self.ring_window,
                MAX_SPEC_LEN=msl,
                CACHE_BUF_LEN=self.ring_window,
                BLOCK=blk,
                NULL_BLOCK_ID_C=self.null_block_id,
            )
        else:
            assert self.ascendc_cursor is not None
            assert self.ascendc_last_wp is not None
            assert self.ascendc_last_fl is not None
            _ascendc_ring_commit_kernel[(1,)](
                s_i32,
                self.slot_to_buf,
                cl_i32,
                self.ascendc_last_wp,
                self.ascendc_last_fl,
                self.ascendc_cursor,
                n_rows,
                RING_WINDOW=self.ring_window,
                NULL_BLOCK_ID_C=self.null_block_id,
                BLOCK=blk,
            )


# ---------------------------------------------------------------------------
# Operator-owned per-KV-cache-group registry (isolated across multi-group models)
# ---------------------------------------------------------------------------
_META_ID_TO_GROUP: dict[int, int] = {}
_PREFIX_TO_GROUP: dict[str, int] = {}
_PTR_TO_GROUP: dict[int, int] = {}
_GROUP_COORDS: dict[int, UnifiedReplaySSMCoordinator] = {}


def reset_gdn_replayssm_registry() -> None:
    """Clear operator-owned group coordinators (primarily for unit tests)."""
    _META_ID_TO_GROUP.clear()
    _PREFIX_TO_GROUP.clear()
    _PTR_TO_GROUP.clear()
    _GROUP_COORDS.clear()


def _get_group_coordinator(layer_prefix: str, ssm_state: torch.Tensor, meta: Any) -> UnifiedReplaySSMCoordinator:
    gid = _PREFIX_TO_GROUP.get(layer_prefix)
    if gid is None:
        mid = id(meta)
        gid = _META_ID_TO_GROUP.get(mid)
        if gid is None:
            gid = len(_GROUP_COORDS)
            _META_ID_TO_GROUP[mid] = gid
            ring_window = int(os.environ.get("VLLM_ASCEND_GDN_REPLAYSSM_RING_WINDOW", "16"))
            compact_slots = int(os.environ.get("VLLM_ASCEND_GDN_REPLAYSSM_COMPACT_SLOTS", "320"))
            _GROUP_COORDS[gid] = UnifiedReplaySSMCoordinator(
                backend="auto",
                ring_window=ring_window,
                max_compact_slots=compact_slots,
                null_block_id=NULL_BLOCK_ID,
            )
        _PREFIX_TO_GROUP[layer_prefix] = gid
    _PTR_TO_GROUP[int(ssm_state.data_ptr())] = gid
    return _GROUP_COORDS[gid]


def gdn_replayssm_run_decode(
    layer: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    attn_metadata: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one standard-decode (Q=1) Periodic-Checkpoint ReplaySSM layer step."""
    coord = _get_group_coordinator(layer.prefix, ssm_state, attn_metadata)
    recurrent_dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
    return coord.forward_normal_decode(
        layer.prefix,
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=layer.A_log,
        dt_bias=recurrent_dt_bias,
        ssm_state=ssm_state,
        state_indices=state_indices,
        num_k_heads=layer.num_k_heads // layer.tp_size,
        num_v_heads=layer.num_v_heads // layer.tp_size,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        scale=layer.head_k_dim**-0.5,
        out=out,
    )


def gdn_replayssm_run_spec_verify(
    layer: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    checkpoint_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    attn_metadata: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one speculative-verify (Q>=2) Periodic-Checkpoint ReplaySSM layer step."""
    coord = _get_group_coordinator(layer.prefix, checkpoint_state, attn_metadata)
    recurrent_dt_bias = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
    q2 = q.squeeze(0) if q.ndim == 4 else q
    k2 = k.squeeze(0) if k.ndim == 4 else k
    v2 = v.squeeze(0) if v.ndim == 4 else v
    a2 = a.squeeze(0) if a.ndim == 3 else a
    b2 = b.squeeze(0) if b.ndim == 3 else b
    out_s = out.squeeze(0) if (out is not None and out.ndim == 4) else out
    ret = coord.forward_spec_verify(
        layer.prefix,
        q=q2,
        k=k2,
        v=v2,
        a=a2,
        b=b2,
        A_log=layer.A_log,
        dt_bias=recurrent_dt_bias,
        checkpoint_state=checkpoint_state,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        max_spec_len=int(spec_query_len),
        num_k_heads=layer.num_k_heads // layer.tp_size,
        num_v_heads=layer.num_v_heads // layer.tp_size,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        scale=layer.head_k_dim**-0.5,
        out=out_s,
    )
    return ret.unsqueeze(0) if q.ndim == 4 else ret


def gdn_replayssm_commit_spec(
    first_layer_prefix: str | None,
    checkpoint_base_addr: int,
    commit_lens: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
) -> None:
    """Advance the KV-cache-group ring cursor in O(1) after rejection sampling."""
    gid = _PREFIX_TO_GROUP.get(first_layer_prefix) if first_layer_prefix is not None else None
    if gid is None:
        gid = _PTR_TO_GROUP.get(int(checkpoint_base_addr))
    if gid is None:
        return
    coord = _GROUP_COORDS[gid]
    batch = int(state_indices.numel())
    coord.commit_spec(
        commit_lens[:batch],
        state_indices=state_indices,
        max_spec_len=int(spec_query_len),
    )


def gdn_replayssm_on_prefill(
    layer: Any,
    ssm_state: torch.Tensor,
    prefill_state_indices: torch.Tensor | None,
    attn_metadata: Any,
) -> None:
    """Reset per-slot ring cursors on prefill-to-decode transition."""
    if prefill_state_indices is None:
        return
    coord = _get_group_coordinator(layer.prefix, ssm_state, attn_metadata)
    coord.ensure_layer(
        layer.prefix,
        ssm_state,
        layer.num_k_heads // layer.tp_size,
        layer.num_v_heads // layer.tp_size,
        layer.head_k_dim,
        layer.head_v_dim,
    )
    coord.on_prefill(layer.prefix, prefill_state_indices)
