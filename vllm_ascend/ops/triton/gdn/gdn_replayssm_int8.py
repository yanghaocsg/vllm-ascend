# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressed INT8-State & Decoupled Precision Anchor ReplaySSM GDN operators on Ascend.

Combines Qwen4-35B-A3B production optimizations with ReplaySSM's decoupled
precision architecture:
  1. **3.88x HBM Read Compression (1.031 B/elem)**: Non-flush steps read
     1-byte symmetric per-V-row INT8 state ``state_q[P, HV, V, K]`` + FP32
     scales ``state_scale[P, HV, V]`` using persistent Pure-AIV ``BV=128``.
  2. **Hoisted Per-Row Scale Algebra**:
     ``sum_k (S_q[v, k] * sc[v]) * x[k] = sc[v] * sum_k (S_q[v, k] * x[k])``
     removes per-element dequantize multiplies from the ``128 x 128`` inner loop.
  3. **Two Precision Modes**:
     - *Compact INT8 + Per-Row SR* (``state_anchor=None``): updates INT8
       checkpoint on ``1/L`` flushes using zero-2D-int-mul separable-hash
       stochastic rounding (3.88x total state HBM reduction: 60 -> 15.5 MB/seq
       across 30 Qwen4 layers).
     - *Decoupled Precision Anchor* (``state_anchor`` provided as FP32 / BF16 /
       FP16+SR): ``1/L`` flushes update the high-precision recurrence anchor
       and refresh the 1-byte INT8 read-copy in the same kernel pass, delivering
       3.88x non-flush HBM read reduction with zero cumulative INT8 drift across
       slow-decay (``alpha_0 >= 0.99``) GDN heads.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.gdn.gdn_replayssm_decode import (
    _get_gdn_replay_fl_scratch,
    _get_gdn_replay_scratch,
    _get_num_vectorcores,
    _gdn_fl_prep_dk_kernel,
    _gdn_replayssm_precompute_kernel,
    _is_npu_capturing,
)
from vllm_ascend.ops.triton.gdn.gdn_replayssm_spec import (
    _get_spec_fl_scratch,
    _get_spec_pre_scratch,
    _gdn_spec_fl_prep_kernel,
    _gdn_spec_precompute_kernel,
    commit_gdn_replayssm_spec,
)


@triton.jit
def _exp2i_f32(k):
    """Exact 2^k in float32 via IEEE-754 exponent bitcast."""
    return ((k.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def stochastic_round_fp16_ascend(x_f32, u01):
    """Portable PTX-free FP32 -> FP16 stochastic rounding for Ascend BiShengHIR.

    Consumes a uniform dither ``u01`` in ``[0, 1)`` and extracts the exact
    IEEE-754 float32 exponent via bitcast (zero ``tl.log`` / zero 2D ``vdiv``)
    to dither at the exact FP16 ULP across normal and subnormal ranges.
    """
    ax = tl.abs(x_f32)
    am = tl.maximum(ax, 2.0**-14)
    e = ((am.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
    e = tl.minimum(tl.maximum(e, -14), 16)
    ulp = tl.where(ax < 2.0**-14, 2.0**-24, _exp2i_f32(e - 10))
    inv_ulp = tl.where(ax < 2.0**-14, 2.0**24, _exp2i_f32(10 - e))
    q_mag = tl.floor(ax * inv_ulp + u01) * ulp
    q = tl.where(x_f32 < 0.0, -q_mag, q_mag)
    q = tl.minimum(tl.maximum(q, -65504.0), 65504.0)
    return q.to(tl.float16)


@triton.jit
def _hoist_col_dither_u01(o_k, seed_val):
    """Hoist loop-invariant 1D K-column uniform dither in ``[0, 1)`` outside persistent loops."""
    c_h = (o_k * 1664525 + seed_val * 1013904223 + 1013904223).to(tl.int32)
    c_h = (c_h ^ (c_h >> 16)) * 1103515245 + 12345
    c_h = c_h ^ (c_h >> 13)
    return (c_h & 0x7FFF).to(tl.float32) * (1.0 / 32768.0)


@triton.jit
def _per_row_sr_int8_quant(h_mat, c_u, i_n, i_hv, o_v, seed_val, HV: tl.constexpr, V: tl.constexpr):
    """Hoisted-column additive toroidal SR into symmetric per-V-row INT8.

    Uses 1D ``inv_sc = 127.0 / amax`` and FP32 additive toroidal wrap
    ``(r_u[v] + c_u[k]) mod 1`` in ``[0, 1)`` — zero 2D integer ops and zero
    2D divisions, keeping peak UB inside 192 KB at ``BV=64``.
    """
    amax = tl.maximum(tl.max(tl.abs(h_mat), axis=1), 1e-8)
    sc_new = amax * (1.0 / 127.0)
    inv_sc = 127.0 / amax
    r_h = ((i_n * HV + i_hv) * V + o_v + seed_val).to(tl.int32)
    r_h = (r_h ^ (r_h >> 16)) * 1103515245 + 12345
    r_h = r_h ^ (r_h >> 13)
    r_u = (r_h & 0x7FFF).to(tl.float32) * (1.0 / 32768.0)
    s_u = r_u[:, None] + c_u[None, :]
    u01 = s_u - tl.floor(s_u)
    q_f = tl.minimum(tl.maximum(tl.floor(h_mat * inv_sc[:, None] + u01), -127.0), 127.0)
    return q_f.to(tl.int8), sc_new, u01


def quantize_gdn_state_int8(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-V-row symmetric INT8 quantization for GDN state ``[slots, HV, V, K]``."""
    sf = state.float()
    amax = sf.abs().amax(dim=-1).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(sf / scale.unsqueeze(-1)), -127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def dequantize_gdn_state_int8(state_q: torch.Tensor, state_scale: torch.Tensor) -> torch.Tensor:
    return state_q.float() * state_scale.unsqueeze(-1)


@triton.jit
def _gdn_int8_nf_bv128_kernel(
    mixed_qkv,
    o,
    state_q,
    state_sc,
    d_cache,
    q_norm,
    k_norm,
    wq_in,
    wk_in,
    td_in,
    alpha_in,
    beta_in,
    cur_kq_in,
    buf_state_indices,
    write_pos,
    is_flush,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_sq_slot: tl.constexpr,
    stride_sc_slot: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_d_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Persistent Pure-AIV BV=128 INT8-State Non-Flush Kernel (hoisted scale algebra)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    ratio: tl.constexpr = HV // H
    hv_stride = HV * num_v_tiles
    total_tasks = B_batch * hv_stride

    o_k = tl.arange(0, K)
    o_c = tl.arange(0, BC)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        i_h = i_hv // ratio

        o_v = i_v * BV + tl.arange(0, BV)
        mask_v = o_v < V
        p_o = o + (i_n * HV + i_hv) * V + o_v

        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if buf_idx <= NULL_BLOCK_ID:
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty), mask=mask_v)
        elif tl.load(is_flush + i_n) == 0:
            b_wp = tl.load(write_pos + i_n).to(tl.int64)
            cache_valid = o_c < b_wp

            hk_base = (i_n * H + i_h) * K
            q_cs = tl.load(q_norm + hk_base + o_k)
            k_c = tl.load(k_norm + hk_base + o_k)

            # 1-byte INT8 state read + hoisted per-row scale multiply outside K-dot.
            sq_base = state_q + buf_idx * stride_sq_slot + i_hv * V * K
            sq_f = tl.load(sq_base + o_v[:, None] * K + o_k[None, :], mask=mask_v[:, None], other=0).to(tl.float32)
            sc = tl.load(state_sc + buf_idx * stride_sc_slot + i_hv * V + o_v, mask=mask_v, other=0.0).to(tl.float32)

            c_q = tl.sum(sq_f * q_cs[None, :], axis=1) * sc
            c_k = tl.sum(sq_f * k_c[None, :], axis=1) * sc

            p_d_main = d_cache + buf_idx * stride_d_slot + ((i_hv * MAX_CACHE_LEN + o_c[:, None]) * V + o_v[None, :])
            b_d_all = tl.load(p_d_main, mask=cache_valid[:, None] & mask_v[None, :], other=0.0).to(tl.float32)

            hv_c_base = (i_n * HV + i_hv) * MAX_CACHE_LEN + o_c
            wq = tl.load(wq_in + hv_c_base, mask=cache_valid, other=0.0)
            wk = tl.load(wk_in + hv_c_base, mask=cache_valid, other=0.0)
            b_td = tl.load(td_in + i_n * HV + i_hv)
            alpha_val = tl.load(alpha_in + i_n * HV + i_hv)
            beta_val = tl.load(beta_in + i_n * HV + i_hv)
            cur_kq = tl.load(cur_kq_in + i_n * H + i_h)

            b_v = tl.load(
                mixed_qkv + i_n * stride_mixed_qkv_tok + (2 * H * K) + i_hv * V + o_v,
                mask=mask_v,
                other=0.0,
            ).to(tl.float32)

            b_state_q = (b_td * c_q + tl.sum(b_d_all * wq[:, None], axis=0)) * alpha_val
            b_state_k = (b_td * c_k + tl.sum(b_d_all * wk[:, None], axis=0)) * alpha_val
            b_d = beta_val * (b_v - b_state_k)
            b_o = b_state_q + b_d * cur_kq

            p_d_cur = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + b_wp) * V + o_v
            tl.store(p_d_cur, b_d.to(p_d_cur.dtype.element_ty), mask=mask_v)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)


@triton.jit
def _gdn_int8_fl_finish_sr_kernel(
    mixed_qkv,
    o,
    state_q,
    state_sc,
    state_anchor,
    delta_s,
    q_norm,
    k_norm,
    td_in,
    alpha_in,
    beta_in,
    ssm_state_indices,
    buf_state_indices,
    is_flush,
    seed_val,
    B_batch,
    num_v_tiles,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_sq_slot: tl.constexpr,
    stride_sc_slot: tl.constexpr,
    stride_anchor_slot: tl.constexpr,
    stride_anchor_head: tl.constexpr,
    stride_anchor_v: tl.constexpr,
    stride_anchor_k: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
    ANCHOR_FP16_SR: tl.constexpr,
):
    """Fused Cube-BMM flush finish + optional high-precision anchor update + INT8 SR refresh."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    ratio: tl.constexpr = HV // H
    hv_stride = HV * num_v_tiles
    total_tasks = B_batch * hv_stride
    o_k = tl.arange(0, K)
    c_u = _hoist_col_dither_u01(o_k, seed_val)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        i_h = i_hv // ratio

        o_v = i_v * BV + tl.arange(0, BV)
        mask_v = o_v < V
        p_o = o + (i_n * HV + i_hv) * V + o_v

        buf_idx = tl.load(buf_state_indices + i_n * stride_indices_seq).to(tl.int64)
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
        if buf_idx <= NULL_BLOCK_ID:
            tl.store(p_o, tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty), mask=mask_v)
        elif tl.load(is_flush + i_n) != 0:
            hk_base = (i_n * H + i_h) * K
            b_q = tl.load(q_norm + hk_base + o_k)
            b_k = tl.load(k_norm + hk_base + o_k)
            b_td = tl.load(td_in + i_n * HV + i_hv)
            alpha_val = tl.load(alpha_in + i_n * HV + i_hv)
            beta_val = tl.load(beta_in + i_n * HV + i_hv)

            p_sq = state_q + buf_idx * stride_sq_slot + (i_hv * V + o_v[:, None]) * K + o_k[None, :]
            p_sc = state_sc + buf_idx * stride_sc_slot + i_hv * V + o_v
            ds_base = delta_s + (i_n * HV + i_hv) * V * K
            dmat = tl.load(ds_base + o_v[:, None] * K + o_k[None, :], mask=mask_v[:, None], other=0.0).to(tl.float32)

            if HAS_ANCHOR:
                p_anc = (
                    state_anchor
                    + state_idx * stride_anchor_slot
                    + i_hv * stride_anchor_head
                    + o_v[:, None] * stride_anchor_v
                    + o_k[None, :] * stride_anchor_k
                )
                s_old_td = tl.load(p_anc, mask=mask_v[:, None], other=0.0).to(tl.float32) * b_td
            else:
                sq_old = tl.load(p_sq, mask=mask_v[:, None], other=0).to(tl.float32)
                sc_old = tl.load(p_sc, mask=mask_v, other=0.0).to(tl.float32)
                s_old_td = sq_old * (sc_old * b_td)[:, None]

            h_mat = (s_old_td + dmat) * alpha_val

            b_v = tl.load(
                mixed_qkv + i_n * stride_mixed_qkv_tok + (2 * H * K) + i_hv * V + o_v,
                mask=mask_v,
                other=0.0,
            ).to(tl.float32)
            sk = tl.sum(h_mat * b_k[None, :], axis=1)
            b_d = beta_val * (b_v - sk)
            h_mat = h_mat + b_d[:, None] * b_k[None, :]
            b_o = tl.sum(h_mat * b_q[None, :], axis=1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

            q_i8, sc_new, u01 = _per_row_sr_int8_quant(h_mat, c_u, i_n, i_hv, o_v, seed_val, HV, V)
            tl.store(p_sq, q_i8, mask=mask_v[:, None])
            tl.store(p_sc, sc_new, mask=mask_v)
            if HAS_ANCHOR:
                if ANCHOR_FP16_SR:
                    tl.store(p_anc, stochastic_round_fp16_ascend(h_mat, u01), mask=mask_v[:, None])
                else:
                    tl.store(p_anc, h_mat.to(p_anc.dtype.element_ty), mask=mask_v[:, None])


@triton.jit
def _gdn_spec_int8_nf_aiv_kernel(
    mixed_qkv,
    o,
    state_q,
    state_sc,
    d_cache,
    q_norm,
    k_norm,
    alpha_in,
    beta_in,
    td_in,
    rep_dec_in,
    hist_kq_in,
    hist_kk_in,
    spec_kq_in,
    spec_kk_in,
    cur_kq_in,
    query_start_loc,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    B_batch,
    num_v_tiles,
    stride_mqkv_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_sq_slot: tl.constexpr,
    stride_sc_slot: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Persistent Pure-AIV BV=128 Spec Verify on 1-byte INT8 state (hoisted scale)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    ratio = HV // H

    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_c = tl.arange(0, BC)
    o_s = tl.arange(0, BS)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        rem = task_id % hv_stride
        i_hv = rem // num_v_tiles
        i_v = rem % num_v_tiles
        i_h = i_hv // ratio

        o_v = i_v * BV + tl.arange(0, BV)
        mask_v = o_v < V

        bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
        eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
        spec_len = eos - bos
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)

        if buf_idx <= NULL_BLOCK_ID:
            for s in range(BS):
                if s < spec_len:
                    p_os = o + (bos + s) * stride_o_t + i_hv * V + o_v
                    tl.store(p_os, tl.zeros([BV], dtype=tl.float32).to(p_os.dtype.element_ty), mask=mask_v)
        elif tl.load(is_flush_flags + buf_idx) == 0:
            b_wp = tl.load(write_pos + buf_idx).to(tl.int64)
            b_wp_i = b_wp.to(tl.int32)
            b_base = tl.load(cache_base + buf_idx).to(tl.int32)
            cache_valid = o_c < b_wp
            phys_c = (b_base + o_c) & (MAX_CACHE_LEN - 1)

            cur_td = tl.load(td_in + i_n * HV + i_hv)
            b_rep_dec = tl.load(rep_dec_in + (i_n * HV + i_hv) * BC + o_c)

            p_d_hist = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_c[:, None]) * V + o_v[None, :]
            cur_d = (
                tl.load(p_d_hist, mask=cache_valid[:, None] & mask_v[None, :], other=0.0).to(tl.float32)
                * b_rep_dec[:, None]
            )

            p_sq = state_q + buf_idx * stride_sq_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            b_sq = tl.load(p_sq, mask=mask_v[:, None] & mask_k[None, :], other=0).to(tl.float32)
            sc = tl.load(state_sc + buf_idx * stride_sc_slot + i_hv * V + o_v, mask=mask_v, other=0.0).to(tl.float32)

            spec_d = tl.zeros([BS, BV], dtype=tl.float32)
            for s in range(BS):
                if s < spec_len:
                    tok = bos + s
                    alpha_s = tl.load(alpha_in + (i_n * BS + s) * HV + i_hv)
                    beta_s = tl.load(beta_in + (i_n * BS + s) * HV + i_hv)
                    qk_off = ((i_n * BS + s) * H + i_h) * K + o_k
                    q_s = tl.load(q_norm + qk_off, mask=mask_k, other=0.0)
                    k_s = tl.load(k_norm + qk_off, mask=mask_k, other=0.0)
                    v_s = tl.load(
                        mixed_qkv + tok * stride_mqkv_t + 2 * H * K + i_hv * V + o_v,
                        mask=mask_v,
                        other=0.0,
                    ).to(tl.float32)

                    cur_td = cur_td * alpha_s
                    cur_d = cur_d * alpha_s
                    spec_d = spec_d * alpha_s

                    td_sc = cur_td * sc
                    c_q = tl.sum(b_sq * q_s[None, :], axis=1)
                    c_k = tl.sum(b_sq * k_s[None, :], axis=1)

                    h_off = ((i_n * BS + s) * H + i_h) * BC + o_c
                    wq_hist = tl.load(hist_kq_in + h_off)
                    wk_hist = tl.load(hist_kk_in + h_off)
                    s_off = ((i_n * BS + s) * H + i_h) * BS + o_s
                    wq_spec = tl.load(spec_kq_in + s_off)
                    wk_spec = tl.load(spec_kk_in + s_off)
                    cur_kq = tl.load(cur_kq_in + (i_n * BS + s) * H + i_h)

                    s_prev_q = (
                        td_sc * c_q
                        + tl.sum(cur_d * wq_hist[:, None], axis=0)
                        + tl.sum(spec_d * wq_spec[:, None], axis=0)
                    )
                    s_prev_k = (
                        td_sc * c_k
                        + tl.sum(cur_d * wk_hist[:, None], axis=0)
                        + tl.sum(spec_d * wk_spec[:, None], axis=0)
                    )
                    d_s = beta_s * (v_s - s_prev_k)
                    o_s_val = s_prev_q + d_s * cur_kq

                    p_os = o + tok * stride_o_t + i_hv * V + o_v
                    tl.store(p_os, o_s_val.to(p_os.dtype.element_ty), mask=mask_v)

                    phys_s = (b_base + b_wp_i + s) & (MAX_CACHE_LEN - 1)
                    can_store = (b_wp + s) < MAX_CACHE_LEN
                    p_cur_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_s) * V + o_v
                    tl.store(p_cur_d, d_s.to(p_cur_d.dtype.element_ty), mask=mask_v & can_store)
                    spec_d = tl.where((o_s == s)[:, None], d_s[None, :], spec_d)


@triton.jit
def _gdn_spec_int8_fl_finish_sr_kernel(
    mixed_qkv,
    o,
    state_q,
    state_sc,
    state_anchor,
    delta_s,
    td_in,
    d_cache,
    q_norm,
    k_norm,
    alpha_in,
    beta_in,
    spec_kq_in,
    spec_kk_in,
    cur_kq_in,
    query_start_loc,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    seed_val,
    B_batch,
    num_v_tiles,
    stride_mqkv_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_sq_slot: tl.constexpr,
    stride_sc_slot: tl.constexpr,
    stride_anchor_slot: tl.constexpr,
    stride_anchor_head: tl.constexpr,
    stride_anchor_v: tl.constexpr,
    stride_anchor_k: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
    ANCHOR_FP16_SR: tl.constexpr,
):
    """Cube-BMM spec flush + optional decoupled anchor persist + per-row INT8 SR."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    ratio = HV // H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_s = tl.arange(0, BS)
    c_u = _hoist_col_dither_u01(o_k, seed_val)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        if buf_idx > NULL_BLOCK_ID:
            if tl.load(is_flush_flags + buf_idx) != 0:
                rem = task_id % hv_stride
                i_hv = rem // num_v_tiles
                i_v = rem % num_v_tiles
                i_h = i_hv // ratio
                o_v = i_v * BV + tl.arange(0, BV)
                mask_v = o_v < V
                mask_vk = mask_v[:, None] & mask_k[None, :]

                bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
                eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
                spec_len = eos - bos
                b_wp = tl.load(write_pos + buf_idx).to(tl.int64)
                b_wp_i = b_wp.to(tl.int32)
                b_base = tl.load(cache_base + buf_idx).to(tl.int32)

                td = tl.load(td_in + i_n * HV + i_hv)
                p_sq = state_q + buf_idx * stride_sq_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                p_sc = state_sc + buf_idx * stride_sc_slot + i_hv * V + o_v
                p_ds = delta_s + (i_n * HV + i_hv) * V * K + o_v[:, None] * K + o_k[None, :]

                if HAS_ANCHOR:
                    p_anc = (
                        state_anchor
                        + state_idx * stride_anchor_slot
                        + i_hv * stride_anchor_head
                        + o_v[:, None] * stride_anchor_v
                        + o_k[None, :] * stride_anchor_k
                    )
                    s_old_td = tl.load(p_anc, mask=mask_vk, other=0.0).to(tl.float32) * td
                else:
                    sq_old = tl.load(p_sq, mask=mask_vk, other=0).to(tl.float32)
                    sc_old = tl.load(p_sc, mask=mask_v, other=0.0).to(tl.float32)
                    s_old_td = sq_old * (sc_old * td)[:, None]

                b_sw = s_old_td + tl.load(p_ds, mask=mask_vk, other=0.0).to(tl.float32)

                cur_td = 1.0
                spec_d = tl.zeros([BS, BV], dtype=tl.float32)
                for s in range(BS):
                    if s < spec_len:
                        tok = bos + s
                        alpha_s = tl.load(alpha_in + (i_n * BS + s) * HV + i_hv)
                        beta_s = tl.load(beta_in + (i_n * BS + s) * HV + i_hv)
                        qk_off = ((i_n * BS + s) * H + i_h) * K + o_k
                        q_s = tl.load(q_norm + qk_off, mask=mask_k, other=0.0)
                        k_s = tl.load(k_norm + qk_off, mask=mask_k, other=0.0)
                        v_s = tl.load(
                            mixed_qkv + tok * stride_mqkv_t + 2 * H * K + i_hv * V + o_v,
                            mask=mask_v,
                            other=0.0,
                        ).to(tl.float32)

                        cur_td = cur_td * alpha_s
                        spec_d = spec_d * alpha_s

                        c_q = tl.sum(b_sw * q_s[None, :], axis=1)
                        c_k = tl.sum(b_sw * k_s[None, :], axis=1)
                        s_off = ((i_n * BS + s) * H + i_h) * BS + o_s
                        wq_spec = tl.load(spec_kq_in + s_off)
                        wk_spec = tl.load(spec_kk_in + s_off)
                        cur_kq = tl.load(cur_kq_in + (i_n * BS + s) * H + i_h)

                        s_prev_q = cur_td * c_q + tl.sum(spec_d * wq_spec[:, None], axis=0)
                        s_prev_k = cur_td * c_k + tl.sum(spec_d * wk_spec[:, None], axis=0)
                        d_s = beta_s * (v_s - s_prev_k)
                        o_s_val = s_prev_q + d_s * cur_kq

                        p_os = o + tok * stride_o_t + i_hv * V + o_v
                        tl.store(p_os, o_s_val.to(p_os.dtype.element_ty), mask=mask_v)

                        phys_s = (b_base + b_wp_i + s) & (MAX_CACHE_LEN - 1)
                        p_cur_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_s) * V + o_v
                        tl.store(p_cur_d, d_s.to(p_cur_d.dtype.element_ty), mask=mask_v)
                        spec_d = tl.where((o_s == s)[:, None], d_s[None, :], spec_d)

                q_i8, sc_new, u01 = _per_row_sr_int8_quant(b_sw, c_u, i_n, i_hv, o_v, seed_val, HV, V)
                tl.store(p_sq, q_i8, mask=mask_vk)
                tl.store(p_sc, sc_new, mask=mask_v)
                if HAS_ANCHOR:
                    if ANCHOR_FP16_SR:
                        tl.store(p_anc, stochastic_round_fp16_ascend(b_sw, u01), mask=mask_vk)
                    else:
                        tl.store(p_anc, b_sw.to(p_anc.dtype.element_ty), mask=mask_vk)


@triton.jit
def _gdn_spec_int8_fl_aiv_kernel(
    mixed_qkv,
    o,
    state_q,
    state_sc,
    state_anchor,
    d_cache,
    k_cache,
    g_cache,
    q_norm,
    k_norm,
    alpha_in,
    beta_in,
    spec_kq_in,
    spec_kk_in,
    cur_kq_in,
    query_start_loc,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    seed_val,
    B_batch,
    n_v_tiles,
    stride_mqkv_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_sq_slot: tl.constexpr,
    stride_sc_slot: tl.constexpr,
    stride_anchor_slot: tl.constexpr,
    stride_anchor_head: tl.constexpr,
    stride_anchor_v: tl.constexpr,
    stride_anchor_k: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BS: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    HAS_ANCHOR: tl.constexpr,
    ANCHOR_FP16_SR: tl.constexpr,
):
    """Zero-sync Pure-AIV INT8 spec flush + fast-skip (ACLGraph-safe)."""
    any_fl = 0
    for b0 in range(0, B_batch, 128):
        o_b = b0 + tl.arange(0, 128)
        bm = o_b < B_batch
        bidx = tl.load(buf_state_indices + o_b * stride_indices, mask=bm, other=NULL_BLOCK_ID).to(tl.int64)
        valid = bm & (bidx > NULL_BLOCK_ID)
        fv = tl.load(is_flush_flags + bidx, mask=valid, other=0)
        any_fl = tl.maximum(any_fl, tl.max(fv, axis=0))
    if any_fl == 0:
        return

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * n_v_tiles
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_s = tl.arange(0, BS)
    c_u = _hoist_col_dither_u01(o_k, seed_val)

    for task in range(pid, total_tasks, num_progs):
        i_v = task % n_v_tiles
        tmp = task // n_v_tiles
        i_hv = tmp % HV
        i_n = tmp // HV
        i_h = i_hv // (HV // H)

        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        if buf_idx > NULL_BLOCK_ID:
            if tl.load(is_flush_flags + buf_idx) != 0:
                bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
                eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
                spec_len = eos - bos
                b_wp = tl.load(write_pos + buf_idx).to(tl.int32)
                b_base = tl.load(cache_base + buf_idx).to(tl.int32)

                o_v = i_v * BV + tl.arange(0, BV)
                mask_v = o_v < V
                mask_vk = mask_v[:, None] & mask_k[None, :]

                p_sq = state_q + buf_idx * stride_sq_slot + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                p_sc = state_sc + buf_idx * stride_sc_slot + i_hv * V + o_v
                if HAS_ANCHOR:
                    p_anc = (
                        state_anchor
                        + state_idx * stride_anchor_slot
                        + i_hv * stride_anchor_head
                        + o_v[:, None] * stride_anchor_v
                        + o_k[None, :] * stride_anchor_k
                    )
                    b_sw = tl.load(p_anc, mask=mask_vk, other=0.0).to(tl.float32)
                else:
                    sq_old = tl.load(p_sq, mask=mask_vk, other=0).to(tl.float32)
                    sc_old = tl.load(p_sc, mask=mask_v, other=0.0).to(tl.float32)
                    b_sw = sq_old * sc_old[:, None]

                for c in range(MAX_CACHE_LEN):
                    if c < b_wp:
                        phys_c = (b_base + c) & (MAX_CACHE_LEN - 1)
                        g_c = tl.load(g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_c).to(tl.float32)
                        alpha_c = tl.exp(g_c)
                        d_c = tl.load(
                            d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_c) * V + o_v,
                            mask=mask_v,
                            other=0.0,
                        ).to(tl.float32)
                        k_c = tl.load(
                            k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys_c) * K + o_k,
                            mask=mask_k,
                            other=0.0,
                        ).to(tl.float32)
                        b_sw = b_sw * alpha_c + d_c[:, None] * k_c[None, :]

                cur_td = 1.0
                spec_d = tl.zeros([BS, BV], dtype=tl.float32)
                for s in range(BS):
                    if s < spec_len:
                        tok = bos + s
                        alpha_s = tl.load(alpha_in + (i_n * BS + s) * HV + i_hv)
                        beta_s = tl.load(beta_in + (i_n * BS + s) * HV + i_hv)
                        qk_off = ((i_n * BS + s) * H + i_h) * K + o_k
                        q_s = tl.load(q_norm + qk_off, mask=mask_k, other=0.0)
                        k_s = tl.load(k_norm + qk_off, mask=mask_k, other=0.0)
                        v_s = tl.load(
                            mixed_qkv + tok * stride_mqkv_t + 2 * H * K + i_hv * V + o_v,
                            mask=mask_v,
                            other=0.0,
                        ).to(tl.float32)

                        cur_td = cur_td * alpha_s
                        spec_d = spec_d * alpha_s

                        c_q = tl.sum(b_sw * q_s[None, :], axis=1)
                        c_k = tl.sum(b_sw * k_s[None, :], axis=1)
                        s_off = ((i_n * BS + s) * H + i_h) * BS + o_s
                        wq_spec = tl.load(spec_kq_in + s_off)
                        wk_spec = tl.load(spec_kk_in + s_off)
                        cur_kq = tl.load(cur_kq_in + (i_n * BS + s) * H + i_h)

                        s_prev_q = cur_td * c_q + tl.sum(spec_d * wq_spec[:, None], axis=0)
                        s_prev_k = cur_td * c_k + tl.sum(spec_d * wk_spec[:, None], axis=0)
                        d_s = beta_s * (v_s - s_prev_k)
                        o_s_val = s_prev_q + d_s * cur_kq

                        p_os = o + tok * stride_o_t + i_hv * V + o_v
                        tl.store(p_os, o_s_val.to(p_os.dtype.element_ty), mask=mask_v)

                        phys_s = (b_base + b_wp + s) & (MAX_CACHE_LEN - 1)
                        p_cur_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_s) * V + o_v
                        tl.store(p_cur_d, d_s.to(p_cur_d.dtype.element_ty), mask=mask_v)
                        spec_d = tl.where((o_s == s)[:, None], d_s[None, :], spec_d)

                q_i8, sc_new, u01 = _per_row_sr_int8_quant(b_sw, c_u, i_n, i_hv, o_v, seed_val, HV, V)
                tl.store(p_sq, q_i8, mask=mask_vk)
                tl.store(p_sc, sc_new, mask=mask_v)
                if HAS_ANCHOR:
                    if ANCHOR_FP16_SR:
                        tl.store(p_anc, stochastic_round_fp16_ascend(b_sw, u01), mask=mask_vk)
                    else:
                        tl.store(p_anc, b_sw.to(p_anc.dtype.element_ty), mask=mask_vk)


def gdn_replayssm_int8_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_q: torch.Tensor,
    state_scale: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    write_pos: torch.Tensor,
    is_flush: torch.Tensor,
    *,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    has_flush: bool | None = None,
    has_non_flush: bool | None = None,
    state_anchor: torch.Tensor | None = None,
    buf_state_indices: torch.Tensor | None = None,
    null_block_id: int = 0,
    seed: int = 12345,
) -> torch.Tensor:
    """Ascend A3 INT8-State (or Decoupled Anchor + INT8 Read Copy) standard GDN decode."""
    B = mixed_qkv.shape[0]
    if B == 0:
        return out
    _, HV, V, K = state_q.shape
    H = ((mixed_qkv.shape[1] - HV * V) // 2) // K
    L = d_cache.shape[2]
    if scale is None:
        scale = K**-0.5
    BC = max(16, triton.next_power_of_2(L))
    BH = triton.next_power_of_2(H)
    BHV = triton.next_power_of_2(HV)
    BK = triton.next_power_of_2(K)
    num_vcores = _get_num_vectorcores()

    if is_flush.dtype == torch.bool:
        is_flush = is_flush.to(torch.int8)

    capturing = _is_npu_capturing()
    if has_flush is None and has_non_flush is None:
        if capturing:
            run_fl = True
            run_nf = True
        else:
            fl_sum = int(is_flush.to(torch.int32).sum().item())
            run_fl = fl_sum > 0
            run_nf = fl_sum < B
    else:
        run_fl = True if has_flush is None else bool(has_flush)
        run_nf = True if has_non_flush is None else bool(has_non_flush)

    buf_idx_t = ssm_state_indices if buf_state_indices is None else buf_state_indices
    q_norm, k_norm, wq, wk, td, alpha_b, beta_b, cur_kq = _get_gdn_replay_scratch(
        mixed_qkv.device, B, H, HV, K, L
    )

    if run_nf:
        pre_grid = (min(num_vcores, B),)
        _gdn_replayssm_precompute_kernel[pre_grid](
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            k_cache=k_cache,
            g_cache=g_cache,
            q_norm_out=q_norm,
            k_norm_out=k_norm,
            wq_out=wq,
            wk_out=wk,
            td_out=td,
            alpha_out=alpha_b,
            beta_out=beta_b,
            cur_kq_out=cur_kq,
            buf_state_indices=buf_idx_t,
            write_pos=write_pos,
            is_flush=is_flush,
            scale=scale,
            B_batch=B,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b.stride(0),
            stride_indices_seq=buf_idx_t.stride(0),
            stride_k_slot=k_cache.stride(0),
            stride_g_slot=g_cache.stride(0),
            H=H,
            HV=HV,
            BH=BH,
            BHV=BHV,
            K=K,
            BK=BK,
            BC=BC,
            MAX_CACHE_LEN=L,
            SOFTPLUS_BETA=1.0,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            NULL_BLOCK_ID=null_block_id,
        )
        BV_nf = min(128, V)
        nvt = triton.cdiv(V, BV_nf)
        nf_grid = (min(num_vcores, B * HV * nvt),)
        _gdn_int8_nf_bv128_kernel[nf_grid](
            mixed_qkv=mixed_qkv,
            o=out,
            state_q=state_q,
            state_sc=state_scale,
            d_cache=d_cache,
            q_norm=q_norm,
            k_norm=k_norm,
            wq_in=wq,
            wk_in=wk,
            td_in=td,
            alpha_in=alpha_b,
            beta_in=beta_b,
            cur_kq_in=cur_kq,
            buf_state_indices=buf_idx_t,
            write_pos=write_pos,
            is_flush=is_flush,
            B_batch=B,
            num_v_tiles=nvt,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_sq_slot=state_q.stride(0),
            stride_sc_slot=state_scale.stride(0),
            stride_indices_seq=buf_idx_t.stride(0),
            stride_d_slot=d_cache.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=BV_nf,
            BC=BC,
            MAX_CACHE_LEN=L,
            NULL_BLOCK_ID=null_block_id,
        )

    if run_fl:
        bmm_dtype = d_cache.dtype if d_cache.dtype in (torch.bfloat16, torch.float16) else torch.float32
        d_scaled_buf, k_hist_buf, delta_s_buf = _get_gdn_replay_fl_scratch(
            mixed_qkv.device, B, HV, V, K, L, bmm_dtype
        )
        prep_grid = (min(num_vcores, B * HV),)
        _gdn_fl_prep_dk_kernel[prep_grid](
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            d_scaled_out=d_scaled_buf,
            k_hist_out=k_hist_buf,
            td_out=td,
            alpha_out=alpha_b,
            beta_out=beta_b,
            q_norm_out=q_norm,
            k_norm_out=k_norm,
            buf_state_indices=buf_idx_t,
            write_pos=write_pos,
            is_flush=is_flush,
            scale=scale,
            B_batch=B,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b.stride(0),
            stride_indices_seq=buf_idx_t.stride(0),
            stride_d_slot=d_cache.stride(0),
            stride_k_slot=k_cache.stride(0),
            stride_g_slot=g_cache.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=triton.next_power_of_2(V),
            BC=BC,
            MAX_CACHE_LEN=L,
            SOFTPLUS_BETA=1.0,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            NULL_BLOCK_ID=null_block_id,
        )
        torch.bmm(d_scaled_buf, k_hist_buf, out=delta_s_buf)
        has_anchor = state_anchor is not None
        anchor_ref = state_anchor if state_anchor is not None else state_q
        a_slot, a_head, a_v, a_k = anchor_ref.stride()
        anchor_fp16_sr = has_anchor and anchor_ref.dtype == torch.float16
        # Keep peak UB well within 192 KB on Ascend A3 when holding anchor + delta_s + SR temps.
        if anchor_fp16_sr:
            fl_bv = min(16, V)
        elif has_anchor:
            fl_bv = min(32, V)
        else:
            fl_bv = min(64 if BK <= 128 else 32, V)
        fl_nvt = triton.cdiv(V, fl_bv)
        fin_grid = (min(num_vcores, B * HV * fl_nvt),)
        _gdn_int8_fl_finish_sr_kernel[fin_grid](
            mixed_qkv=mixed_qkv,
            o=out,
            state_q=state_q,
            state_sc=state_scale,
            state_anchor=anchor_ref,
            delta_s=delta_s_buf,
            q_norm=q_norm,
            k_norm=k_norm,
            td_in=td,
            alpha_in=alpha_b,
            beta_in=beta_b,
            ssm_state_indices=ssm_state_indices,
            buf_state_indices=buf_idx_t,
            is_flush=is_flush,
            seed_val=seed,
            B_batch=B,
            num_v_tiles=fl_nvt,
            stride_mixed_qkv_tok=mixed_qkv.stride(0),
            stride_sq_slot=state_q.stride(0),
            stride_sc_slot=state_scale.stride(0),
            stride_anchor_slot=a_slot,
            stride_anchor_head=a_head,
            stride_anchor_v=a_v,
            stride_anchor_k=a_k,
            stride_indices_seq=ssm_state_indices.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=fl_bv,
            NULL_BLOCK_ID=null_block_id,
            HAS_ANCHOR=has_anchor,
            ANCHOR_FP16_SR=anchor_fp16_sr,
        )
    return out


def gdn_replayssm_spec_int8_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_q: torch.Tensor,
    state_scale: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    *,
    max_cache_len: int = 16,
    max_spec_len: int = 4,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    launch_mode: str = "both",
    use_cube_bmm_flush: bool = True,
    state_anchor: torch.Tensor | None = None,
    buf_state_indices: torch.Tensor | None = None,
    seed: int = 12345,
) -> torch.Tensor:
    """Ascend A3 INT8-State (or Decoupled Anchor) circular-ring GDN spec verify."""
    if scale is None:
        scale = state_q.shape[-1] ** -0.5
    if is_flush.dtype != torch.int8:
        is_flush = is_flush.to(torch.int8)

    _, HV, V, K = state_q.shape
    H = ((mixed_qkv.shape[1] - HV * V) // 2) // K
    B = query_start_loc.shape[0] - 1
    if B <= 0:
        return out
    buf = d_cache.shape[2]
    if buf & (buf - 1) != 0:
        raise ValueError("GDN ReplaySSM spec INT8 cache requires a power-of-two buffer length")

    BK = triton.next_power_of_2(K)
    BH = triton.next_power_of_2(H)
    BHV = triton.next_power_of_2(HV)
    BS = max(4, triton.next_power_of_2(max_spec_len))
    BC = max(16, triton.next_power_of_2(max(1, max_cache_len - max_spec_len)))
    has_anchor = state_anchor is not None
    anchor_ref = state_anchor if state_anchor is not None else state_q
    anchor_fp16_sr = has_anchor and anchor_ref.dtype == torch.float16
    BV_nf = min(128 if (BK <= 128 and BC <= 16) else 64, triton.next_power_of_2(V))
    if anchor_fp16_sr:
        BV_fl = min(16, triton.next_power_of_2(V))
    elif has_anchor:
        BV_fl = min(32, triton.next_power_of_2(V))
    else:
        BV_fl = min(64 if BK <= 128 else 32, triton.next_power_of_2(V))

    num_vcores = _get_num_vectorcores()
    pre_grid = (min(num_vcores, B),)
    nf_nvt = triton.cdiv(V, BV_nf)
    fl_nvt = triton.cdiv(V, BV_fl)
    nf_grid = (min(num_vcores, B * HV * nf_nvt),)
    fl_grid = (min(num_vcores, B * HV * fl_nvt),)

    capturing = _is_npu_capturing()
    if capturing:
        use_cube_bmm_flush = False

    buf_idx_t = ssm_state_indices if buf_state_indices is None else buf_state_indices
    run_verify = launch_mode in ("both", "verify", "non_flush")
    run_flush = launch_mode in ("both", "flush")
    if launch_mode == "both" and use_cube_bmm_flush and not capturing:
        valid_slots = buf_idx_t[buf_idx_t > null_block_id].long()
        if valid_slots.numel() > 0:
            fl_sum = int(is_flush.index_select(0, valid_slots).to(torch.int32).sum().item())
            run_flush = fl_sum > 0
            run_verify = fl_sum < valid_slots.numel()
        else:
            run_flush = False

    (
        q_norm,
        k_norm,
        alpha_s,
        beta_s,
        td_nf,
        rep_dec,
        hist_kq,
        hist_kk,
        spec_kq,
        spec_kk,
        cur_kq,
    ) = _get_spec_pre_scratch(mixed_qkv.device, B, BS, H, HV, K, BC)

    if run_verify:
        _gdn_spec_precompute_kernel[pre_grid](
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k_cache,
            g_cache,
            q_norm,
            k_norm,
            alpha_s,
            beta_s,
            td_nf,
            rep_dec,
            hist_kq,
            hist_kk,
            spec_kq,
            spec_kk,
            cur_kq,
            query_start_loc,
            buf_idx_t,
            write_pos,
            cache_base,
            is_flush,
            scale,
            B,
            mixed_qkv.stride(0),
            a.stride(0),
            b.stride(0),
            k_cache.stride(0),
            g_cache.stride(0),
            query_start_loc.stride(0),
            buf_idx_t.stride(0),
            H=H,
            HV=HV,
            BH=BH,
            BHV=BHV,
            K=K,
            BK=BK,
            BS=BS,
            BC=BC,
            MAX_CACHE_LEN=buf,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            NULL_BLOCK_ID=null_block_id,
            PROCESS_FLUSH=False,
        )
        _gdn_spec_int8_nf_aiv_kernel[nf_grid](
            mixed_qkv,
            out,
            state_q,
            state_scale,
            d_cache,
            q_norm,
            k_norm,
            alpha_s,
            beta_s,
            td_nf,
            rep_dec,
            hist_kq,
            hist_kk,
            spec_kq,
            spec_kk,
            cur_kq,
            query_start_loc,
            buf_idx_t,
            write_pos,
            cache_base,
            is_flush,
            B,
            nf_nvt,
            mixed_qkv.stride(0),
            out.stride(0),
            state_q.stride(0),
            state_scale.stride(0),
            d_cache.stride(0),
            query_start_loc.stride(0),
            buf_idx_t.stride(0),
            H=H,
            HV=HV,
            K=K,
            V=V,
            BK=BK,
            BV=BV_nf,
            BS=BS,
            BC=BC,
            MAX_CACHE_LEN=buf,
            NULL_BLOCK_ID=null_block_id,
        )

    if run_flush:
        a_slot, a_head, a_v, a_k = anchor_ref.stride()

        if use_cube_bmm_flush:
            bmm_dtype = d_cache.dtype if d_cache.dtype in (torch.bfloat16, torch.float16) else torch.float32
            d_scaled_buf, k_hist_buf, delta_s_buf, td_buf = _get_spec_fl_scratch(
                mixed_qkv.device, B, HV, V, K, BC, bmm_dtype
            )
            prep_grid = (min(num_vcores, B * HV),)
            _gdn_spec_fl_prep_kernel[prep_grid](
                d_cache,
                k_cache,
                g_cache,
                d_scaled_buf,
                k_hist_buf,
                td_buf,
                buf_idx_t,
                write_pos,
                cache_base,
                is_flush,
                B,
                buf_idx_t.stride(0),
                d_cache.stride(0),
                k_cache.stride(0),
                g_cache.stride(0),
                H=H,
                HV=HV,
                K=K,
                V=V,
                BK=BK,
                BV=triton.next_power_of_2(V),
                BC=BC,
                MAX_CACHE_LEN=buf,
                NULL_BLOCK_ID=null_block_id,
            )
            torch.bmm(d_scaled_buf, k_hist_buf, out=delta_s_buf)

        _gdn_spec_precompute_kernel[pre_grid](
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            k_cache,
            g_cache,
            q_norm,
            k_norm,
            alpha_s,
            beta_s,
            td_nf,
            rep_dec,
            hist_kq,
            hist_kk,
            spec_kq,
            spec_kk,
            cur_kq,
            query_start_loc,
            buf_idx_t,
            write_pos,
            cache_base,
            is_flush,
            scale,
            B,
            mixed_qkv.stride(0),
            a.stride(0),
            b.stride(0),
            k_cache.stride(0),
            g_cache.stride(0),
            query_start_loc.stride(0),
            buf_idx_t.stride(0),
            H=H,
            HV=HV,
            BH=BH,
            BHV=BHV,
            K=K,
            BK=BK,
            BS=BS,
            BC=BC,
            MAX_CACHE_LEN=buf,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
            NULL_BLOCK_ID=null_block_id,
            PROCESS_FLUSH=True,
        )

        if use_cube_bmm_flush:
            _gdn_spec_int8_fl_finish_sr_kernel[fl_grid](
                mixed_qkv,
                out,
                state_q,
                state_scale,
                anchor_ref,
                delta_s_buf,
                td_buf,
                d_cache,
                q_norm,
                k_norm,
                alpha_s,
                beta_s,
                spec_kq,
                spec_kk,
                cur_kq,
                query_start_loc,
                ssm_state_indices,
                buf_idx_t,
                write_pos,
                cache_base,
                is_flush,
                seed,
                B,
                fl_nvt,
                mixed_qkv.stride(0),
                out.stride(0),
                state_q.stride(0),
                state_scale.stride(0),
                a_slot,
                a_head,
                a_v,
                a_k,
                d_cache.stride(0),
                query_start_loc.stride(0),
                ssm_state_indices.stride(0),
                H=H,
                HV=HV,
                K=K,
                V=V,
                BK=BK,
                BV=BV_fl,
                BS=BS,
                MAX_CACHE_LEN=buf,
                NULL_BLOCK_ID=null_block_id,
                HAS_ANCHOR=has_anchor,
                ANCHOR_FP16_SR=anchor_fp16_sr,
            )
        else:
            _gdn_spec_int8_fl_aiv_kernel[fl_grid](
                mixed_qkv,
                out,
                state_q,
                state_scale,
                anchor_ref,
                d_cache,
                k_cache,
                g_cache,
                q_norm,
                k_norm,
                alpha_s,
                beta_s,
                spec_kq,
                spec_kk,
                cur_kq,
                query_start_loc,
                ssm_state_indices,
                buf_idx_t,
                write_pos,
                cache_base,
                is_flush,
                seed,
                B,
                fl_nvt,
                mixed_qkv.stride(0),
                out.stride(0),
                state_q.stride(0),
                state_scale.stride(0),
                a_slot,
                a_head,
                a_v,
                a_k,
                d_cache.stride(0),
                k_cache.stride(0),
                g_cache.stride(0),
                query_start_loc.stride(0),
                ssm_state_indices.stride(0),
                H=H,
                HV=HV,
                K=K,
                V=V,
                BK=BK,
                BV=BV_fl,
                BS=BS,
                MAX_CACHE_LEN=buf,
                NULL_BLOCK_ID=null_block_id,
                HAS_ANCHOR=has_anchor,
                ANCHOR_FP16_SR=anchor_fp16_sr,
            )
    return out


__all__ = [
    "quantize_gdn_state_int8",
    "dequantize_gdn_state_int8",
    "stochastic_round_fp16_ascend",
    "gdn_replayssm_int8_decode",
    "gdn_replayssm_spec_int8_decode",
    "commit_gdn_replayssm_spec",
]
