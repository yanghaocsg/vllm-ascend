# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Circular-ring periodic-checkpoint ReplaySSM GDN speculative verify & O(1) rollback on Ascend.

Decouples speculative draft verification from checkpoint mutation across a
power-of-two circular ring buffer of length ``L`` (default ``L=16``):
  1. Hoisted row-vectorized precompute computes Q/K L2-norm, gating, circular
     history replay decay, ``hist_kq``/``hist_kk``, and strictly causal
     ``spec_kq``/``spec_kk`` once per ``(batch, HK)``.
  2. Persistent Pure-AIV ``BV=128`` non-flush verify streams checkpoint ``S_0``
     ONCE at peak Atlas A3 HBM bandwidth and verifies all ``spec_len`` tokens
     without modifying ``S_0``.
  3. Rejection rollback is an O(1) device-only circular cursor advance
     (``commit_gdn_replayssm_spec``), avoiding per-step checkpoint rewrites.
  4. Checkpoint materialization flushes only when ``write_pos + 2*max_spec_len > L``
     via Ascend Cube ``torch.bmm`` (or fixed-launch Pure-AIV fallback inside
     ACLGraph capture).
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

try:
    from .gdn_replayssm_decode import _get_num_vectorcores, _is_npu_capturing
except ImportError:
    from triton_ops.gdn_replayssm_decode import _get_num_vectorcores, _is_npu_capturing

_GDN_SPEC_PRE_SCRATCH: dict[tuple, tuple[torch.Tensor, ...]] = {}
_GDN_SPEC_FL_SCRATCH: dict[tuple, tuple[torch.Tensor, ...]] = {}


def _get_spec_pre_scratch(
    device: torch.device, batch: int, BS: int, H: int, HV: int, K: int, BC: int
) -> tuple[torch.Tensor, ...]:
    key = (device, batch, BS, H, HV, K, BC)
    bufs = _GDN_SPEC_PRE_SCRATCH.get(key)
    if bufs is None:
        bufs = (
            torch.empty((batch, BS, H, K), device=device, dtype=torch.float32),  # q_norm
            torch.empty((batch, BS, H, K), device=device, dtype=torch.float32),  # k_norm
            torch.empty((batch, BS, HV), device=device, dtype=torch.float32),  # alpha_s
            torch.empty((batch, BS, HV), device=device, dtype=torch.float32),  # beta_s
            torch.empty((batch, HV), device=device, dtype=torch.float32),  # total_decay
            torch.empty((batch, HV, BC), device=device, dtype=torch.float32),  # rep_decay
            torch.empty((batch, BS, H, BC), device=device, dtype=torch.float32),  # hist_kq
            torch.empty((batch, BS, H, BC), device=device, dtype=torch.float32),  # hist_kk
            torch.empty((batch, BS, H, BS), device=device, dtype=torch.float32),  # spec_kq
            torch.empty((batch, BS, H, BS), device=device, dtype=torch.float32),  # spec_kk
            torch.empty((batch, BS, H), device=device, dtype=torch.float32),  # cur_kq
        )
        _GDN_SPEC_PRE_SCRATCH[key] = bufs
    return bufs


def _get_spec_fl_scratch(
    device: torch.device,
    batch: int,
    HV: int,
    V: int,
    K: int,
    BC: int,
    bmm_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, batch, HV, V, K, BC, bmm_dtype)
    bufs = _GDN_SPEC_FL_SCRATCH.get(key)
    if bufs is None:
        bufs = (
            torch.empty((batch * HV, V, BC), device=device, dtype=bmm_dtype),  # d_scaled
            torch.empty((batch * HV, BC, K), device=device, dtype=bmm_dtype),  # k_hist
            torch.empty((batch * HV, V, K), device=device, dtype=bmm_dtype),  # delta_s
            torch.empty((batch, HV), device=device, dtype=torch.float32),  # total_decay
        )
        _GDN_SPEC_FL_SCRATCH[key] = bufs
    return bufs


@triton.jit
def _gdn_spec_precompute_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    k_cache,
    g_cache,
    q_norm_out,
    k_norm_out,
    alpha_out,
    beta_out,
    td_out,
    rep_dec_out,
    hist_kq_out,
    hist_kk_out,
    spec_kq_out,
    spec_kk_out,
    cur_kq_out,
    query_start_loc,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    scale,
    B_batch,
    stride_mqkv_t: tl.constexpr,
    stride_a_t: tl.constexpr,
    stride_b_t: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    stride_qsl: tl.constexpr,
    stride_indices: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BH: tl.constexpr,
    BHV: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BS: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    PROCESS_FLUSH: tl.constexpr,
):
    """Row-vectorized precompute for circular-ring GDN speculative verify (NF or FL)."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    o_hv = tl.arange(0, BHV)
    mask_hv = o_hv < HV
    o_h = tl.arange(0, BH)
    mask_h = o_h < H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_c = tl.arange(0, BC)
    o_s = tl.arange(0, BS)

    A_log_v = tl.load(A_log + o_hv, mask=mask_hv, other=0.0).to(tl.float32)
    neg_exp_A = -tl.exp(A_log_v)
    dt_bias_v = tl.load(dt_bias + o_hv, mask=mask_hv, other=0.0).to(tl.float32)

    for i_n in range(pid, B_batch, num_progs):
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)
        if buf_idx > NULL_BLOCK_ID:
            fl_flag = tl.load(is_flush_flags + buf_idx) != 0
            do_row = fl_flag if PROCESS_FLUSH else (not fl_flag)
            if do_row:
                bos = tl.load(query_start_loc + i_n * stride_qsl).to(tl.int64)
                eos = tl.load(query_start_loc + (i_n + 1) * stride_qsl).to(tl.int64)
                spec_len = eos - bos
                b_wp = tl.load(write_pos + buf_idx).to(tl.int64)
                b_wp_i = b_wp.to(tl.int32)
                b_base = tl.load(cache_base + buf_idx).to(tl.int32)
                cache_valid = o_c < b_wp
                phys_c = (b_base + o_c) & (MAX_CACHE_LEN - 1)

                if not PROCESS_FLUSH:
                    p_g = g_cache + buf_idx * stride_g_slot + o_hv[:, None] * MAX_CACHE_LEN + phys_c[None, :]
                    b_g_all = tl.load(p_g, mask=mask_hv[:, None] & cache_valid[None, :], other=0.0).to(tl.float32)
                    b_g_pref = tl.cumsum(b_g_all, axis=1)
                    b_g_tot = tl.sum(b_g_all, axis=1)
                    b_rep_dec = tl.where(
                        mask_hv[:, None] & cache_valid[None, :],
                        tl.exp(b_g_tot[:, None] - b_g_pref),
                        0.0,
                    )
                    tl.store(td_out + i_n * HV + o_hv, tl.exp(b_g_tot), mask=mask_hv)
                    tl.store(
                        rep_dec_out + (i_n * HV + o_hv[:, None]) * BC + o_c[None, :],
                        b_rep_dec,
                        mask=mask_hv[:, None],
                    )

                for s in range(BS):
                    if s < spec_len:
                        tok = bos + s
                        a_v = tl.load(a + tok * stride_a_t + o_hv, mask=mask_hv, other=0.0).to(tl.float32)
                        b_v = tl.load(b + tok * stride_b_t + o_hv, mask=mask_hv, other=0.0).to(tl.float32)
                        x = a_v + dt_bias_v
                        sp = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
                        g_s = neg_exp_A * sp
                        alpha_s = tl.exp(g_s)
                        beta_s = tl.sigmoid(b_v)
                        tl.store(alpha_out + (i_n * BS + s) * HV + o_hv, alpha_s, mask=mask_hv)
                        tl.store(beta_out + (i_n * BS + s) * HV + o_hv, beta_s, mask=mask_hv)

                        phys_s = (b_base + b_wp_i + s) & (MAX_CACHE_LEN - 1)
                        can_store = (b_wp + s) < MAX_CACHE_LEN
                        tl.store(
                            g_cache + buf_idx * stride_g_slot + o_hv * MAX_CACHE_LEN + phys_s,
                            g_s,
                            mask=mask_hv & can_store,
                        )

                        p_mix = mixed_qkv + tok * stride_mqkv_t
                        q_all = tl.load(
                            p_mix + o_h[:, None] * K + o_k[None, :],
                            mask=mask_h[:, None] & mask_k[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        k_all = tl.load(
                            p_mix + H * K + o_h[:, None] * K + o_k[None, :],
                            mask=mask_h[:, None] & mask_k[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        if USE_QK_L2NORM_IN_KERNEL:
                            q_all = q_all * tl.rsqrt(tl.sum(q_all * q_all, axis=1, keep_dims=True) + 1e-6)
                            k_all = k_all * tl.rsqrt(tl.sum(k_all * k_all, axis=1, keep_dims=True) + 1e-6)
                        q_all = q_all * scale

                        q_off = ((i_n * BS + s) * H + o_h[:, None]) * K + o_k[None, :]
                        tl.store(q_norm_out + q_off, q_all, mask=mask_h[:, None] & mask_k[None, :])
                        tl.store(k_norm_out + q_off, k_all, mask=mask_h[:, None] & mask_k[None, :])
                        tl.store(
                            cur_kq_out + (i_n * BS + s) * H + o_h,
                            tl.sum(k_all * q_all, axis=1),
                            mask=mask_h,
                        )
                        p_cur_k = (
                            k_cache
                            + buf_idx * stride_k_slot
                            + (o_h[:, None] * MAX_CACHE_LEN + phys_s) * K
                            + o_k[None, :]
                        )
                        tl.store(
                            p_cur_k,
                            k_all.to(p_cur_k.dtype.element_ty),
                            mask=mask_h[:, None] & mask_k[None, :] & can_store,
                        )

                k_slot_base = k_cache + buf_idx * stride_k_slot
                for i_h in range(H):
                    mask_s = o_s < spec_len
                    ks_h = tl.load(
                        k_norm_out + ((i_n * BS + o_s[:, None]) * H + i_h) * K + o_k[None, :],
                        mask=mask_s[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                    if not PROCESS_FLUSH:
                        k_hist_h = tl.load(
                            k_slot_base + (i_h * MAX_CACHE_LEN + phys_c[:, None]) * K + o_k[None, :],
                            mask=cache_valid[:, None] & mask_k[None, :],
                            other=0.0,
                        ).to(tl.float32)

                    for s in range(BS):
                        if s < spec_len:
                            q_s = tl.load(
                                q_norm_out + ((i_n * BS + s) * H + i_h) * K + o_k,
                                mask=mask_k,
                                other=0.0,
                            )
                            k_s = tl.load(
                                k_norm_out + ((i_n * BS + s) * H + i_h) * K + o_k,
                                mask=mask_k,
                                other=0.0,
                            )
                            if not PROCESS_FLUSH:
                                hkq = tl.sum(k_hist_h * q_s[None, :], axis=1)
                                hkk = tl.sum(k_hist_h * k_s[None, :], axis=1)
                                h_off = ((i_n * BS + s) * H + i_h) * BC + o_c
                                tl.store(hist_kq_out + h_off, hkq)
                                tl.store(hist_kk_out + h_off, hkk)
                            skq = tl.where(o_s < s, tl.sum(ks_h * q_s[None, :], axis=1), 0.0)
                            skk = tl.where(o_s < s, tl.sum(ks_h * k_s[None, :], axis=1), 0.0)
                            s_off = ((i_n * BS + s) * H + i_h) * BS + o_s
                            tl.store(spec_kq_out + s_off, skq)
                            tl.store(spec_kk_out + s_off, skk)


@triton.jit
def _gdn_spec_nf_aiv_kernel(
    mixed_qkv,
    o,
    h0,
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
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    B_batch,
    num_v_tiles,
    stride_mqkv_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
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
    """Persistent Pure-AIV BV=128 non-flush speculative verify (read-only S_0)."""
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
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)

        if state_idx <= NULL_BLOCK_ID:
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

            p_h0 = (
                h0
                + state_idx * stride_state_slot
                + i_hv * stride_state_head
                + o_v[:, None] * stride_state_v
                + o_k[None, :] * stride_state_k
            )
            b_h0 = tl.load(p_h0, mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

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

                    c_q = tl.sum(b_h0 * q_s[None, :], axis=1)
                    c_k = tl.sum(b_h0 * k_s[None, :], axis=1)
                    h_off = ((i_n * BS + s) * H + i_h) * BC + o_c
                    wq_hist = tl.load(hist_kq_in + h_off)
                    wk_hist = tl.load(hist_kk_in + h_off)
                    s_off = ((i_n * BS + s) * H + i_h) * BS + o_s
                    wq_spec = tl.load(spec_kq_in + s_off)
                    wk_spec = tl.load(spec_kk_in + s_off)
                    cur_kq = tl.load(cur_kq_in + (i_n * BS + s) * H + i_h)

                    s_prev_q = (
                        cur_td * c_q
                        + tl.sum(cur_d * wq_hist[:, None], axis=0)
                        + tl.sum(spec_d * wq_spec[:, None], axis=0)
                    )
                    s_prev_k = (
                        cur_td * c_k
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
def _gdn_spec_fl_prep_kernel(
    d_cache,
    k_cache,
    g_cache,
    d_scaled_out,
    k_hist_out,
    td_out,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    B_batch,
    stride_indices: tl.constexpr,
    stride_d_slot: tl.constexpr,
    stride_k_slot: tl.constexpr,
    stride_g_slot: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Gather circular history slabs for Ascend Cube BMM flush."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV
    ratio = HV // H
    o_c = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_v = tl.arange(0, BV)
    mask_v = o_v < V

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // HV
        i_hv = task_id % HV
        i_h = i_hv // ratio
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)
        if buf_idx > NULL_BLOCK_ID:
            if tl.load(is_flush_flags + buf_idx) != 0:
                b_wp = tl.load(write_pos + buf_idx).to(tl.int64)
                b_base = tl.load(cache_base + buf_idx).to(tl.int32)
                cache_valid = o_c < b_wp
                phys_c = (b_base + o_c) & (MAX_CACHE_LEN - 1)

                p_g = g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_c
                b_g_all = tl.load(p_g, mask=cache_valid, other=0.0).to(tl.float32)
                b_g_pref = tl.cumsum(b_g_all, axis=0)
                b_g_tot = tl.sum(b_g_all, axis=0)
                b_rep_dec = tl.where(cache_valid, tl.exp(b_g_tot - b_g_pref), 0.0)
                tl.store(td_out + i_n * HV + i_hv, tl.exp(b_g_tot))

                p_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_c[:, None]) * V + o_v[None, :]
                b_d = tl.load(p_d, mask=cache_valid[:, None] & mask_v[None, :], other=0.0).to(tl.float32)
                b_ds = b_d * b_rep_dec[:, None]
                p_do = d_scaled_out + ((i_n * HV + i_hv) * V + o_v[:, None]) * BC + o_c[None, :]
                tl.store(p_do, tl.trans(b_ds).to(p_do.dtype.element_ty), mask=mask_v[:, None])

                p_k = k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys_c[:, None]) * K + o_k[None, :]
                b_k = tl.load(p_k, mask=cache_valid[:, None] & mask_k[None, :], other=0.0)
                p_ko = k_hist_out + ((i_n * HV + i_hv) * BC + o_c[:, None]) * K + o_k[None, :]
                tl.store(p_ko, b_k.to(p_ko.dtype.element_ty), mask=mask_k[None, :])


@triton.jit
def _gdn_spec_fl_finish_aiv_kernel(
    mixed_qkv,
    o,
    h0,
    ht,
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
    B_batch,
    num_v_tiles,
    stride_mqkv_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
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
):
    """Persist Cube-BMM checkpoint and verify incoming speculative tokens in UB."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    ratio = HV // H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_s = tl.arange(0, BS)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)
        if state_idx > NULL_BLOCK_ID:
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
                state_off = (
                    state_idx * stride_state_slot
                    + i_hv * stride_state_head
                    + o_v[:, None] * stride_state_v
                    + o_k[None, :] * stride_state_k
                )
                p_ds = delta_s + (i_n * HV + i_hv) * V * K + o_v[:, None] * K + o_k[None, :]
                b_sw = tl.load(h0 + state_off, mask=mask_vk, other=0.0).to(tl.float32) * td
                b_sw = b_sw + tl.load(p_ds, mask=mask_vk, other=0.0).to(tl.float32)
                tl.store(ht + state_off, b_sw.to(ht.dtype.element_ty), mask=mask_vk)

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
                        can_store = (b_wp + s) < MAX_CACHE_LEN
                        p_cur_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_s) * V + o_v
                        tl.store(p_cur_d, d_s.to(p_cur_d.dtype.element_ty), mask=mask_v & can_store)
                        spec_d = tl.where((o_s == s)[:, None], d_s[None, :], spec_d)


@triton.jit
def _gdn_spec_fl_aiv_fallback_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    d_cache,
    k_cache,
    g_cache,
    query_start_loc,
    ssm_state_indices,
    buf_state_indices,
    write_pos,
    cache_base,
    is_flush_flags,
    scale,
    B_batch,
    num_v_tiles,
    stride_mqkv_t: tl.constexpr,
    stride_a_t: tl.constexpr,
    stride_b_t: tl.constexpr,
    stride_o_t: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_head: tl.constexpr,
    stride_state_v: tl.constexpr,
    stride_state_k: tl.constexpr,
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
    BC: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Fixed-launch Pure-AIV spec flush fallback with vectorized fast-skip (ACLGraph-safe)."""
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
    total_tasks = B_batch * HV * num_v_tiles
    hv_stride = HV * num_v_tiles
    ratio = HV // H
    o_k = tl.arange(0, BK)
    mask_k = o_k < K
    o_c = tl.arange(0, BC)
    o_s = tl.arange(0, BS)

    for task_id in range(pid, total_tasks, num_progs):
        i_n = task_id // hv_stride
        state_idx = tl.load(ssm_state_indices + i_n * stride_indices).to(tl.int64)
        buf_idx = tl.load(buf_state_indices + i_n * stride_indices).to(tl.int64)
        if state_idx > NULL_BLOCK_ID:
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
                cache_valid = o_c < b_wp
                phys_c = (b_base + o_c) & (MAX_CACHE_LEN - 1)

                p_g = g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_c
                b_g_all = tl.load(p_g, mask=cache_valid, other=0.0).to(tl.float32)
                b_g_pref = tl.cumsum(b_g_all, axis=0)
                b_g_tot = tl.sum(b_g_all, axis=0)
                b_rep_dec = tl.where(cache_valid, tl.exp(b_g_tot - b_g_pref), 0.0)
                b_td = tl.exp(b_g_tot)

                state_off = (
                    state_idx * stride_state_slot
                    + i_hv * stride_state_head
                    + o_v[:, None] * stride_state_v
                    + o_k[None, :] * stride_state_k
                )
                b_sw = tl.load(h0 + state_off, mask=mask_vk, other=0.0).to(tl.float32) * b_td
                for j in range(BC):
                    if j < b_wp:
                        phys_j = (b_base + j) & (MAX_CACHE_LEN - 1)
                        dec_j = tl.sum(tl.where(o_c == j, b_rep_dec, 0.0), axis=0)
                        d_j = (
                            tl.load(
                                d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_j) * V + o_v,
                                mask=mask_v,
                                other=0.0,
                            ).to(tl.float32)
                            * dec_j
                        )
                        k_j = tl.load(
                            k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys_j) * K + o_k,
                            mask=mask_k,
                            other=0.0,
                        ).to(tl.float32)
                        b_sw += d_j[:, None] * k_j[None, :]

                tl.store(ht + state_off, b_sw.to(ht.dtype.element_ty), mask=mask_vk)

                A_log_val = tl.load(A_log + i_hv).to(tl.float32)
                neg_exp_A = -tl.exp(A_log_val)
                dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)

                cur_td = 1.0
                spec_d = tl.zeros([BS, BV], dtype=tl.float32)
                spec_k = tl.zeros([BS, BK], dtype=tl.float32)
                write_k = (i_v == 0) and (i_hv == i_h * ratio)

                for s in range(BS):
                    if s < spec_len:
                        tok = bos + s
                        a_s = tl.load(a + tok * stride_a_t + i_hv).to(tl.float32)
                        b_s = tl.load(b + tok * stride_b_t + i_hv).to(tl.float32)
                        x = a_s + dt_bias_val
                        sp = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
                        g_s = neg_exp_A * sp
                        alpha_s = tl.exp(g_s)
                        beta_s = tl.sigmoid(b_s)

                        p_mix = mixed_qkv + tok * stride_mqkv_t
                        q_s = tl.load(p_mix + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
                        k_s = tl.load(p_mix + H * K + i_h * K + o_k, mask=mask_k, other=0.0).to(tl.float32)
                        v_s = tl.load(p_mix + 2 * H * K + i_hv * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
                        if USE_QK_L2NORM_IN_KERNEL:
                            q_s = q_s * tl.rsqrt(tl.sum(q_s * q_s) + 1e-6)
                            k_s = k_s * tl.rsqrt(tl.sum(k_s * k_s) + 1e-6)
                        q_s = q_s * scale

                        cur_td = cur_td * alpha_s
                        spec_d = spec_d * alpha_s

                        c_q = tl.sum(b_sw * q_s[None, :], axis=1)
                        c_k = tl.sum(b_sw * k_s[None, :], axis=1)
                        wq_spec = tl.sum(spec_k * q_s[None, :], axis=1)
                        wk_spec = tl.sum(spec_k * k_s[None, :], axis=1)

                        s_prev_q = cur_td * c_q + tl.sum(spec_d * wq_spec[:, None], axis=0)
                        s_prev_k = cur_td * c_k + tl.sum(spec_d * wk_spec[:, None], axis=0)
                        d_s = beta_s * (v_s - s_prev_k)
                        o_s_val = s_prev_q + d_s * tl.sum(k_s * q_s, axis=0)

                        p_os = o + tok * stride_o_t + i_hv * V + o_v
                        tl.store(p_os, o_s_val.to(p_os.dtype.element_ty), mask=mask_v)

                        phys_s = (b_base + b_wp_i + s) & (MAX_CACHE_LEN - 1)
                        can_store = (b_wp + s) < MAX_CACHE_LEN
                        p_cur_d = d_cache + buf_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys_s) * V + o_v
                        tl.store(p_cur_d, d_s.to(p_cur_d.dtype.element_ty), mask=mask_v & can_store)
                        if i_v == 0:
                            tl.store(
                                g_cache + buf_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys_s,
                                g_s,
                                mask=can_store,
                            )
                        if write_k:
                            p_cur_k = k_cache + buf_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys_s) * K + o_k
                            tl.store(p_cur_k, k_s.to(p_cur_k.dtype.element_ty), mask=mask_k & can_store)

                        spec_d = tl.where((o_s == s)[:, None], d_s[None, :], spec_d)
                        spec_k = tl.where((o_s == s)[:, None], k_s[None, :], spec_k)


@triton.jit
def _advance_gdn_spec_cursors_kernel(
    write_pos_ptr,
    cache_base_ptr,
    is_flush_ptr,
    num_accepted_ptr,
    buf_state_indices_ptr,
    n_rows,
    stride_sbi: tl.constexpr,
    stride_na: tl.constexpr,
    MAX_CACHE_LEN: tl.constexpr,
    MAX_SPEC_LEN: tl.constexpr,
    CACHE_BUF_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    """Device-only O(1) cursor advance / rejection rollback (ACLGraph-safe)."""
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    blk = tl.load(buf_state_indices_ptr + offs * stride_sbi, mask=row_mask, other=NULL_BLOCK_ID).to(tl.int64)
    valid = row_mask & (blk > NULL_BLOCK_ID)

    write_pos = tl.load(write_pos_ptr + blk, mask=valid, other=0).to(tl.int32)
    cache_base = tl.load(cache_base_ptr + blk, mask=valid, other=0).to(tl.int32)
    is_flush_cur = tl.load(is_flush_ptr + blk, mask=valid, other=0).to(tl.int32)
    num_acc = tl.load(num_accepted_ptr + offs * stride_na, mask=valid, other=0).to(tl.int32)

    flush_now = (num_acc > 0) & (is_flush_cur != 0)
    new_base = tl.where(flush_now, (cache_base + write_pos) & (CACHE_BUF_LEN - 1), cache_base)
    new_wp = tl.where(is_flush_cur != 0, num_acc, write_pos + num_acc).to(tl.int32)
    next_is_flush = ((new_wp + 2 * MAX_SPEC_LEN) > MAX_CACHE_LEN).to(tl.int8)

    tl.store(write_pos_ptr + blk, new_wp, mask=valid)
    tl.store(cache_base_ptr + blk, new_base, mask=valid)
    tl.store(is_flush_ptr + blk, next_is_flush, mask=valid)


@triton.jit
def _reset_gdn_replayssm_spec_cursors_kernel(
    write_pos_ptr,
    cache_base_ptr,
    is_flush_ptr,
    do_reset_ptr,
    buf_state_indices_ptr,
    n_rows,
    stride_sbi: tl.constexpr,
    stride_reset: tl.constexpr,
    INIT_FLUSH: tl.constexpr,
    BLOCK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    row_mask = offs < n_rows
    blk = tl.load(buf_state_indices_ptr + offs * stride_sbi, mask=row_mask, other=NULL_BLOCK_ID).to(tl.int64)
    do_reset = tl.load(do_reset_ptr + offs * stride_reset, mask=row_mask, other=0).to(tl.int32)
    do = row_mask & (blk > NULL_BLOCK_ID) & (do_reset != 0)

    tl.store(write_pos_ptr + blk, tl.zeros_like(blk).to(tl.int32), mask=do)
    tl.store(cache_base_ptr + blk, tl.zeros_like(blk).to(tl.int32), mask=do)
    tl.store(is_flush_ptr + blk, tl.full([BLOCK], INIT_FLUSH, dtype=tl.int8), mask=do)


def gdn_replayssm_spec_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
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
    max_cache_len: int,
    max_spec_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    launch_mode: str = "both",
    use_cube_bmm_flush: bool = True,
    buf_state_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hoisted Pure-AIV BV=128 + Cube-BMM flush circular-ring GDN spec verify."""
    if scale is None:
        scale = checkpoint_state.shape[-1] ** -0.5
    if is_flush.dtype != torch.int8:
        is_flush = is_flush.to(torch.int8)

    _, HV, V, K = checkpoint_state.shape
    qkv_dim = mixed_qkv.shape[1]
    q_dim = (qkv_dim - HV * V) // 2
    H = q_dim // K
    B = query_start_loc.shape[0] - 1
    if B <= 0:
        return out
    buf = d_cache.shape[2]
    if buf & (buf - 1) != 0:
        raise ValueError("GDN ReplaySSM spec circular cache requires a power-of-two buffer length")

    BK = triton.next_power_of_2(K)
    BH = triton.next_power_of_2(H)
    BHV = triton.next_power_of_2(HV)
    BV_nf = min(128 if BK <= 128 else 64, triton.next_power_of_2(V))
    BV_fl = min(64, triton.next_power_of_2(V))
    BS = max(4, triton.next_power_of_2(max_spec_len))
    BC = max(16, triton.next_power_of_2(max(1, max_cache_len - max_spec_len)))

    num_vcores = _get_num_vectorcores()
    pre_grid = (min(num_vcores, B),)
    nf_nvt = triton.cdiv(V, BV_nf)
    fl_nvt = triton.cdiv(V, BV_fl)
    nf_grid = (min(num_vcores, B * HV * nf_nvt),)
    fl_grid = (min(num_vcores, B * HV * fl_nvt),)

    capturing = _is_npu_capturing()
    can_cube_bmm = use_cube_bmm_flush and not capturing and V <= 128 and K <= 128

    buf_idx_t = ssm_state_indices if buf_state_indices is None else buf_state_indices
    run_verify = launch_mode in ("both", "verify", "non_flush")
    run_flush = launch_mode in ("both", "flush")
    if launch_mode == "both" and can_cube_bmm:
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
    s_slot, s_head, s_v, s_k = checkpoint_state.stride()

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
        _gdn_spec_nf_aiv_kernel[nf_grid](
            mixed_qkv,
            out,
            checkpoint_state,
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
            ssm_state_indices,
            buf_idx_t,
            write_pos,
            cache_base,
            is_flush,
            B,
            nf_nvt,
            mixed_qkv.stride(0),
            out.stride(0),
            s_slot,
            s_head,
            s_v,
            s_k,
            d_cache.stride(0),
            query_start_loc.stride(0),
            ssm_state_indices.stride(0),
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
        if can_cube_bmm:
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
            _gdn_spec_fl_finish_aiv_kernel[fl_grid](
                mixed_qkv,
                out,
                checkpoint_state,
                checkpoint_state,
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
                B,
                fl_nvt,
                mixed_qkv.stride(0),
                out.stride(0),
                s_slot,
                s_head,
                s_v,
                s_k,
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
            )
        else:
            _gdn_spec_fl_aiv_fallback_kernel[fl_grid](
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                out,
                checkpoint_state,
                checkpoint_state,
                d_cache,
                k_cache,
                g_cache,
                query_start_loc,
                ssm_state_indices,
                buf_idx_t,
                write_pos,
                cache_base,
                is_flush,
                scale,
                B,
                fl_nvt,
                mixed_qkv.stride(0),
                a.stride(0),
                b.stride(0),
                out.stride(0),
                s_slot,
                s_head,
                s_v,
                s_k,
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
                BC=BC,
                MAX_CACHE_LEN=buf,
                SOFTPLUS_THRESHOLD=20.0,
                USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
                NULL_BLOCK_ID=null_block_id,
            )
    return out


def commit_gdn_replayssm_spec(
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    num_accepted: torch.Tensor,
    buf_state_indices: torch.Tensor,
    *,
    max_cache_len: int,
    max_spec_len: int,
    cache_buf_len: int | None = None,
    null_block_id: int = 0,
) -> None:
    """Advance circular ring cursors in O(1) after rejection sampling (ACLGraph-safe).

    Clamps ``BLOCK >= 16`` to prevent 1-element vector pointer lowering issues
    on Triton-Ascend when ``n_rows == 1`` during ``B=1`` ACLGraph capture.
    """
    if cache_buf_len is None:
        cache_buf_len = triton.next_power_of_2(max_cache_len)
    n_rows = int(buf_state_indices.shape[0])
    if n_rows == 0:
        return
    BLOCK = max(16, triton.next_power_of_2(max(1, n_rows)))
    _advance_gdn_spec_cursors_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        num_accepted,
        buf_state_indices,
        n_rows,
        stride_sbi=buf_state_indices.stride(0),
        stride_na=num_accepted.stride(0),
        MAX_CACHE_LEN=max_cache_len,
        MAX_SPEC_LEN=max_spec_len,
        CACHE_BUF_LEN=cache_buf_len,
        BLOCK=BLOCK,
        NULL_BLOCK_ID=null_block_id,
    )


def reset_gdn_replayssm_spec_cursors(
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    do_reset: torch.Tensor,
    buf_state_indices: torch.Tensor,
    *,
    max_cache_len: int,
    max_spec_len: int,
    null_block_id: int = 0,
) -> None:
    """Reset circular ring cursors on prefill-to-decode handoff (ACLGraph-safe)."""
    n_rows = int(buf_state_indices.shape[0])
    if n_rows == 0:
        return
    BLOCK = max(16, triton.next_power_of_2(max(1, n_rows)))
    init_flush = 1 if 2 * max_spec_len > max_cache_len else 0
    _reset_gdn_replayssm_spec_cursors_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        do_reset,
        buf_state_indices,
        n_rows,
        stride_sbi=buf_state_indices.stride(0),
        stride_reset=do_reset.stride(0),
        INIT_FLUSH=init_flush,
        BLOCK=BLOCK,
        NULL_BLOCK_ID=null_block_id,
    )


__all__ = [
    "gdn_replayssm_spec_decode",
    "commit_gdn_replayssm_spec",
    "reset_gdn_replayssm_spec_cursors",
]
