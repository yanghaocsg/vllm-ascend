// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor npu_recurrent_gated_delta_rule_fast_ring_out(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_cache_ref,
    at::Tensor& k_cache_ref,
    at::Tensor& g_cache_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& write_pos,
    const at::Tensor& is_flush,
    at::Tensor& out,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel,
    int64_t seq_len_mode,
    int64_t null_block_id)
{
    TORCH_CHECK(
        out.sizes() == value.sizes() && out.scalar_type() == value.scalar_type(),
        "npu_recurrent_gated_delta_rule_fast_ring_out expects out to match value shape and dtype");
    c10_npu::NPUGuard guard(query.device());
    const float scale_f = static_cast<float>(scale_value);
    EXEC_NPU_CMD(
        aclnnRecurrentGatedDeltaRuleFastRing,
        query,
        key,
        value,
        beta,
        state_ref,
        d_cache_ref,
        k_cache_ref,
        g_cache_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        write_pos,
        is_flush,
        g,
        a,
        A_log,
        dt_bias,
        scale_f,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        seq_len_mode,
        null_block_id,
        out);
    return out;
}

inline at::Tensor npu_recurrent_gated_delta_rule_fast_ring(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_cache_ref,
    at::Tensor& k_cache_ref,
    at::Tensor& g_cache_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& write_pos,
    const at::Tensor& is_flush,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel,
    int64_t seq_len_mode,
    int64_t null_block_id)
{
    at::Tensor out = at::empty(value.sizes(), value.options());
    return npu_recurrent_gated_delta_rule_fast_ring_out(
        query,
        key,
        value,
        beta,
        state_ref,
        d_cache_ref,
        k_cache_ref,
        g_cache_ref,
        actual_seq_lengths,
        ssm_state_indices,
        buf_state_indices,
        write_pos,
        is_flush,
        out,
        g,
        a,
        A_log,
        dt_bias,
        scale_value,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
        seq_len_mode,
        null_block_id);
}

inline at::Tensor npu_recurrent_gated_delta_rule_fast_ring_meta(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_cache_ref,
    at::Tensor& k_cache_ref,
    at::Tensor& g_cache_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& write_pos,
    const at::Tensor& is_flush,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel,
    int64_t seq_len_mode,
    int64_t null_block_id)
{
    (void)query;
    (void)key;
    (void)beta;
    (void)state_ref;
    (void)d_cache_ref;
    (void)k_cache_ref;
    (void)g_cache_ref;
    (void)actual_seq_lengths;
    (void)ssm_state_indices;
    (void)buf_state_indices;
    (void)write_pos;
    (void)is_flush;
    (void)g;
    (void)a;
    (void)A_log;
    (void)dt_bias;
    (void)scale_value;
    (void)use_qk_l2norm_in_kernel;
    (void)use_beta_sigmoid_in_kernel;
    (void)seq_len_mode;
    (void)null_block_id;
    return at::empty_symint(value.sym_sizes(), value.options());
}

inline at::Tensor npu_recurrent_gated_delta_rule_fast_ring_out_meta(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& beta,
    at::Tensor& state_ref,
    at::Tensor& d_cache_ref,
    at::Tensor& k_cache_ref,
    at::Tensor& g_cache_ref,
    const at::Tensor& actual_seq_lengths,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& buf_state_indices,
    const at::Tensor& write_pos,
    const at::Tensor& is_flush,
    at::Tensor& out,
    const c10::optional<at::Tensor>& g,
    const c10::optional<at::Tensor>& a,
    const c10::optional<at::Tensor>& A_log,
    const c10::optional<at::Tensor>& dt_bias,
    double scale_value,
    bool use_qk_l2norm_in_kernel,
    bool use_beta_sigmoid_in_kernel,
    int64_t seq_len_mode,
    int64_t null_block_id)
{
    (void)query;
    (void)key;
    (void)value;
    (void)beta;
    (void)state_ref;
    (void)d_cache_ref;
    (void)k_cache_ref;
    (void)g_cache_ref;
    (void)actual_seq_lengths;
    (void)ssm_state_indices;
    (void)buf_state_indices;
    (void)write_pos;
    (void)is_flush;
    (void)g;
    (void)a;
    (void)A_log;
    (void)dt_bias;
    (void)scale_value;
    (void)use_qk_l2norm_in_kernel;
    (void)use_beta_sigmoid_in_kernel;
    (void)seq_len_mode;
    (void)null_block_id;
    return out;
}

}  // namespace vllm_ascend
