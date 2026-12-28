/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "arch22/recurrent_gated_delta_rule_fast_ring_arch22.h"
#include "arch22/recurrent_gated_delta_rule_fast_ring_q1_arch22.h"
#include "recurrent_gated_delta_rule_fast_ring_tiling_data.h"

using namespace AscendC;
using namespace RecurrentGatedDeltaRuleFastRingNs;

extern "C" __global__ __aicore__ void recurrent_gated_delta_rule_fast_ring(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR state, GM_ADDR d_cache, GM_ADDR k_cache,
    GM_ADDR g_cache, GM_ADDR actual_seq_lengths, GM_ADDR ssm_state_indices, GM_ADDR buf_state_indices,
    GM_ADDR write_pos, GM_ADDR is_flush, GM_ADDR g, GM_ADDR a, GM_ADDR A_log, GM_ADDR dt_bias, GM_ADDR out,
    GM_ADDR state_out, GM_ADDR d_cache_out, GM_ADDR k_cache_out, GM_ADDR g_cache_out, GM_ADDR workspace,
    GM_ADDR tiling_gm)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(RecurrentGatedDeltaRuleFastRingTilingData);
    GET_TILING_DATA(tilingData, tiling_gm);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    TPipe pipe;
    RGDRFastRingInitParams params{query,
                                  key,
                                  value,
                                  beta,
                                  state,
                                  d_cache,
                                  k_cache,
                                  g_cache,
                                  actual_seq_lengths,
                                  ssm_state_indices,
                                  buf_state_indices,
                                  write_pos,
                                  is_flush,
                                  g,
                                  a,
                                  A_log,
                                  dt_bias,
                                  out,
                                  state_out,
                                  d_cache_out,
                                  k_cache_out,
                                  g_cache_out};

    if (TILING_KEY_IS(1)) {
        RGDRFastRingArch22<float> op(&tilingData);
        op.Init(params, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(0)) {
        RGDRFastRingArch22<bfloat16_t> op(&tilingData);
        op.Init(params, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        RGDRFastRingQ1Arch22<float> op(&tilingData);
        op.Init(params, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        RGDRFastRingQ1Arch22<bfloat16_t> op(&tilingData);
        op.Init(params, &pipe);
        op.Process();
    }
}
