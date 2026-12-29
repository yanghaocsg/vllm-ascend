/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_FAST_RING_TILING_H
#define RECURRENT_GATED_DELTA_RULE_FAST_RING_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {

struct RecurrentGatedDeltaRuleFastRingCompileInfo {
    uint64_t ubSize = 196608;
    uint32_t aivNum = 48;
};

} // namespace optiling

#endif // RECURRENT_GATED_DELTA_RULE_FAST_RING_TILING_H
