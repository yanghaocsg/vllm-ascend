/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_FAST_RING_TILING_DATA_H
#define RECURRENT_GATED_DELTA_RULE_FAST_RING_TILING_DATA_H

#include <cstdint>

struct RecurrentGatedDeltaRuleFastRingTilingData {
    uint32_t vectorCoreNum;
    uint32_t tmpBufBytes;
    uint32_t t;
    uint32_t nk;
    uint32_t dk;
    uint32_t nv;
    uint32_t dv;
    uint32_t sBlockNum;
    uint32_t bufSlots;
    uint32_t ringLen;
    uint32_t b;
    uint32_t vStep;
    uint32_t inBufNum;
    uint32_t hasG;
    uint32_t useQkL2Norm;
    uint32_t useBetaSigmoid;
    uint32_t hasFusedGating;
    uint32_t dtBiasFp32;
    uint32_t seqLenMode;
    int32_t nullBlockId;
    float scale;
    uint32_t reserved0;
    uint64_t stateStride0;
    uint64_t stateStride1;
    uint64_t qStride0;
    uint64_t kStride0;
    uint64_t vStride0;
    uint64_t betaStride0;
    uint64_t aStride0;
};

#endif // RECURRENT_GATED_DELTA_RULE_FAST_RING_TILING_DATA_H
