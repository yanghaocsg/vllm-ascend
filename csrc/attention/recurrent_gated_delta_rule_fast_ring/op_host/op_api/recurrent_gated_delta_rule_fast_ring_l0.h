/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_FAST_RING_L0_H
#define RECURRENT_GATED_DELTA_RULE_FAST_RING_L0_H

#include "opdev/op_executor.h"

namespace l0op {

bool RecurrentGatedDeltaRuleFastRing(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                                     const aclTensor *beta, aclTensor *stateRef, aclTensor *dCacheRef,
                                     aclTensor *kCacheRef, aclTensor *gCacheRef, const aclTensor *actualSeqLengths,
                                     const aclTensor *ssmStateIndices, const aclTensor *bufStateIndices,
                                     const aclTensor *writePos, const aclTensor *isFlush, const aclTensor *g,
                                     const aclTensor *a, const aclTensor *aLog, const aclTensor *dtBias,
                                     float scaleValue, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel,
                                     int64_t seqLenMode, int64_t nullBlockId, aclTensor *out, aclOpExecutor *executor);

} // namespace l0op

#endif // RECURRENT_GATED_DELTA_RULE_FAST_RING_L0_H
