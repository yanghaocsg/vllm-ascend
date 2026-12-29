/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef ACLNN_RECURRENT_GATED_DELTA_RULE_FAST_RING_H
#define ACLNN_RECURRENT_GATED_DELTA_RULE_FAST_RING_H

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnRecurrentGatedDeltaRuleFastRingGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *beta, aclTensor *stateRef,
    aclTensor *dCacheRef, aclTensor *kCacheRef, aclTensor *gCacheRef, const aclTensor *actualSeqLengths,
    const aclTensor *ssmStateIndices, const aclTensor *bufStateIndices, const aclTensor *writePos,
    const aclTensor *isFlush, const aclTensor *g, const aclTensor *a, const aclTensor *aLog, const aclTensor *dtBias,
    float scaleValue, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel, int64_t seqLenMode, int64_t nullBlockId,
    aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnRecurrentGatedDeltaRuleFastRing(void *workspace, uint64_t workspaceSize,
                                                           aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_RECURRENT_GATED_DELTA_RULE_FAST_RING_H
