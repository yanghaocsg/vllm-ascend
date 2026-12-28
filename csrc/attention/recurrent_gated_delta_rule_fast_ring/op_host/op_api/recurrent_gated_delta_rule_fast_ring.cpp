/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "recurrent_gated_delta_rule_fast_ring_l0.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(RecurrentGatedDeltaRuleFastRing);

namespace {
void UseViewShapeForNd(aclTensor *t)
{
    if (t == nullptr) {
        return;
    }
    const auto &vs = t->GetViewShape();
    t->SetStorageShape(vs);
    t->SetOriginalShape(vs);
    t->SetStorageFormat(Format::FORMAT_ND);
    t->SetOriginalFormat(Format::FORMAT_ND);
    t->SetViewFormat(Format::FORMAT_ND);
}
} // namespace

bool RecurrentGatedDeltaRuleFastRing(const aclTensor *query, const aclTensor *key, const aclTensor *value,
                                     const aclTensor *beta, aclTensor *stateRef, aclTensor *dCacheRef,
                                     aclTensor *kCacheRef, aclTensor *gCacheRef, const aclTensor *actualSeqLengths,
                                     const aclTensor *ssmStateIndices, const aclTensor *bufStateIndices,
                                     const aclTensor *writePos, const aclTensor *isFlush, const aclTensor *g,
                                     const aclTensor *a, const aclTensor *aLog, const aclTensor *dtBias,
                                     float scaleValue, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel,
                                     int64_t seqLenMode, int64_t nullBlockId, aclTensor *out, aclOpExecutor *executor)
{
    L0_DFX(RecurrentGatedDeltaRuleFastRing, query, key, value, beta, stateRef, dCacheRef, kCacheRef, gCacheRef,
           actualSeqLengths, ssmStateIndices, bufStateIndices, writePos, isFlush, g, a, aLog, dtBias, scaleValue,
           useQkL2NormInKernel, useBetaSigmoidInKernel, seqLenMode, nullBlockId);

    const bool outContig = IsContiguous(out);
    if (outContig) {
        UseViewShapeForNd(out);
    }
    UseViewShapeForNd(dCacheRef);
    UseViewShapeForNd(kCacheRef);
    UseViewShapeForNd(gCacheRef);

    aclTensor *outInfer = executor->AllocTensor(DataType::DT_BF16, Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *stInfer = executor->AllocTensor(stateRef->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *dInfer = executor->AllocTensor(DataType::DT_FLOAT16, Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *kInfer = executor->AllocTensor(DataType::DT_FLOAT16, Format::FORMAT_ND, Format::FORMAT_ND);
    aclTensor *gInfer = executor->AllocTensor(DataType::DT_FLOAT, Format::FORMAT_ND, Format::FORMAT_ND);
    OP_CHECK(outInfer && stInfer && dInfer && kInfer && gInfer, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AllocTensor failed."),
             return false);

    auto ret = INFER_SHAPE(RecurrentGatedDeltaRuleFastRing,
                           OP_INPUT(query, key, value, beta, stateRef, dCacheRef, kCacheRef, gCacheRef,
                                    actualSeqLengths, ssmStateIndices, bufStateIndices, writePos, isFlush, g, a, aLog,
                                    dtBias),
                           OP_OUTPUT(outInfer, stInfer, dInfer, kInfer, gInfer),
                           OP_ATTR(scaleValue, useQkL2NormInKernel, useBetaSigmoidInKernel, seqLenMode, nullBlockId));
    OP_CHECK_INFERSHAPE(ret != ACLNN_SUCCESS, return false, "RecurrentGatedDeltaRuleFastRing InferShape failed.");

    aclTensor *outLaunch = outContig ? out : outInfer;

    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        RecurrentGatedDeltaRuleFastRing,
        OP_INPUT(query, key, value, beta, stateRef, dCacheRef, kCacheRef, gCacheRef, actualSeqLengths, ssmStateIndices,
                 bufStateIndices, writePos, isFlush, g, a, aLog, dtBias),
        OP_OUTPUT(outLaunch, stateRef, dCacheRef, kCacheRef, gCacheRef),
        OP_ATTR(scaleValue, useQkL2NormInKernel, useBetaSigmoidInKernel, seqLenMode, nullBlockId));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return false,
                                         "RecurrentGatedDeltaRuleFastRing ADD_TO_LAUNCHER_LIST_AICORE failed.");

    if (!outContig && l0op::ViewCopy(outLaunch, out, executor) == nullptr) {
        return false;
    }
    return true;
}

} // namespace l0op
