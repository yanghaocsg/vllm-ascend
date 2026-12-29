/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "aclnn_recurrent_gated_delta_rule_fast_ring.h"
#include "recurrent_gated_delta_rule_fast_ring_l0.h"

#include <cmath>
#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

static const std::initializer_list<DataType> BF16_LIST = {DataType::DT_BF16};
static const std::initializer_list<DataType> FP16_LIST = {DataType::DT_FLOAT16};
static const std::initializer_list<DataType> FP32_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> INT32_LIST = {DataType::DT_INT32};
static const std::initializer_list<DataType> STATE_LIST = {DataType::DT_BF16, DataType::DT_FLOAT};

static const aclTensor *PreserveInner3D(const aclTensor *t, aclOpExecutor *exec)
{
    if (IsContiguous(t)) {
        const auto &stShape = (t->GetViewOffset() == 0) ? t->GetViewShape() : t->GetStorageShape();
        return exec->CreateView(t, t->GetViewShape(), stShape, t->GetViewStrides(), t->GetViewOffset());
    }
    const auto &sh = t->GetViewShape();
    const auto &st = t->GetViewStrides();
    if (sh.GetDimNum() == 3 && st.size() == 3 && st[2] == 1 && st[1] == sh.GetDim(2) &&
        st[0] >= sh.GetDim(1) * sh.GetDim(2)) {
        return exec->CreateView(t, sh, t->GetStorageShape(), st, t->GetViewOffset());
    }
    return l0op::Contiguous(t, exec);
}

static const aclTensor *PreserveInner2D(const aclTensor *t, aclOpExecutor *exec)
{
    if (IsContiguous(t)) {
        const auto &stShape = (t->GetViewOffset() == 0) ? t->GetViewShape() : t->GetStorageShape();
        return exec->CreateView(t, t->GetViewShape(), stShape, t->GetViewStrides(), t->GetViewOffset());
    }
    const auto &sh = t->GetViewShape();
    const auto &st = t->GetViewStrides();
    if (sh.GetDimNum() == 2 && st.size() == 2 && st[1] == 1 && st[0] >= sh.GetDim(1)) {
        return exec->CreateView(t, sh, t->GetStorageShape(), st, t->GetViewOffset());
    }
    return l0op::Contiguous(t, exec);
}

} // namespace

aclnnStatus aclnnRecurrentGatedDeltaRuleFastRingGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *beta, aclTensor *stateRef,
    aclTensor *dCacheRef, aclTensor *kCacheRef, aclTensor *gCacheRef, const aclTensor *actualSeqLengths,
    const aclTensor *ssmStateIndices, const aclTensor *bufStateIndices, const aclTensor *writePos,
    const aclTensor *isFlush, const aclTensor *g, const aclTensor *a, const aclTensor *aLog, const aclTensor *dtBias,
    float scaleValue, bool useQkL2NormInKernel, bool useBetaSigmoidInKernel, int64_t seqLenMode, int64_t nullBlockId,
    aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnRecurrentGatedDeltaRuleFastRing,
                   DFX_IN(query, key, value, beta, stateRef, dCacheRef, kCacheRef, gCacheRef, actualSeqLengths,
                          ssmStateIndices, bufStateIndices, writePos, isFlush, g, a, aLog, dtBias, scaleValue,
                          useQkL2NormInKernel, useBetaSigmoidInKernel, seqLenMode, nullBlockId),
                   DFX_OUT(out, stateRef, dCacheRef, kCacheRef, gCacheRef));
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(query, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(key, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(value, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(beta, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(stateRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dCacheRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(kCacheRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(gCacheRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(actualSeqLengths, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(ssmStateIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(bufStateIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(writePos, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(isFlush, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK_DTYPE_NOT_SUPPORT(query, BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(key, BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(value, BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(beta, BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(stateRef, STATE_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(dCacheRef, FP16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(kCacheRef, FP16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(gCacheRef, FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(actualSeqLengths, INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(ssmStateIndices, INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(bufStateIndices, INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(writePos, INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(isFlush, INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    if (g != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(g, FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (a != nullptr || aLog != nullptr || dtBias != nullptr) {
        OP_CHECK(a != nullptr && aLog != nullptr && dtBias != nullptr,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "a, A_log, dt_bias must all be provided together."),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_SUPPORT(a, BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_SUPPORT(aLog, FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_SUPPORT(dtBias, STATE_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    OP_CHECK(std::isfinite(scaleValue), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleValue must be finite."),
             return ACLNN_ERR_PARAM_INVALID);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto exec = uniqueExecutor.get();

    const aclTensor *qV = PreserveInner3D(query, exec);
    const aclTensor *kV = PreserveInner3D(key, exec);
    const aclTensor *vV = PreserveInner3D(value, exec);
    const aclTensor *betaV = PreserveInner2D(beta, exec);
    const aclTensor *seqC = l0op::Contiguous(actualSeqLengths, exec);
    const aclTensor *sIdxC = l0op::Contiguous(ssmStateIndices, exec);
    const aclTensor *bIdxC = l0op::Contiguous(bufStateIndices, exec);
    const aclTensor *wpC = l0op::Contiguous(writePos, exec);
    const aclTensor *flC = l0op::Contiguous(isFlush, exec);
    const aclTensor *gC = (g != nullptr) ? l0op::Contiguous(g, exec) : nullptr;
    const aclTensor *aV = (a != nullptr) ? PreserveInner2D(a, exec) : nullptr;
    const aclTensor *aLogC = (aLog != nullptr) ? l0op::Contiguous(aLog, exec) : nullptr;
    const aclTensor *dtBiasC = (dtBias != nullptr) ? l0op::Contiguous(dtBias, exec) : nullptr;
    CHECK_RET(qV && kV && vV && betaV && seqC && sIdxC && bIdxC && wpC && flC && (g == nullptr || gC) &&
                  (a == nullptr || aV) && (aLog == nullptr || aLogC) && (dtBias == nullptr || dtBiasC),
              ACLNN_ERR_INNER_NULLPTR);

    op::Shape stStorage;
    op::Strides stStrides;
    bool stNonContig = false;
    stateRef->SetOriginalShape(stateRef->GetViewShape());
    if (!IsContiguous(stateRef)) {
        stStorage = stateRef->GetStorageShape();
        stStrides = stateRef->GetViewStrides();
        stNonContig = true;
        stateRef = exec->CreateView(stateRef, stateRef->GetViewShape(), stateRef->GetStorageShape(),
                                    stateRef->GetViewStrides(), stateRef->GetViewOffset());
        CHECK_RET(stateRef != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        stateRef->SetStorageShape(stateRef->GetViewShape());
        stateRef->SetStorageFormat(Format::FORMAT_ND);
        stateRef->SetOriginalFormat(Format::FORMAT_ND);
        stateRef->SetViewFormat(Format::FORMAT_ND);
    }

    const bool ok = l0op::RecurrentGatedDeltaRuleFastRing(
        qV, kV, vV, betaV, stateRef, dCacheRef, kCacheRef, gCacheRef, seqC, sIdxC, bIdxC, wpC, flC, gC, aV, aLogC,
        dtBiasC, scaleValue, useQkL2NormInKernel, useBetaSigmoidInKernel, seqLenMode, nullBlockId, out, exec);
    CHECK_RET(ok, ACLNN_ERR_INNER_NULLPTR);

    if (stNonContig) {
        if (stateRef->GetViewStrides() != stStrides) {
            stateRef->SetViewStrides(stStrides);
        }
        if (stateRef->GetStorageShape() != stStorage) {
            stateRef->SetStorageShape(stStorage);
        }
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRecurrentGatedDeltaRuleFastRing(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                                 aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRecurrentGatedDeltaRuleFastRing);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
