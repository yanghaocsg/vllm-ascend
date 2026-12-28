/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "register/op_def_registry.h"
#include "log/log.h"

namespace ops {

static ge::graphStatus InferShapeForRecurrentGatedDeltaRuleFastRing(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *vShape = context->GetInputShape(2);
    const gert::Shape *stShape = context->GetInputShape(4);
    const gert::Shape *dShape = context->GetInputShape(5);
    const gert::Shape *kShape = context->GetInputShape(6);
    const gert::Shape *gShape = context->GetInputShape(7);
    if (!vShape || !stShape || !dShape || !kShape || !gShape) {
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = *vShape;
    *context->GetOutputShape(1) = *stShape;
    *context->GetOutputShape(2) = *dShape;
    *context->GetOutputShape(3) = *kShape;
    *context->GetOutputShape(4) = *gShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForRecurrentGatedDeltaRuleFastRing(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(2));
    context->SetOutputDataType(1, context->GetInputDataType(4));
    context->SetOutputDataType(2, context->GetInputDataType(5));
    context->SetOutputDataType(3, context->GetInputDataType(6));
    context->SetOutputDataType(4, context->GetInputDataType(7));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RecurrentGatedDeltaRuleFastRing)
    .InferShape(InferShapeForRecurrentGatedDeltaRuleFastRing)
    .InferDataType(InferDataTypeForRecurrentGatedDeltaRuleFastRing);

} // namespace ops
