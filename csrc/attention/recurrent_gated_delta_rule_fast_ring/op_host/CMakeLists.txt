# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        recurrent_gated_delta_rule_fast_ring_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME RecurrentGatedDeltaRuleFastRing
    OPTIONS
        --cce-auto-sync=off
        -Wno-deprecated-declarations
        -Werror
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources_with_soc(
        OP_API_INDEPENDENT ON
        OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_api
        OPTYPE recurrent_gated_delta_rule_fast_ring
        ACLNNTYPE aclnn_exclude
    )
endif()
