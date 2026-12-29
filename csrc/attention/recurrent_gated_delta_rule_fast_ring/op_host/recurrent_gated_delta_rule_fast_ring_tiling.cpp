/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#include "recurrent_gated_delta_rule_fast_ring_tiling.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/recurrent_gated_delta_rule_fast_ring_tiling_data.h"

namespace optiling {

namespace {

constexpr size_t QUERY_INDEX = 0;
constexpr size_t KEY_INDEX = 1;
constexpr size_t VALUE_INDEX = 2;
constexpr size_t BETA_INDEX = 3;
constexpr size_t STATE_INDEX = 4;
constexpr size_t DCACHE_INDEX = 5;
constexpr size_t KCACHE_INDEX = 6;
constexpr size_t GCACHE_INDEX = 7;
constexpr size_t ACTUAL_SEQ_LENGTHS_INDEX = 8;
constexpr size_t SSM_STATE_INDICES_INDEX = 9;
constexpr size_t BUF_STATE_INDICES_INDEX = 10;
constexpr size_t WRITE_POS_INDEX = 11;
constexpr size_t IS_FLUSH_INDEX = 12;
constexpr size_t G_INDEX = 13;
constexpr size_t A_INDEX = 14;
constexpr size_t ALOG_INDEX = 15;
constexpr size_t DTBIAS_INDEX = 16;

constexpr uint32_t MAX_DRAFT = 8;
constexpr uint32_t Q1_MAX_DRAFT = 1;
constexpr uint32_t Q1_DOT_ROW_CHUNK = 32;
constexpr uint32_t MAX_BANK_LEN = 24;
constexpr uint32_t GRAM_STRIDE = 24;
constexpr uint32_t META_CHUNK = 64;
constexpr uint32_t BF16_PER_BLOCK = 16;
constexpr uint32_t FP32_PER_BLOCK = 8;
constexpr uint32_t INT32_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LEN = 64;
constexpr uint32_t DOT_ROW_CHUNK = 64;
constexpr uint64_t UB_ALIGN_BYTES = 256;
constexpr uint64_t BLOCK_ALIGN_BYTES = 32;
constexpr uint64_t PIPE_RESERVE_BYTES = 2048;
constexpr int64_t SYS_WORKSPACE_BYTES = 16 * 1024 * 1024;

uint32_t CeilDivU32(uint32_t x, uint32_t y)
{
    return x / y + static_cast<uint32_t>(x % y != 0U);
}

uint32_t AlignU32(uint32_t x, uint32_t y)
{
    return CeilDivU32(x, y) * y;
}

uint64_t AlignU64(uint64_t x, uint64_t y)
{
    return (x / y + static_cast<uint64_t>(x % y != 0U)) * y;
}

uint64_t AlignBankU64(uint64_t x, uint64_t wantMod512)
{
    const uint64_t a = AlignU64(x, UB_ALIGN_BYTES);
    return ((a & 511ULL) == wantMod512) ? a : (a + UB_ALIGN_BYTES);
}

uint32_t ComputeWorkMatElems(uint32_t dk, uint32_t vStep, uint32_t lBank)
{
    const uint32_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint32_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint32_t compactK = std::min(alignK, REPEAT_LEN);
    const uint32_t dotElems = std::min(alignVStep, DOT_ROW_CHUNK) * compactK;
    const uint32_t brcbElems = alignVStep * FP32_PER_BLOCK;
    const uint32_t histReduceElems = (lBank + MAX_DRAFT) * std::min(alignVStep, REPEAT_LEN);
    return std::max({dotElems, brcbElems, histReduceElems});
}

uint64_t ComputeRingSlotInBytes(uint32_t dk, uint32_t vStep, uint32_t lBank, bool hasG, bool hasFusedGating)
{
    const uint64_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint64_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint64_t alignL = AlignU32(lBank, FP32_PER_BLOCK);
    uint64_t sz = 0;
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(lBank) * alignK * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(lBank) * alignVStep * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + alignL * sizeof(float);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignK * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignK * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignVStep * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * BF16_PER_BLOCK * sizeof(uint16_t);
    if (hasG) {
        sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * FP32_PER_BLOCK * sizeof(float);
    }
    if (hasFusedGating) {
        sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * BF16_PER_BLOCK * sizeof(uint16_t);
    }
    return AlignU64(sz, BLOCK_ALIGN_BYTES);
}

uint64_t ComputeRingTmpBufBytes(uint32_t nv, uint32_t dk, uint32_t vStep, uint32_t lBank, bool stateFp32, bool hasG,
                                bool hasFusedGating, uint32_t inBufNum)
{
    const uint64_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint64_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint64_t alignMetaSeq = AlignU32(META_CHUNK + 1U, INT32_PER_BLOCK);
    const uint64_t alignNv = AlignU32(nv, BF16_PER_BLOCK);
    const uint64_t alignL = AlignU32(lBank, FP32_PER_BLOCK);
    const uint64_t workMatElems = ComputeWorkMatElems(dk, vStep, lBank);
    const uint64_t stateElemBytes = stateFp32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t maxAll = static_cast<uint64_t>(lBank) + MAX_DRAFT;

    uint64_t offset = 0;
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignMetaSeq * sizeof(int32_t);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(META_CHUNK) * sizeof(int32_t);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(META_CHUNK) * sizeof(int32_t);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(META_CHUNK) * sizeof(int32_t);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(META_CHUNK) * sizeof(int32_t);
    if (hasFusedGating) {
        offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
        offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
    }

    if (stateFp32) {
        for (uint32_t p = 0; p < inBufNum; ++p) {
            offset = AlignBankU64(offset, 0ULL) + alignVStep * alignK * stateElemBytes;
        }
    } else {
        for (uint32_t p = 0; p < inBufNum; ++p) {
            offset = AlignBankU64(offset, 256ULL) + alignVStep * alignK * stateElemBytes;
        }
        offset = AlignBankU64(offset, 0ULL) + alignVStep * alignK * sizeof(float);
    }

    offset = AlignBankU64(offset, 256ULL) + workMatElems * sizeof(float);
    offset = AlignBankU64(offset, 0ULL) + static_cast<uint64_t>(DOT_ROW_CHUNK) * FP32_PER_BLOCK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(GRAM_STRIDE) * sizeof(float);
    offset = AlignBankU64(offset, 256ULL) + maxAll * alignK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + maxAll * alignVStep * sizeof(float);
    offset = AlignBankU64(offset, 256ULL) + static_cast<uint64_t>(MAX_DRAFT) * alignK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignVStep * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * BF16_PER_BLOCK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * FP32_PER_BLOCK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignL * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignVStep * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * GRAM_STRIDE * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * GRAM_STRIDE * sizeof(float);
    const uint64_t vecTmpElems = std::max<uint64_t>({alignK, alignNv, static_cast<uint64_t>(MAX_DRAFT) * BF16_PER_BLOCK});
    offset = AlignU64(offset, UB_ALIGN_BYTES) + vecTmpElems * sizeof(float);

    offset = AlignU64(offset, UB_ALIGN_BYTES);
    offset += static_cast<uint64_t>(inBufNum) * ComputeRingSlotInBytes(dk, vStep, lBank, hasG, hasFusedGating);

    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignVStep * sizeof(uint16_t);
    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignVStep * sizeof(uint16_t);
    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * alignK * sizeof(uint16_t);
    offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(MAX_DRAFT) * FP32_PER_BLOCK * sizeof(float);
    return AlignU64(offset, UB_ALIGN_BYTES);
}

bool SelectRingConfig(uint32_t b, uint32_t nv, uint32_t dk, uint32_t dv, uint32_t lBank, bool stateFp32, bool hasG,
                      bool hasFusedGating, uint32_t aivNum, uint64_t ubSize, uint32_t &outVStep, uint32_t &outInBuf)
{
    std::vector<uint32_t> candidates;
    if (dv <= 128U) {
        candidates.push_back(dv);
    }
    constexpr uint32_t fixedCands[] = {128U, 64U, 32U, 16U, 8U};
    for (uint32_t c : fixedCands) {
        if (c < dv) {
            candidates.push_back(c);
        }
    }
    if (candidates.empty()) {
        candidates.push_back(dv);
    }

    auto fits = [&](uint32_t vs, uint32_t inB) -> bool {
        return ComputeRingTmpBufBytes(nv, dk, vs, lBank, stateFp32, hasG, hasFusedGating, inB) + PIPE_RESERVE_BYTES <=
               ubSize;
    };

    struct Cand {
        uint32_t vs;
        uint32_t inB;
        uint64_t worstCoreRows;
    };
    std::vector<Cand> pingPongCands;
    for (uint32_t c : candidates) {
        if (fits(c, 2U)) {
            const uint64_t tiles = static_cast<uint64_t>(b) * nv * CeilDivU32(dv, c);
            const uint64_t perCore = (tiles + aivNum - 1ULL) / aivNum;
            pingPongCands.push_back({c, 2U, perCore * c});
        }
    }
    if (!pingPongCands.empty()) {
        Cand best = pingPongCands[0];
        for (size_t i = 1; i < pingPongCands.size(); ++i) {
            if (pingPongCands[i].vs >= 32U && pingPongCands[i].worstCoreRows * 100ULL <= best.worstCoreRows * 88ULL) {
                best = pingPongCands[i];
            }
        }
        outVStep = best.vs;
        outInBuf = best.inB;
        return true;
    }
    for (uint32_t c : candidates) {
        if (fits(c, 1U)) {
            outVStep = c;
            outInBuf = 1U;
            return true;
        }
    }
    return false;
}

uint32_t ComputeRingQ1WorkMatElems(uint32_t dk, uint32_t vStep, uint32_t lBank)
{
    const uint32_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint32_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint32_t compactK = std::min(alignK, REPEAT_LEN);
    const uint32_t dotElems = std::min(alignVStep, Q1_DOT_ROW_CHUNK) * compactK;
    const uint32_t brcbElems = alignVStep * FP32_PER_BLOCK;
    const uint32_t histReduceElems = (lBank + Q1_MAX_DRAFT) * std::min(alignVStep, REPEAT_LEN);
    return std::max({dotElems, brcbElems, histReduceElems});
}

uint64_t ComputeRingQ1SlotInBytes(uint32_t dk, uint32_t vStep, uint32_t lBank)
{
    const uint64_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint64_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint64_t alignL = AlignU32(lBank, FP32_PER_BLOCK);
    uint64_t sz = 0;
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(lBank) * alignK * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(lBank) * alignVStep * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + alignL * sizeof(float);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + alignK * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + alignK * sizeof(uint16_t);
    sz = AlignU64(sz, BLOCK_ALIGN_BYTES) + alignVStep * sizeof(uint16_t);
    return AlignU64(sz, BLOCK_ALIGN_BYTES);
}

uint64_t ComputeRingQ1TmpBufBytes(uint32_t nv, uint32_t dk, uint32_t vStep, uint32_t lBank, bool stateFp32,
                                  bool hasFusedGating, uint32_t inBufNum)
{
    const uint64_t alignK = AlignU32(dk, BF16_PER_BLOCK);
    const uint64_t alignVStep = AlignU32(vStep, BF16_PER_BLOCK);
    const uint64_t alignNv = AlignU32(nv, BF16_PER_BLOCK);
    const uint64_t workMatElems = ComputeRingQ1WorkMatElems(dk, vStep, lBank);
    const uint64_t stateElemBytes = stateFp32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t maxAll = static_cast<uint64_t>(lBank) + Q1_MAX_DRAFT;

    uint64_t offset = 0;
    for (uint32_t i = 0; i < 4U; ++i) {
        offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(META_CHUNK) * sizeof(int32_t);
    }
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(uint16_t);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
    if (hasFusedGating) {
        offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
        offset = AlignU64(offset, UB_ALIGN_BYTES) + alignNv * sizeof(float);
    }

    if (stateFp32) {
        for (uint32_t p = 0; p < inBufNum; ++p) {
            offset = AlignBankU64(offset, 0ULL) + alignVStep * alignK * stateElemBytes;
        }
    } else {
        for (uint32_t p = 0; p < inBufNum; ++p) {
            offset = AlignBankU64(offset, 256ULL) + alignVStep * alignK * stateElemBytes;
        }
        offset = AlignBankU64(offset, 0ULL) + alignVStep * alignK * sizeof(float);
    }

    offset = AlignBankU64(offset, 256ULL) + workMatElems * sizeof(float);
    offset = AlignBankU64(offset, 0ULL) + static_cast<uint64_t>(Q1_DOT_ROW_CHUNK) * FP32_PER_BLOCK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(GRAM_STRIDE) * sizeof(float);
    offset = AlignBankU64(offset, 256ULL) + maxAll * alignK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + maxAll * alignVStep * sizeof(float);
    offset = AlignBankU64(offset, 256ULL) + alignK * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignVStep * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + alignVStep * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(GRAM_STRIDE) * sizeof(float);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + static_cast<uint64_t>(GRAM_STRIDE) * sizeof(float);
    const uint64_t vecTmpElems = std::max<uint64_t>(alignK, alignNv);
    offset = AlignU64(offset, UB_ALIGN_BYTES) + vecTmpElems * sizeof(float);

    offset = AlignU64(offset, UB_ALIGN_BYTES);
    offset += static_cast<uint64_t>(inBufNum) * ComputeRingQ1SlotInBytes(dk, vStep, lBank);

    for (uint32_t ob = 0; ob < 2U; ++ob) {
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + alignVStep * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + alignVStep * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + alignK * sizeof(uint16_t);
        offset = AlignU64(offset, BLOCK_ALIGN_BYTES) + static_cast<uint64_t>(FP32_PER_BLOCK) * sizeof(float);
    }
    return AlignU64(offset, UB_ALIGN_BYTES);
}

bool SelectRingQ1Config(uint32_t b, uint32_t nv, uint32_t dk, uint32_t dv, uint32_t lBank, bool stateFp32,
                        bool hasFusedGating, uint32_t aivNum, uint64_t ubSize, uint32_t &outVStep, uint32_t &outInBuf)
{
    std::vector<uint32_t> candidates;
    if (dv <= 128U) {
        candidates.push_back(dv);
    }
    constexpr uint32_t fixedCands[] = {128U, 64U, 32U, 16U, 8U};
    for (uint32_t c : fixedCands) {
        if (c < dv) {
            candidates.push_back(c);
        }
    }
    if (candidates.empty()) {
        candidates.push_back(dv);
    }

    auto fits = [&](uint32_t vs, uint32_t inB) -> bool {
        return ComputeRingQ1TmpBufBytes(nv, dk, vs, lBank, stateFp32, hasFusedGating, inB) + PIPE_RESERVE_BYTES <=
               ubSize;
    };

    struct Cand {
        uint32_t vs;
        uint32_t inB;
        uint64_t worstCoreRows;
    };
    std::vector<Cand> pingPongCands;
    for (uint32_t c : candidates) {
        if (fits(c, 2U)) {
            const uint64_t tiles = static_cast<uint64_t>(b) * nv * CeilDivU32(dv, c);
            const uint64_t perCore = (tiles + aivNum - 1ULL) / aivNum;
            pingPongCands.push_back({c, 2U, perCore * c});
        }
    }
    if (!pingPongCands.empty()) {
        Cand best = pingPongCands[0];
        for (size_t i = 1; i < pingPongCands.size(); ++i) {
            if (pingPongCands[i].vs >= 32U && pingPongCands[i].worstCoreRows * 100ULL <= best.worstCoreRows * 88ULL) {
                best = pingPongCands[i];
            }
        }
        outVStep = best.vs;
        outInBuf = best.inB;
        return true;
    }
    for (uint32_t c : candidates) {
        if (fits(c, 1U)) {
            outVStep = c;
            outInBuf = 1U;
            return true;
        }
    }
    return false;
}

} // namespace

static ge::graphStatus TilingPrepareForRecurrentGatedDeltaRuleFastRing(gert::TilingParseContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *compileInfo = context->GetCompiledInfo<RecurrentGatedDeltaRuleFastRingCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto *platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
        compileInfo->aivNum = ascendcPlatform.GetCoreNumAiv();
    }
    if (compileInfo->aivNum == 0U) {
        compileInfo->aivNum = 48U;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus RecurrentGatedDeltaRuleFastRingTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *compileInfo = context->GetCompileInfo<RecurrentGatedDeltaRuleFastRingCompileInfo>();
    uint64_t ubSize = (compileInfo != nullptr) ? compileInfo->ubSize : 196608ULL;
    uint32_t aivNum = (compileInfo != nullptr && compileInfo->aivNum > 0U) ? compileInfo->aivNum : 48U;

    const auto *qShape = context->GetInputShape(QUERY_INDEX);
    const auto *kShape = context->GetInputShape(KEY_INDEX);
    const auto *vShape = context->GetInputShape(VALUE_INDEX);
    const auto *betaShape = context->GetInputShape(BETA_INDEX);
    const auto *stateShape = context->GetInputShape(STATE_INDEX);
    const auto *dCacheShape = context->GetInputShape(DCACHE_INDEX);
    const auto *kCacheShape = context->GetInputShape(KCACHE_INDEX);
    const auto *gCacheShape = context->GetInputShape(GCACHE_INDEX);
    const auto *seqShape = context->GetInputShape(ACTUAL_SEQ_LENGTHS_INDEX);
    const auto *idxShape = context->GetInputShape(SSM_STATE_INDICES_INDEX);
    const auto *stateDesc = context->GetInputDesc(STATE_INDEX);
    if (!qShape || !kShape || !vShape || !betaShape || !stateShape || !dCacheShape || !kCacheShape || !gCacheShape ||
        !seqShape || !idxShape || !stateDesc) {
        return ge::GRAPH_FAILED;
    }

    const auto &qs = qShape->GetOriginShape();
    const auto &vs = vShape->GetOriginShape();
    const auto &ss = stateShape->GetOriginShape();
    const auto &ds = dCacheShape->GetOriginShape();
    const auto &ls = seqShape->GetOriginShape();
    const auto &is = idxShape->GetOriginShape();

    float scale = 1.0f;
    bool useQkL2Norm = false;
    bool useBetaSigmoid = false;
    int64_t seqLenMode = 0;
    int64_t nullBlockId = -1;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (const auto *p = attrs->GetAttrPointer<float>(0)) {
            scale = *p;
        }
        if (const auto *p = attrs->GetAttrPointer<bool>(1)) {
            useQkL2Norm = *p;
        }
        if (const auto *p = attrs->GetAttrPointer<bool>(2)) {
            useBetaSigmoid = *p;
        }
        if (const auto *p = attrs->GetAttrPointer<int64_t>(3)) {
            seqLenMode = *p;
        }
        if (const auto *p = attrs->GetAttrPointer<int64_t>(4)) {
            nullBlockId = *p;
        }
    }

    const int64_t T = qs.GetDim(0);
    const int64_t NK = qs.GetDim(1);
    const int64_t DK = qs.GetDim(2);
    const int64_t NV = vs.GetDim(1);
    const int64_t DV = vs.GetDim(2);
    const int64_t SBlockNum = ss.GetDim(0);
    const int64_t BufSlots = ds.GetDim(0);
    const int64_t RingLenTotal = ds.GetDim(2); // 2 * LBank (ping-pong banks!)
    const int64_t B = is.GetDim(0);
    if (T <= 0 || NK <= 0 || DK <= 0 || NV <= 0 || DV <= 0 || SBlockNum <= 0 || BufSlots <= 0 || B <= 0 ||
        (NV % NK != 0) || RingLenTotal < 2 || (RingLenTotal % 2 != 0) || (RingLenTotal / 2) > MAX_BANK_LEN) {
        OP_LOGE("RecurrentGatedDeltaRuleFastRing", "Invalid ring/tensor dimensions (ringLen=%ld).", RingLenTotal);
        return ge::GRAPH_FAILED;
    }
    const bool isUniformQ1 = (seqLenMode == 3) && (T == B);
    const int64_t expectedSeq = (seqLenMode == 1 || seqLenMode == 2) ? (B + 1) : B;
    if (ls.GetDim(0) != expectedSeq) {
        OP_LOGE("RecurrentGatedDeltaRuleFastRing", "actual_seq_lengths length mismatch.");
        return ge::GRAPH_FAILED;
    }

    const bool hasG = (context->GetOptionalInputTensor(G_INDEX) != nullptr);
    const bool hasA = (context->GetOptionalInputTensor(A_INDEX) != nullptr);
    const bool hasALog = (context->GetOptionalInputTensor(ALOG_INDEX) != nullptr);
    const bool hasDtBias = (context->GetOptionalInputTensor(DTBIAS_INDEX) != nullptr);
    const bool hasFusedGating = (hasA || hasALog || hasDtBias);
    if (hasFusedGating && !(hasA && hasALog && hasDtBias)) {
        return ge::GRAPH_FAILED;
    }
    if (hasFusedGating && hasG) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType stateDtype = stateDesc->GetDataType();
    const bool stateFp32 = (stateDtype == ge::DT_FLOAT);
    bool dtBiasFp32 = false;
    if (hasFusedGating) {
        const auto *dtDesc = context->GetOptionalInputDesc(DTBIAS_INDEX);
        dtBiasFp32 = (dtDesc != nullptr && dtDesc->GetDataType() == ge::DT_FLOAT);
    }

    const uint32_t lBank = static_cast<uint32_t>(RingLenTotal / 2);
    uint32_t vStep = 64U;
    uint32_t inBufNum = 2U;
    uint64_t tmpBufBytes = 0ULL;
    if (isUniformQ1) {
        if (!SelectRingQ1Config(static_cast<uint32_t>(B), static_cast<uint32_t>(NV), static_cast<uint32_t>(DK),
                                static_cast<uint32_t>(DV), lBank, stateFp32, hasFusedGating, aivNum, ubSize, vStep,
                                inBufNum)) {
            OP_LOGE("RecurrentGatedDeltaRuleFastRing", "Q1 shape exceeds UB capacity.");
            return ge::GRAPH_FAILED;
        }
        tmpBufBytes = ComputeRingQ1TmpBufBytes(static_cast<uint32_t>(NV), static_cast<uint32_t>(DK), vStep, lBank,
                                               stateFp32, hasFusedGating, inBufNum);
    } else {
        if (!SelectRingConfig(static_cast<uint32_t>(B), static_cast<uint32_t>(NV), static_cast<uint32_t>(DK),
                              static_cast<uint32_t>(DV), lBank, stateFp32, hasG, hasFusedGating, aivNum, ubSize, vStep,
                              inBufNum)) {
            OP_LOGE("RecurrentGatedDeltaRuleFastRing", "Shape exceeds UB capacity.");
            return ge::GRAPH_FAILED;
        }
        tmpBufBytes = ComputeRingTmpBufBytes(static_cast<uint32_t>(NV), static_cast<uint32_t>(DK), vStep, lBank,
                                             stateFp32, hasG, hasFusedGating, inBufNum);
    }

    uint64_t stateStride1 = static_cast<uint64_t>(DV) * static_cast<uint64_t>(DK);
    uint64_t stateStride0 = static_cast<uint64_t>(NV) * stateStride1;
    if (const auto *st = context->GetInputStride(STATE_INDEX); st != nullptr && st->GetDimNum() == 4) {
        stateStride0 = static_cast<uint64_t>(st->GetStride(0));
        stateStride1 = static_cast<uint64_t>(st->GetStride(1));
    }
    auto readStrided3D0 = [&](size_t idx, int64_t heads, int64_t dim) -> uint64_t {
        if (const auto *st = context->GetInputStride(idx); st != nullptr && st->GetDimNum() == 3) {
            return static_cast<uint64_t>(st->GetStride(0));
        }
        return static_cast<uint64_t>(heads) * static_cast<uint64_t>(dim);
    };
    const uint64_t qStride0 = readStrided3D0(QUERY_INDEX, NK, DK);
    const uint64_t kStride0 = readStrided3D0(KEY_INDEX, NK, DK);
    const uint64_t vStride0 = readStrided3D0(VALUE_INDEX, NV, DV);
    uint64_t betaStride0 = static_cast<uint64_t>(NV);
    if (const auto *st = context->GetInputStride(BETA_INDEX); st != nullptr && st->GetDimNum() == 2) {
        betaStride0 = static_cast<uint64_t>(st->GetStride(0));
    }
    uint64_t aStride0 = static_cast<uint64_t>(NV);
    if (hasFusedGating) {
        if (const auto *st = context->GetInputStride(A_INDEX); st != nullptr && st->GetDimNum() == 2) {
            aStride0 = static_cast<uint64_t>(st->GetStride(0));
        }
    }

    const uint64_t totalTasks =
        static_cast<uint64_t>(B) * static_cast<uint64_t>(NV) * static_cast<uint64_t>(CeilDivU32(static_cast<uint32_t>(DV), vStep));
    const uint32_t activeCores = static_cast<uint32_t>(std::min<uint64_t>(aivNum, std::max<uint64_t>(1ULL, totalTasks)));

    RecurrentGatedDeltaRuleFastRingTilingData td{};
    td.vectorCoreNum = activeCores;
    td.tmpBufBytes = static_cast<uint32_t>(tmpBufBytes);
    td.t = static_cast<uint32_t>(T);
    td.nk = static_cast<uint32_t>(NK);
    td.dk = static_cast<uint32_t>(DK);
    td.nv = static_cast<uint32_t>(NV);
    td.dv = static_cast<uint32_t>(DV);
    td.sBlockNum = static_cast<uint32_t>(SBlockNum);
    td.bufSlots = static_cast<uint32_t>(BufSlots);
    td.ringLen = static_cast<uint32_t>(RingLenTotal);
    td.b = static_cast<uint32_t>(B);
    td.vStep = vStep;
    td.inBufNum = inBufNum;
    td.hasG = hasG ? 1U : 0U;
    td.useQkL2Norm = useQkL2Norm ? 1U : 0U;
    td.useBetaSigmoid = useBetaSigmoid ? 1U : 0U;
    td.hasFusedGating = hasFusedGating ? 1U : 0U;
    td.dtBiasFp32 = dtBiasFp32 ? 1U : 0U;
    td.seqLenMode = static_cast<uint32_t>(seqLenMode);
    td.nullBlockId = static_cast<int32_t>(nullBlockId);
    td.scale = scale;
    td.reserved0 = 0U;
    td.stateStride0 = stateStride0;
    td.stateStride1 = stateStride1;
    td.qStride0 = qStride0;
    td.kStride0 = kStride0;
    td.vStride0 = vStride0;
    td.betaStride0 = betaStride0;
    td.aStride0 = aStride0;

    context->SetBlockDim(activeCores);
    const uint64_t tilingKey = isUniformQ1 ? (stateFp32 ? 3ULL : 2ULL) : (stateFp32 ? 1ULL : 0ULL);
    context->SetTilingKey(tilingKey);
    auto *raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetCapacity() < sizeof(td)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &td, sizeof(td));
    raw->SetDataSize(sizeof(td));

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(SYS_WORKSPACE_BYTES);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RecurrentGatedDeltaRuleFastRing)
    .Tiling(RecurrentGatedDeltaRuleFastRingTilingFunc)
    .TilingParse<RecurrentGatedDeltaRuleFastRingCompileInfo>(TilingPrepareForRecurrentGatedDeltaRuleFastRing);

} // namespace optiling
