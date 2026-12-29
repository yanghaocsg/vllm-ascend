/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_FAST_RING_ARCH22_H
#define RECURRENT_GATED_DELTA_RULE_FAST_RING_ARCH22_H

#include <type_traits>
#include "kernel_operator.h"
#include "../recurrent_gated_delta_rule_fast_ring_tiling_data.h"

namespace RecurrentGatedDeltaRuleFastRingNs {

using namespace AscendC;

constexpr uint32_t RING_MAX_DRAFT = 8;
constexpr uint32_t RING_MAX_HIST = 24;
constexpr uint32_t RING_GRAM_STRIDE = 24; // 3 * FP32_PER_BLOCK (32B aligned, covers up to 24 entries)
constexpr uint32_t RING_META_CHUNK = 64;
constexpr uint32_t BF16_PER_BLOCK = 16;
constexpr uint32_t FP16_PER_BLOCK = 16;
constexpr uint32_t FP32_PER_BLOCK = 8;
constexpr uint32_t INT32_PER_BLOCK = 8;
constexpr uint32_t REPEAT_LEN = 64;
constexpr uint32_t MAX_REPEAT_TIME = 255;
constexpr uint32_t DOT_ROW_CHUNK = 64;
constexpr uint32_t UB_ALIGN_BYTES = 256;
constexpr uint32_t BLOCK_ALIGN_BYTES = 32;
constexpr float L2NORM_EPS = 1.0e-6f;
constexpr float SOFTPLUS_THRESHOLD = 20.0f;

__aicore__ inline uint32_t CeilU32(uint32_t x, uint32_t y)
{
    return x / y + static_cast<uint32_t>(x % y != 0U);
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

__aicore__ inline uint32_t MaxU32(uint32_t a, uint32_t b)
{
    return (a > b) ? a : b;
}

__aicore__ inline uint32_t AlignBytes(uint32_t x)
{
    return CeilU32(x, UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
}

__aicore__ inline uint32_t AlignBank(uint32_t x, uint32_t wantMod512)
{
    const uint32_t a = AlignBytes(x);
    return ((a & 511U) == wantMod512) ? a : (a + UB_ALIGN_BYTES);
}

__aicore__ inline uint32_t AlignBlock(uint32_t x)
{
    return CeilU32(x, BLOCK_ALIGN_BYTES) * BLOCK_ALIGN_BYTES;
}

struct RGDRFastRingInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR beta;
    GM_ADDR state;
    GM_ADDR dCache;
    GM_ADDR kCache;
    GM_ADDR gCache;
    GM_ADDR actualSeqLengths;
    GM_ADDR ssmStateIndices;
    GM_ADDR bufStateIndices;
    GM_ADDR writePos;
    GM_ADDR isFlush;
    GM_ADDR g;
    GM_ADDR a;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR out;
    GM_ADDR stateOut;
    GM_ADDR dCacheOut;
    GM_ADDR kCacheOut;
    GM_ADDR gCacheOut;
};

struct RingTaskDesc {
    uint32_t batchIdx;
    uint32_t headIdx;
    uint32_t kHeadIdx;
    uint32_t vTileIdx;
    uint32_t vStart;
    uint32_t curV;
    uint32_t alignCurV;
    uint32_t seq0;
    uint32_t seqLen;
    uint32_t histLen;
    uint32_t readBasePos;
    uint32_t writeBasePos;
    uint64_t stateSlot;
    uint64_t bufSlot;
    bool valid;
    bool doFlush;
    bool writeKCache;
    bool writeGCache;
    bool reuseQKAndGram;
};

template <typename StateType>
class RGDRFastRingArch22 {
public:
    static constexpr bool STATE_FP32 = std::is_same_v<StateType, float>;

    __aicore__ inline explicit RGDRFastRingArch22(const RecurrentGatedDeltaRuleFastRingTilingData *td) : td_(td)
    {
        B_ = td->b;
        T_ = td->t;
        NK_ = td->nk;
        realK_ = td->dk;
        NV_ = td->nv;
        realV_ = td->dv;
        headRatio_ = NV_ / NK_;
        LTotal_ = td->ringLen;          // Total ring dim2 = 2 * LBank_ (2 ping-pong banks!)
        L_ = LTotal_ / 2U;              // Per-bank capacity (e.g., 16 when ringLen == 32)
        scale_ = td->scale;
        vStep_ = td->vStep;
        inBufNum_ = td->inBufNum;
        hasG_ = (td->hasG != 0U);
        useQkL2Norm_ = (td->useQkL2Norm != 0U);
        useBetaSigmoid_ = (td->useBetaSigmoid != 0U);
        hasFusedGating_ = (td->hasFusedGating != 0U);
        dtBiasFp32_ = (td->dtBiasFp32 != 0U);
        seqLenMode_ = td->seqLenMode;
        nullBlockId_ = td->nullBlockId;
        stateStride0_ = td->stateStride0;
        stateStride1_ = td->stateStride1;
        qStride0_ = td->qStride0;
        kStride0_ = td->kStride0;
        vStride0_ = td->vStride0;
        betaStride0_ = td->betaStride0;
        aStride0_ = td->aStride0;

        alignK_ = CeilU32(realK_, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        alignVStep_ = CeilU32(vStep_, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        alignNv_ = CeilU32(NV_, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        alignL_ = CeilU32(L_, FP32_PER_BLOCK) * FP32_PER_BLOCK;
        numVTiles_ = CeilU32(realV_, vStep_);

        const uint32_t compactK = MinU32(alignK_, REPEAT_LEN);
        const uint32_t dotElems = MinU32(alignVStep_, DOT_ROW_CHUNK) * compactK;
        const uint32_t brcbElems = alignVStep_ * FP32_PER_BLOCK;
        const uint32_t histReduceElems = (L_ + RING_MAX_DRAFT) * MinU32(alignVStep_, REPEAT_LEN);
        workMatElems_ = MaxU32(MaxU32(dotElems, brcbElems), histReduceElems);
    }

    __aicore__ inline void Init(const RGDRFastRingInitParams &p, TPipe *pipe)
    {
        pipe_ = pipe;
        blockIdx_ = GetBlockIdx();
        blockDim_ = GetBlockNum();

        queryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.query));
        keyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.key));
        valueGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.value));
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.beta));
        stateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateType *>(p.state));
        stateOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ StateType *>(p.stateOut));
        dCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(p.dCache));
        dCacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(p.dCacheOut));
        kCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(p.kCache));
        kCacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(p.kCacheOut));
        gCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(p.gCache));
        gCacheOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(p.gCacheOut));
        seqLenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p.actualSeqLengths));
        stateIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p.ssmStateIndices));
        bufIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p.bufStateIndices));
        writePosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p.writePos));
        isFlushGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p.isFlush));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.out));

        if (hasG_) {
            gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(p.g));
        }
        if (hasFusedGating_) {
            aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.a));
            aLogGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(p.aLog));
            if (dtBiasFp32_) {
                dtBiasFp32Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(p.dtBias));
            } else {
                dtBiasBf16Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(p.dtBias));
            }
        }

        InitBuffers();
        InitEvents();
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= blockDim_ || B_ == 0U || T_ == 0U || NV_ == 0U || realV_ == 0U || realK_ == 0U) {
            return;
        }

        const uint64_t totalTasks =
            static_cast<uint64_t>(B_) * static_cast<uint64_t>(NV_) * static_cast<uint64_t>(numVTiles_);
        const uint64_t baseCount = totalTasks / blockDim_;
        const uint64_t rem = totalTasks % blockDim_;
        const uint64_t myCount = baseCount + static_cast<uint64_t>(blockIdx_ < rem);
        if (myCount == 0ULL) {
            return;
        }
        const uint64_t taskBegin = static_cast<uint64_t>(blockIdx_) * baseCount +
                                   static_cast<uint64_t>(MinU32(blockIdx_, static_cast<uint32_t>(rem)));
        const uint64_t taskEnd = taskBegin + myCount;

        if (hasFusedGating_) {
            LoadHeadGatingParams();
        }
        if (seqLenMode_ == 1U) {
            EnsureMetaLoaded(0U);
            const int32_t off0 = seqLenUb_.GetValue(0U);
            trackedSeq0_ = (off0 > 0) ? static_cast<uint32_t>(off0) : 0U;
            trackedBatch_ = 0U;
        }

        RingTaskDesc curDesc = BuildTaskDesc(static_cast<uint32_t>(taskBegin));
        uint32_t curSlot = 0U;
        if (curDesc.valid) {
            PrefetchTask(curDesc, curSlot);
        }

        for (uint64_t tid = taskBegin; tid < taskEnd; ++tid) {
            RingTaskDesc nextDesc{};
            const bool hasNext = (tid + 1ULL) < taskEnd;
            const uint32_t nextSlot = (inBufNum_ > 1U) ? (curSlot ^ 1U) : 0U;
            if (hasNext) {
                nextDesc = BuildTaskDesc(static_cast<uint32_t>(tid + 1ULL));
                if (inBufNum_ > 1U && nextDesc.valid) {
                    PrefetchTask(nextDesc, nextSlot);
                }
            }

            if (curDesc.valid) {
                ComputeTask(curDesc, curSlot);
            } else if (curDesc.seqLen > 0U) {
                ZeroOutputsForTile(curDesc);
            }

            if (hasNext) {
                curDesc = nextDesc;
                curSlot = nextSlot;
                if (inBufNum_ == 1U && curDesc.valid) {
                    PrefetchTask(curDesc, curSlot);
                }
            }
        }

        if (outMte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(evtOutMte3V_);
            outMte3Pending_ = false;
        }
        for (uint32_t p = 0U; p < inBufNum_; ++p) {
            if (inSlotPendingMte3_[p]) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtStateMte3Mte2_[p]);
                inSlotPendingMte3_[p] = false;
            }
            if (inSlotPendingV_[p]) {
                WaitFlag<HardEvent::V_MTE2>(evtVMte2_[p]);
                inSlotPendingV_[p] = false;
            }
        }
    }

private:
    __aicore__ __attribute__((noinline)) void InitBuffers()
    {
        pipe_->InitBuffer(tmpBuf_, td_->tmpBufBytes);
        uint32_t offset = 0U;

        const uint32_t alignMetaSeq = CeilU32(RING_META_CHUNK + 1U, INT32_PER_BLOCK) * INT32_PER_BLOCK;
        seqLenUb_ = tmpBuf_.GetWithOffset<int32_t>(alignMetaSeq, offset);
        offset = AlignBytes(offset + alignMetaSeq * sizeof(int32_t));

        stateIdxUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        bufIdxUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        writePosUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        isFlushUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        if (hasFusedGating_) {
            aLogUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
            offset = AlignBytes(offset + alignNv_ * sizeof(float));
            dtBiasUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
            offset = AlignBytes(offset + alignNv_ * sizeof(float));
        }

        // State ping-pong buffers (bank-staggered on DAV_2201; read-only during draft verify!)
        if constexpr (STATE_FP32) {
            for (uint32_t p = 0U; p < inBufNum_; ++p) {
                offset = AlignBank(offset, 0U);
                stateFp32InSlot_[p] = tmpBuf_.GetWithOffset<float>(alignVStep_ * alignK_, offset);
                offset += alignVStep_ * alignK_ * sizeof(float);
            }
        } else {
            for (uint32_t p = 0U; p < inBufNum_; ++p) {
                offset = AlignBank(offset, 256U);
                stateBf16InSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(alignVStep_ * alignK_, offset);
                offset += alignVStep_ * alignK_ * sizeof(bfloat16_t);
            }
            offset = AlignBank(offset, 0U);
            stateFp32WorkUb_ = tmpBuf_.GetWithOffset<float>(alignVStep_ * alignK_, offset);
            offset += alignVStep_ * alignK_ * sizeof(float);
        }

        // Compact workMatUb_ (bank group 8..15) + BlockReduceSum reduceTmpUb_ (bank group 0..7) + wHistUb_
        offset = AlignBank(offset, 256U);
        workMatUb_ = tmpBuf_.GetWithOffset<float>(workMatElems_, offset);
        offset += workMatElems_ * sizeof(float);

        offset = AlignBank(offset, 0U);
        reduceTmpUb_ = tmpBuf_.GetWithOffset<float>(DOT_ROW_CHUNK * FP32_PER_BLOCK, offset);
        offset += DOT_ROW_CHUNK * FP32_PER_BLOCK * sizeof(float);

        offset = AlignBytes(offset);
        wHistUb_ = tmpBuf_.GetWithOffset<float>(RING_GRAM_STRIDE, offset);
        offset += RING_GRAM_STRIDE * sizeof(float);

        // Unified FP32 working buffers: [0..pos-1] = committed history, [pos..pos+curTok-1] = draft tokens
        const uint32_t maxAll = L_ + RING_MAX_DRAFT;
        offset = AlignBank(offset, 256U);
        kAllUb_ = tmpBuf_.GetWithOffset<float>(maxAll * alignK_, offset);
        offset += maxAll * alignK_ * sizeof(float);

        offset = AlignBytes(offset);
        dAllUb_ = tmpBuf_.GetWithOffset<float>(maxAll * alignVStep_, offset);
        offset += maxAll * alignVStep_ * sizeof(float);

        offset = AlignBank(offset, 256U);
        qUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * alignK_, offset);
        offset += RING_MAX_DRAFT * alignK_ * sizeof(float);

        offset = AlignBytes(offset);
        attnChunkUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * alignVStep_, offset);
        offset += RING_MAX_DRAFT * alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        betaUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * BF16_PER_BLOCK, offset);
        offset += RING_MAX_DRAFT * BF16_PER_BLOCK * sizeof(float);

        offset = AlignBytes(offset);
        gDraftUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * FP32_PER_BLOCK, offset);
        offset += RING_MAX_DRAFT * FP32_PER_BLOCK * sizeof(float);

        offset = AlignBytes(offset);
        gHistUb_ = tmpBuf_.GetWithOffset<float>(alignL_, offset);
        offset += alignL_ * sizeof(float);

        offset = AlignBytes(offset);
        projUb_ = tmpBuf_.GetWithOffset<float>(alignVStep_, offset);
        offset += alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        gramKKUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * RING_GRAM_STRIDE, offset);
        offset += RING_MAX_DRAFT * RING_GRAM_STRIDE * sizeof(float);

        offset = AlignBytes(offset);
        gramKQUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * RING_GRAM_STRIDE, offset);
        offset += RING_MAX_DRAFT * RING_GRAM_STRIDE * sizeof(float);

        offset = AlignBytes(offset);
        const uint32_t vecTmpElems = MaxU32(MaxU32(alignK_, alignNv_), RING_MAX_DRAFT * BF16_PER_BLOCK);
        vecTmpUb_ = tmpBuf_.GetWithOffset<float>(vecTmpElems, offset);
        offset += vecTmpElems * sizeof(float);

        // Per-slot MTE2 staging buffers (history + draft)
        offset = AlignBytes(offset);
        for (uint32_t p = 0U; p < inBufNum_; ++p) {
            offset = AlignBlock(offset);
            kHistInSlot_[p] = tmpBuf_.GetWithOffset<half>(L_ * alignK_, offset);
            offset += L_ * alignK_ * sizeof(half);

            offset = AlignBlock(offset);
            dHistInSlot_[p] = tmpBuf_.GetWithOffset<half>(L_ * alignVStep_, offset);
            offset += L_ * alignVStep_ * sizeof(half);

            offset = AlignBlock(offset);
            gHistInSlot_[p] = tmpBuf_.GetWithOffset<float>(alignL_, offset);
            offset += alignL_ * sizeof(float);

            offset = AlignBlock(offset);
            qInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(RING_MAX_DRAFT * alignK_, offset);
            offset += RING_MAX_DRAFT * alignK_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            kInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(RING_MAX_DRAFT * alignK_, offset);
            offset += RING_MAX_DRAFT * alignK_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            vInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(RING_MAX_DRAFT * alignVStep_, offset);
            offset += RING_MAX_DRAFT * alignVStep_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            betaInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(RING_MAX_DRAFT * BF16_PER_BLOCK, offset);
            offset += RING_MAX_DRAFT * BF16_PER_BLOCK * sizeof(bfloat16_t);

            if (hasG_) {
                offset = AlignBlock(offset);
                gInSlot_[p] = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * FP32_PER_BLOCK, offset);
                offset += RING_MAX_DRAFT * FP32_PER_BLOCK * sizeof(float);
            }
            if (hasFusedGating_) {
                offset = AlignBlock(offset);
                aInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(RING_MAX_DRAFT * BF16_PER_BLOCK, offset);
                offset += RING_MAX_DRAFT * BF16_PER_BLOCK * sizeof(bfloat16_t);
            }
            offset = AlignBlock(offset);
        }

        // MTE3 output staging buffers
        offset = AlignBlock(offset);
        outOutUb_ = tmpBuf_.GetWithOffset<bfloat16_t>(RING_MAX_DRAFT * alignVStep_, offset);
        offset += RING_MAX_DRAFT * alignVStep_ * sizeof(bfloat16_t);

        offset = AlignBlock(offset);
        dCacheOutUb_ = tmpBuf_.GetWithOffset<half>(RING_MAX_DRAFT * alignVStep_, offset);
        offset += RING_MAX_DRAFT * alignVStep_ * sizeof(half);

        offset = AlignBlock(offset);
        kCacheOutUb_ = tmpBuf_.GetWithOffset<half>(RING_MAX_DRAFT * alignK_, offset);
        offset += RING_MAX_DRAFT * alignK_ * sizeof(half);

        offset = AlignBlock(offset);
        gCacheOutUb_ = tmpBuf_.GetWithOffset<float>(RING_MAX_DRAFT * FP32_PER_BLOCK, offset);
    }

    __aicore__ inline void InitEvents()
    {
        evtMte2V_[0] = EVENT_ID0;
        evtMte2V_[1] = EVENT_ID1;
        evtVMte2_[0] = EVENT_ID2;
        evtVMte2_[1] = EVENT_ID3;
        evtOutVMte3_ = EVENT_ID0;
        evtOutMte3V_ = EVENT_ID0;
        evtStateVMte3_[0] = EVENT_ID1;
        evtStateVMte3_[1] = EVENT_ID2;
        evtStateMte3Mte2_[0] = EVENT_ID0;
        evtStateMte3Mte2_[1] = EVENT_ID1;
        evtMetaMte2S_ = EVENT_ID0;
        evtMetaSMte2_ = EVENT_ID0;
        evtVS_ = EVENT_ID0;
        evtSV_ = EVENT_ID0;
    }

    __aicore__ __attribute__((noinline)) void LoadHeadGatingParams()
    {
        const uint32_t alignNvFp32 = CeilU32(NV_, FP32_PER_BLOCK) * FP32_PER_BLOCK;
        DataCopyExtParams aLogParams{1, static_cast<uint32_t>(NV_ * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> aLogPad{true, 0, static_cast<uint8_t>(alignNvFp32 - NV_), 0};
        DataCopyPad(aLogUb_, aLogGm_[0], aLogParams, aLogPad);

        if (dtBiasFp32_) {
            DataCopyPad(dtBiasUb_, dtBiasFp32Gm_[0], aLogParams, aLogPad);
            SetFlag<HardEvent::MTE2_V>(evtMte2V_[0]);
            WaitFlag<HardEvent::MTE2_V>(evtMte2V_[0]);
        } else {
            LocalTensor<bfloat16_t> dtBiasTmp = vecTmpUb_.ReinterpretCast<bfloat16_t>();
            DataCopyExtParams dtParams{1, static_cast<uint32_t>(NV_ * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> dtPad{true, 0, static_cast<uint8_t>(alignNv_ - NV_), 0};
            DataCopyPad(dtBiasTmp, dtBiasBf16Gm_[0], dtParams, dtPad);
            SetFlag<HardEvent::MTE2_V>(evtMte2V_[0]);
            WaitFlag<HardEvent::MTE2_V>(evtMte2V_[0]);
            Cast(dtBiasUb_, dtBiasTmp, RoundMode::CAST_NONE, alignNv_);
            PipeBarrier<PIPE_V>();
        }
        Exp(aLogUb_, aLogUb_, alignNvFp32);
        PipeBarrier<PIPE_V>();
        Muls(aLogUb_, aLogUb_, -1.0f, alignNvFp32);
        SetFlag<HardEvent::V_S>(evtVS_);
        WaitFlag<HardEvent::V_S>(evtVS_);
    }

    __aicore__ __attribute__((noinline)) void EnsureMetaLoaded(uint32_t batchIdx)
    {
        if (metaLoaded_ && batchIdx >= metaChunkStart_ && batchIdx < metaChunkStart_ + RING_META_CHUNK) {
            return;
        }
        if (metaLoaded_) {
            SetFlag<HardEvent::S_MTE2>(evtMetaSMte2_);
            WaitFlag<HardEvent::S_MTE2>(evtMetaSMte2_);
        }
        metaChunkStart_ = (batchIdx / RING_META_CHUNK) * RING_META_CHUNK;
        const uint32_t idxCount = MinU32(RING_META_CHUNK, B_ - metaChunkStart_);
        const uint32_t alignedIdx = CeilU32(idxCount, INT32_PER_BLOCK) * INT32_PER_BLOCK;
        const uint32_t seqCount = (seqLenMode_ != 0U) ? (idxCount + 1U) : idxCount;
        const uint32_t alignedSeq = CeilU32(seqCount, INT32_PER_BLOCK) * INT32_PER_BLOCK;

        DataCopyExtParams seqP{1, static_cast<uint32_t>(seqCount * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> seqPad{true, 0, static_cast<uint8_t>(alignedSeq - seqCount), 0};
        DataCopyPad(seqLenUb_, seqLenGm_[metaChunkStart_], seqP, seqPad);

        DataCopyExtParams idxP{1, static_cast<uint32_t>(idxCount * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> idxPad{true, 0, static_cast<uint8_t>(alignedIdx - idxCount), 0};
        DataCopyPad(stateIdxUb_, stateIdxGm_[metaChunkStart_], idxP, idxPad);
        DataCopyPad(bufIdxUb_, bufIdxGm_[metaChunkStart_], idxP, idxPad);
        DataCopyPad(writePosUb_, writePosGm_[metaChunkStart_], idxP, idxPad);
        DataCopyPad(isFlushUb_, isFlushGm_[metaChunkStart_], idxP, idxPad);

        SetFlag<HardEvent::MTE2_S>(evtMetaMte2S_);
        WaitFlag<HardEvent::MTE2_S>(evtMetaMte2S_);
        metaLoaded_ = true;
    }

    __aicore__ inline int32_t GetSeqLenAt(uint32_t batchIdx)
    {
        EnsureMetaLoaded(batchIdx);
        const uint32_t localB = batchIdx - metaChunkStart_;
        if (seqLenMode_ == 2U) {
            return seqLenUb_.GetValue(localB + 1U) - seqLenUb_.GetValue(localB);
        }
        if (seqLenMode_ == 1U) {
            return seqLenUb_.GetValue(localB + 1U);
        }
        return seqLenUb_.GetValue(localB);
    }

    __aicore__ __attribute__((noinline)) RingTaskDesc BuildTaskDesc(uint32_t taskId)
    {
        RingTaskDesc d{};
        const uint32_t subH = taskId % headRatio_;
        const uint32_t rem0 = taskId / headRatio_;
        d.vTileIdx = rem0 % numVTiles_;
        const uint32_t rem1 = rem0 / numVTiles_;
        d.kHeadIdx = rem1 % NK_;
        d.batchIdx = rem1 / NK_;
        d.headIdx = d.kHeadIdx * headRatio_ + subH;
        d.vStart = d.vTileIdx * vStep_;
        d.curV = MinU32(vStep_, realV_ - d.vStart);
        d.alignCurV = CeilU32(d.curV, BF16_PER_BLOCK) * BF16_PER_BLOCK;
        d.writeKCache = (d.vTileIdx == 0U) && (subH == 0U);
        d.writeGCache = (d.vTileIdx == 0U);

        if (batchMetaCached_ && cachedBatchIdx_ == d.batchIdx) {
            d.seq0 = cachedSeq0_;
            d.seqLen = cachedSeqLen_;
            d.histLen = cachedHistLen_;
            d.valid = cachedValid_;
            d.stateSlot = cachedStateSlot_;
            d.bufSlot = cachedBufSlot_;
            d.doFlush = cachedDoFlush_;
            d.readBasePos = cachedReadBasePos_;
            d.writeBasePos = cachedWriteBasePos_;
        } else {
            EnsureMetaLoaded(d.batchIdx);
            const uint32_t localB = d.batchIdx - metaChunkStart_;
            if (seqLenMode_ == 2U) {
                const int32_t c0 = seqLenUb_.GetValue(localB);
                const int32_t c1 = seqLenUb_.GetValue(localB + 1U);
                const int32_t sl = c1 - c0;
                d.seq0 = (c0 > 0) ? static_cast<uint32_t>(c0) : 0U;
                d.seqLen = (sl > 0) ? static_cast<uint32_t>(sl) : 0U;
            } else {
                while (trackedBatch_ < d.batchIdx) {
                    const int32_t slPrev = GetSeqLenAt(trackedBatch_);
                    if (slPrev > 0) {
                        trackedSeq0_ += static_cast<uint32_t>(slPrev);
                    }
                    ++trackedBatch_;
                }
                EnsureMetaLoaded(d.batchIdx);
                const int32_t sl = GetSeqLenAt(d.batchIdx);
                d.seq0 = trackedSeq0_;
                d.seqLen = (sl > 0) ? static_cast<uint32_t>(sl) : 0U;
            }
            EnsureMetaLoaded(d.batchIdx);
            const int32_t sSlot = stateIdxUb_.GetValue(localB);
            const int32_t bSlot = bufIdxUb_.GetValue(localB);
            int32_t rawPos = writePosUb_.GetValue(localB);
            if (rawPos < 0) {
                rawPos = 0;
            }
            const uint32_t readBank = (static_cast<uint32_t>(rawPos) >= L_) ? 1U : 0U;
            uint32_t pos = static_cast<uint32_t>(rawPos) - readBank * L_;
            if (pos > L_) {
                pos = L_;
            }
            const int32_t flFlag = isFlushUb_.GetValue(localB);

            d.histLen = pos;
            d.valid = (d.seqLen > 0U) && (d.seqLen <= RING_MAX_DRAFT) && (d.seqLen <= L_) && (sSlot > nullBlockId_) &&
                      (bSlot > nullBlockId_);
            d.stateSlot = d.valid ? static_cast<uint64_t>(sSlot) : 0ULL;
            d.bufSlot = d.valid ? static_cast<uint64_t>(bSlot) : 0ULL;
            d.doFlush = d.valid && ((flFlag != 0) || (d.histLen + d.seqLen > L_));
            const uint32_t writeBank = d.doFlush ? (1U - readBank) : readBank;
            d.readBasePos = readBank * L_;
            d.writeBasePos = writeBank * L_ + (d.doFlush ? 0U : pos);

            batchMetaCached_ = true;
            cachedBatchIdx_ = d.batchIdx;
            cachedSeq0_ = d.seq0;
            cachedSeqLen_ = d.seqLen;
            cachedHistLen_ = d.histLen;
            cachedValid_ = d.valid;
            cachedStateSlot_ = d.stateSlot;
            cachedBufSlot_ = d.bufSlot;
            cachedDoFlush_ = d.doFlush;
            cachedReadBasePos_ = d.readBasePos;
            cachedWriteBasePos_ = d.writeBasePos;
        }

        // GQA reuse of k_hist + q/k draft + Gram matrices on Non-Flush consecutive tasks sharing (batch, kHead)!
        d.reuseQKAndGram = d.valid && (!d.doFlush) && qkCachedValid_ && (qkCachedBatch_ == d.batchIdx) &&
                           (qkCachedKHead_ == d.kHeadIdx);
        if (d.valid && (!d.doFlush)) {
            qkCachedValid_ = true;
            qkCachedBatch_ = d.batchIdx;
            qkCachedKHead_ = d.kHeadIdx;
        } else {
            qkCachedValid_ = false;
        }
        return d;
    }

    __aicore__ inline void WaitPendingOutMte3()
    {
        if (outMte3Pending_) {
            WaitFlag<HardEvent::MTE3_V>(evtOutMte3V_);
            outMte3Pending_ = false;
        }
    }

    __aicore__ __attribute__((noinline)) void MatVecDot(const LocalTensor<float> &mat, const LocalTensor<float> &vec,
                                                        LocalTensor<float> dst, uint32_t rows)
    {
        const uint8_t kBlocks = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
        if (alignK_ < REPEAT_LEN) {
            for (uint32_t j = 0U; j < rows; j += DOT_ROW_CHUNK) {
                const uint8_t rep = static_cast<uint8_t>(MinU32(DOT_ROW_CHUNK, rows - j));
                Mul(workMatUb_, mat[j * alignK_], vec, alignK_, rep, {1, 1, 1, kBlocks, kBlocks, 0});
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dst[j], workMatUb_, alignK_, rep, 1, 1, kBlocks);
                PipeBarrier<PIPE_V>();
            }
        } else {
            constexpr uint8_t compactRepStride = REPEAT_LEN / FP32_PER_BLOCK;
            for (uint32_t j = 0U; j < rows; j += DOT_ROW_CHUNK) {
                const uint32_t curRows = MinU32(DOT_ROW_CHUNK, rows - j);
                const uint8_t rep = static_cast<uint8_t>(curRows);
                Mul(workMatUb_, mat[j * alignK_], vec, REPEAT_LEN, rep, {1, 1, 1, compactRepStride, kBlocks, 0});
                for (uint32_t off = REPEAT_LEN; off < alignK_; off += REPEAT_LEN) {
                    const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - off);
                    PipeBarrier<PIPE_V>();
                    MulAddDst(workMatUb_, mat[j * alignK_ + off], vec[off], mask, rep,
                              {1, 1, 1, compactRepStride, kBlocks, 0});
                }
                PipeBarrier<PIPE_V>();
                BlockReduceSum<float>(reduceTmpUb_, workMatUb_, static_cast<int32_t>(curRows), REPEAT_LEN, 1, 1,
                                      compactRepStride);
                PipeBarrier<PIPE_V>();
                const uint32_t fullGroups = curRows / FP32_PER_BLOCK;
                if (fullGroups > 0U) {
                    BlockReduceSum<float>(dst[j], reduceTmpUb_, static_cast<int32_t>(fullGroups), REPEAT_LEN, 1, 1,
                                          compactRepStride);
                }
                const uint32_t remRows = curRows & (FP32_PER_BLOCK - 1U);
                if (remRows > 0U) {
                    BlockReduceSum<float>(dst[j + fullGroups * FP32_PER_BLOCK], reduceTmpUb_[fullGroups * REPEAT_LEN],
                                          1, static_cast<int32_t>(remRows * FP32_PER_BLOCK), 1, 1, compactRepStride);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Vectorized history linear combination: dst[0..curV-1] += sum_{j=0..cnt-1} (wHistUb_[j] * gramRow[j]) * dBase[j]
    // Eliminates O(cnt) scalar GetValue + Axpy + PipeBarrier stalls!
    __aicore__ __attribute__((noinline)) void AccumHistoryRows(LocalTensor<float> dst, const LocalTensor<float> &dBase,
                                                               const LocalTensor<float> &gramRow, uint32_t cnt,
                                                               uint32_t curV, uint32_t alignCurV)
    {
        if (cnt == 0U) {
            return;
        }
        const uint8_t vBlocks = static_cast<uint8_t>(alignCurV / FP32_PER_BLOCK);
        const uint8_t brcbRep = static_cast<uint8_t>(CeilU32(cnt, FP32_PER_BLOCK));
        Mul(vecTmpUb_, wHistUb_, gramRow, cnt);
        PipeBarrier<PIPE_V>();
        Brcb(reduceTmpUb_, vecTmpUb_, brcbRep, {1, FP32_PER_BLOCK});
        PipeBarrier<PIPE_V>();
        for (uint32_t off = 0U; off < alignCurV; off += REPEAT_LEN) {
            const uint32_t chunkW = MinU32(REPEAT_LEN, alignCurV - off);
            const uint8_t chunkBlocks = static_cast<uint8_t>(chunkW / FP32_PER_BLOCK);
            Mul(workMatUb_, dBase[off], reduceTmpUb_, chunkW, static_cast<uint8_t>(cnt),
                {1, 1, 0, chunkBlocks, vBlocks, 1});
            PipeBarrier<PIPE_V>();
            uint32_t active = cnt;
            while (active > 1U) {
                const uint32_t halfCnt = active / 2U;
                const uint32_t oddStart = active - halfCnt;
                Add(workMatUb_, workMatUb_, workMatUb_[oddStart * chunkW], chunkW, static_cast<uint8_t>(halfCnt),
                    {1, 1, 1, chunkBlocks, chunkBlocks, chunkBlocks});
                PipeBarrier<PIPE_V>();
                active = oddStart;
            }
            const uint32_t addLen = (off < curV) ? MinU32(chunkW, curV - off) : 0U;
            if (addLen > 0U) {
                Add(dst[off], dst[off], workMatUb_, addLen);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ __attribute__((noinline)) void NormalizeRowsInPlace(LocalTensor<float> mat, uint32_t curTok,
                                                                   float postScale)
    {
        const uint8_t kBlocks = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
        const uint8_t rep = static_cast<uint8_t>(curTok);
        if (alignK_ <= REPEAT_LEN) {
            Mul(workMatUb_, mat, mat, alignK_, rep, {1, 1, 1, kBlocks, kBlocks, kBlocks});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(projUb_, workMatUb_, alignK_, rep, 1, 1, kBlocks);
        } else {
            constexpr uint8_t compactRepStride = REPEAT_LEN / FP32_PER_BLOCK;
            Mul(workMatUb_, mat, mat, REPEAT_LEN, rep, {1, 1, 1, compactRepStride, kBlocks, kBlocks});
            for (uint32_t off = REPEAT_LEN; off < alignK_; off += REPEAT_LEN) {
                const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - off);
                PipeBarrier<PIPE_V>();
                MulAddDst(workMatUb_, mat[off], mat[off], mask, rep, {1, 1, 1, compactRepStride, kBlocks, kBlocks});
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(projUb_, workMatUb_, REPEAT_LEN, rep, 1, 1, compactRepStride);
        }
        PipeBarrier<PIPE_V>();
        Adds(projUb_, projUb_, L2NORM_EPS, curTok);
        PipeBarrier<PIPE_V>();
        Rsqrt(projUb_, projUb_, curTok);
        PipeBarrier<PIPE_V>();
        if (postScale != 1.0f) {
            Muls(projUb_, projUb_, postScale, curTok);
            PipeBarrier<PIPE_V>();
        }
        Brcb(vecTmpUb_, projUb_, 1U, {1, FP32_PER_BLOCK});
        PipeBarrier<PIPE_V>();
        for (uint32_t off = 0U; off < alignK_; off += REPEAT_LEN) {
            const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - off);
            Mul(mat[off], mat[off], vecTmpUb_, mask, rep, {1, 1, 0, kBlocks, kBlocks, 1});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RankOneUpdate(LocalTensor<float> &dst, const LocalTensor<float> &vec,
                                         const LocalTensor<float> &rowScalars, uint32_t rows)
    {
        const uint8_t dstRepStride = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
        for (uint32_t i = 0U; i < alignK_; i += REPEAT_LEN) {
            const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - i);
            for (uint32_t j = 0U; j < rows; j += MAX_REPEAT_TIME) {
                const uint8_t repeatTime = static_cast<uint8_t>(MinU32(MAX_REPEAT_TIME, rows - j));
                MulAddDst(dst[j * alignK_ + i], vec[i], rowScalars[j * FP32_PER_BLOCK], mask, repeatTime,
                          {1, 1, 0, dstRepStride, 0, 1});
            }
        }
    }

    __aicore__ __attribute__((noinline)) void PrefetchTask(const RingTaskDesc &d, uint32_t slotIdx)
    {
        if (inSlotPendingMte3_[slotIdx]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtStateMte3Mte2_[slotIdx]);
            inSlotPendingMte3_[slotIdx] = false;
        }
        if (inSlotPendingV_[slotIdx]) {
            WaitFlag<HardEvent::V_MTE2>(evtVMte2_[slotIdx]);
            inSlotPendingV_[slotIdx] = false;
        }

        // 1. Load checkpoint S_0 (strictly 1S!)
        const uint64_t stateOffset =
            d.stateSlot * stateStride0_ + static_cast<uint64_t>(d.headIdx) * stateStride1_ +
            static_cast<uint64_t>(d.vStart) * realK_;
        constexpr uint32_t blockElems = STATE_FP32 ? FP32_PER_BLOCK : BF16_PER_BLOCK;
        const uint32_t alignKState = CeilU32(realK_, blockElems) * blockElems;
        const uint32_t dstStride = (alignK_ - alignKState) / blockElems;
        DataCopyExtParams stateParams{static_cast<uint16_t>(d.curV),
                                      static_cast<uint32_t>(realK_ * sizeof(StateType)), 0,
                                      static_cast<uint32_t>(dstStride), 0};
        DataCopyPadExtParams<StateType> statePad{true, 0, static_cast<uint8_t>(alignKState - realK_), 0};
        if constexpr (STATE_FP32) {
            if (dstStride != 0U) {
                Duplicate<float>(stateFp32InSlot_[slotIdx], 0.0f, alignK_ * d.curV);
                SetFlag<HardEvent::V_MTE2>(evtVMte2_[slotIdx]);
                WaitFlag<HardEvent::V_MTE2>(evtVMte2_[slotIdx]);
            }
            DataCopyPad(stateFp32InSlot_[slotIdx], stateGm_[stateOffset], stateParams, statePad);
        } else {
            DataCopyPad(stateBf16InSlot_[slotIdx], stateGm_[stateOffset], stateParams, statePad);
        }

        // 2. Load committed ring history from active read bank [readBasePos .. readBasePos + histLen - 1]
        if (d.histLen > 0U) {
            const uint64_t dHistBase = ((d.bufSlot * NV_ + d.headIdx) * LTotal_ + d.readBasePos) * realV_ + d.vStart;
            DataCopyExtParams dHistP{static_cast<uint16_t>(d.histLen), static_cast<uint32_t>(d.curV * sizeof(half)),
                                     static_cast<uint32_t>((realV_ - d.curV) * sizeof(half)), 0, 0};
            DataCopyPadExtParams<half> dHistPad{true, 0, static_cast<uint8_t>(d.alignCurV - d.curV), 0};
            DataCopyPad(dHistInSlot_[slotIdx], dCacheGm_[dHistBase], dHistP, dHistPad);

            if (!d.reuseQKAndGram) {
                const uint64_t kHistBase = ((d.bufSlot * NK_ + d.kHeadIdx) * LTotal_ + d.readBasePos) * realK_;
                DataCopyExtParams kHistP{static_cast<uint16_t>(d.histLen), static_cast<uint32_t>(realK_ * sizeof(half)),
                                         0, 0, 0};
                DataCopyPadExtParams<half> kHistPad{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
                DataCopyPad(kHistInSlot_[slotIdx], kCacheGm_[kHistBase], kHistP, kHistPad);
            }

            const uint64_t gHistBase = (d.bufSlot * NV_ + d.headIdx) * LTotal_ + d.readBasePos;
            const uint32_t alignHistG = CeilU32(d.histLen, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            DataCopyExtParams gHistP{1, static_cast<uint32_t>(d.histLen * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> gHistPad{true, 0, static_cast<uint8_t>(alignHistG - d.histLen), 0};
            DataCopyPad(gHistInSlot_[slotIdx], gCacheGm_[gHistBase], gHistP, gHistPad);
        }

        // 3. Load draft tokens [seq0 .. seq0 + seqLen - 1]
        const uint32_t curTok = d.seqLen;
        if (!d.reuseQKAndGram) {
            const uint64_t qBase = static_cast<uint64_t>(d.seq0) * qStride0_ +
                                   static_cast<uint64_t>(d.kHeadIdx) * realK_;
            const uint64_t kBase = static_cast<uint64_t>(d.seq0) * kStride0_ +
                                   static_cast<uint64_t>(d.kHeadIdx) * realK_;
            DataCopyExtParams qP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)),
                                 static_cast<uint32_t>((qStride0_ - realK_) * sizeof(bfloat16_t)), 0, 0};
            DataCopyExtParams kP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)),
                                 static_cast<uint32_t>((kStride0_ - realK_) * sizeof(bfloat16_t)), 0, 0};
            DataCopyPadExtParams<bfloat16_t> qkPad{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
            DataCopyPad(qInSlot_[slotIdx], queryGm_[qBase], qP, qkPad);
            DataCopyPad(kInSlot_[slotIdx], keyGm_[kBase], kP, qkPad);
        }

        const uint64_t vBase = static_cast<uint64_t>(d.seq0) * vStride0_ +
                               static_cast<uint64_t>(d.headIdx) * realV_ + d.vStart;
        DataCopyExtParams vP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(d.curV * sizeof(bfloat16_t)),
                             static_cast<uint32_t>((vStride0_ - d.curV) * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadExtParams<bfloat16_t> vPad{true, 0, static_cast<uint8_t>(d.alignCurV - d.curV), 0};
        DataCopyPad(vInSlot_[slotIdx], valueGm_[vBase], vP, vPad);

        const uint64_t betaBase = static_cast<uint64_t>(d.seq0) * betaStride0_ + d.headIdx;
        DataCopyExtParams betaP{static_cast<uint16_t>(curTok), sizeof(bfloat16_t),
                                static_cast<uint32_t>((betaStride0_ - 1ULL) * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadExtParams<bfloat16_t> betaPad{true, 0, static_cast<uint8_t>(BF16_PER_BLOCK - 1U), 0};
        DataCopyPad(betaInSlot_[slotIdx], betaGm_[betaBase], betaP, betaPad);

        if (hasFusedGating_) {
            const uint64_t aBase = static_cast<uint64_t>(d.seq0) * aStride0_ + d.headIdx;
            DataCopyExtParams aP{static_cast<uint16_t>(curTok), sizeof(bfloat16_t),
                                 static_cast<uint32_t>((aStride0_ - 1ULL) * sizeof(bfloat16_t)), 0, 0};
            DataCopyPad(aInSlot_[slotIdx], aGm_[aBase], aP, betaPad);
        } else if (hasG_) {
            const uint64_t gBase = static_cast<uint64_t>(d.seq0) * NV_ + d.headIdx;
            DataCopyExtParams gP{static_cast<uint16_t>(curTok), sizeof(float),
                                 static_cast<uint32_t>((NV_ - 1U) * sizeof(float)), 0, 0};
            DataCopyPadExtParams<float> gPad{true, 0, static_cast<uint8_t>(FP32_PER_BLOCK - 1U), 0};
            DataCopyPad(gInSlot_[slotIdx], gGm_[gBase], gP, gPad);
        }

        SetFlag<HardEvent::MTE2_V>(evtMte2V_[slotIdx]);
    }

    __aicore__ __attribute__((noinline)) void FlushHistoryOntoState(LocalTensor<float> &workState, uint32_t pos,
                                                                    uint32_t curV, uint32_t alignCurV,
                                                                    uint8_t brcbRepeats)
    {
        float wFl[RING_MAX_HIST];
        wFl[pos - 1U] = 1.0f;
        for (int32_t h = static_cast<int32_t>(pos) - 2; h >= 0; --h) {
            wFl[h] = wFl[h + 1] * gHistUb_.GetValue(static_cast<uint32_t>(h) + 1U);
        }
        const float totalDecay = wFl[0] * gHistUb_.GetValue(0U);

        Muls(workState, workState, totalDecay, alignK_ * curV);
        for (uint32_t h = 0U; h < pos; ++h) {
            if (wFl[h] != 1.0f) {
                Muls(kAllUb_[h * alignK_], kAllUb_[h * alignK_], wFl[h], alignK_);
            }
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t h = 0U; h < pos; ++h) {
            Brcb(workMatUb_, dAllUb_[h * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            RankOneUpdate(workState, kAllUb_[h * alignK_], workMatUb_, curV);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeTask(const RingTaskDesc &d, uint32_t slotIdx)
    {
        WaitFlag<HardEvent::MTE2_V>(evtMte2V_[slotIdx]);

        const uint32_t curTok = d.seqLen;
        const uint32_t pos = d.histLen;
        const bool hasScalarDecay = hasG_ || hasFusedGating_;
        const float negExpAVal = hasFusedGating_ ? aLogUb_.GetValue(d.headIdx) : 0.0f;
        const float dtBiasVal = hasFusedGating_ ? dtBiasUb_.GetValue(d.headIdx) : 0.0f;
        const uint8_t brcbRepeats = static_cast<uint8_t>(CeilU32(d.curV, FP32_PER_BLOCK));

        LocalTensor<float> workState = stateFp32WorkUb_;
        if constexpr (STATE_FP32) {
            workState = stateFp32InSlot_[slotIdx];
        } else {
            Cast(stateFp32WorkUb_, stateBf16InSlot_[slotIdx], RoundMode::CAST_NONE, alignK_ * d.curV);
            PipeBarrier<PIPE_V>();
        }

        // Convert history + draft inputs into FP32 UB
        if (pos > 0U) {
            Cast(dAllUb_, dHistInSlot_[slotIdx], RoundMode::CAST_NONE, pos * d.alignCurV);
            if (!d.reuseQKAndGram) {
                Cast(kAllUb_, kHistInSlot_[slotIdx], RoundMode::CAST_NONE, pos * alignK_);
            }
            const uint32_t alignHistG = CeilU32(pos, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            DataCopy(gHistUb_, gHistInSlot_[slotIdx], alignHistG);
        }

        const uint32_t draftKBase = d.doFlush ? (pos * alignK_) : (pos * alignK_);
        const uint32_t draftVBase = pos * d.alignCurV;
        if (!d.reuseQKAndGram) {
            Cast(qUb_, qInSlot_[slotIdx], RoundMode::CAST_NONE, curTok * alignK_);
            Cast(kAllUb_[draftKBase], kInSlot_[slotIdx], RoundMode::CAST_NONE, curTok * alignK_);
        }
        Cast(dAllUb_[draftVBase], vInSlot_[slotIdx], RoundMode::CAST_NONE, curTok * d.alignCurV);
        Cast(betaUb_, betaInSlot_[slotIdx], RoundMode::CAST_NONE, curTok * BF16_PER_BLOCK);
        if (!hasFusedGating_ && hasG_) {
            DataCopy(gDraftUb_, gInSlot_[slotIdx], curTok * FP32_PER_BLOCK);
        }
        PipeBarrier<PIPE_V>();

        if (!d.reuseQKAndGram) {
            if (useQkL2Norm_) {
                NormalizeRowsInPlace(qUb_, curTok, scale_);
                NormalizeRowsInPlace(kAllUb_[draftKBase], curTok, 1.0f);
            } else {
                Muls(qUb_, qUb_, scale_, curTok * alignK_);
                PipeBarrier<PIPE_V>();
            }
        }

        if (useBetaSigmoid_) {
            const uint32_t nBeta = curTok * BF16_PER_BLOCK;
            Muls(betaUb_, betaUb_, -1.0f, nBeta);
            PipeBarrier<PIPE_V>();
            Exp(betaUb_, betaUb_, nBeta);
            PipeBarrier<PIPE_V>();
            Adds(betaUb_, betaUb_, 1.0f, nBeta);
            PipeBarrier<PIPE_V>();
            Reciprocal(betaUb_, betaUb_, nBeta);
            PipeBarrier<PIPE_V>();
        }

        if (hasFusedGating_) {
            const uint32_t nA = curTok * BF16_PER_BLOCK;
            Cast(vecTmpUb_, aInSlot_[slotIdx], RoundMode::CAST_NONE, nA);
            PipeBarrier<PIPE_V>();
            Adds(vecTmpUb_, vecTmpUb_, dtBiasVal, nA);
            PipeBarrier<PIPE_V>();
            Mins(workMatUb_, vecTmpUb_, SOFTPLUS_THRESHOLD, nA);
            PipeBarrier<PIPE_V>();
            Exp(workMatUb_, workMatUb_, nA);
            PipeBarrier<PIPE_V>();
            Adds(workMatUb_, workMatUb_, 1.0f, nA);
            PipeBarrier<PIPE_V>();
            Ln(workMatUb_, workMatUb_, nA);
            PipeBarrier<PIPE_V>();
            Max(workMatUb_, workMatUb_, vecTmpUb_, nA);
            PipeBarrier<PIPE_V>();
            Muls(workMatUb_, workMatUb_, negExpAVal, nA);
            PipeBarrier<PIPE_V>();
            Exp(workMatUb_, workMatUb_, nA);
            PipeBarrier<PIPE_V>();
            DataCopy(gDraftUb_, workMatUb_, {static_cast<uint16_t>(curTok), 1, 1, 0});
            PipeBarrier<PIPE_V>();
        } else if (hasG_) {
            Exp(gDraftUb_, gDraftUb_, curTok * FP32_PER_BLOCK);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate<float>(gDraftUb_, 1.0f, curTok * FP32_PER_BLOCK);
            PipeBarrier<PIPE_V>();
        }

        // Precompute Gram matrices <k_j, k_draft_ti> and <k_j, q_draft_ti> before single V_S sync!
        // On Flush: draft verification starts fresh from S_committed (baseOffset = pos, only intra-draft Gram needed).
        // On Non-Flush: includes full committed history [0..pos-1] + prior draft [pos..pos+ti-1].
        if (d.doFlush) {
            for (uint32_t ti = 0U; ti < curTok; ++ti) {
                const uint32_t qOff = ti * alignK_;
                const uint32_t kOff = (pos + ti) * alignK_;
                if (ti > 0U) {
                    MatVecDot(kAllUb_[pos * alignK_], kAllUb_[kOff], gramKKUb_[ti * RING_GRAM_STRIDE], ti);
                }
                MatVecDot(kAllUb_[pos * alignK_], qUb_[qOff], gramKQUb_[ti * RING_GRAM_STRIDE], ti + 1U);
            }
        } else if (!d.reuseQKAndGram) {
            for (uint32_t ti = 0U; ti < curTok; ++ti) {
                const uint32_t qOff = ti * alignK_;
                const uint32_t kOff = (pos + ti) * alignK_;
                const uint32_t nPrev = pos + ti;
                if (nPrev > 0U) {
                    MatVecDot(kAllUb_, kAllUb_[kOff], gramKKUb_[ti * RING_GRAM_STRIDE], nPrev);
                }
                MatVecDot(kAllUb_, qUb_[qOff], gramKQUb_[ti * RING_GRAM_STRIDE], nPrev + 1U);
            }
        }

        SetFlag<HardEvent::V_S>(evtVS_);
        WaitFlag<HardEvent::V_S>(evtVS_);

        // If Flush: materialize committed history [0..pos-1] onto workState via Backward Decay Folding!
        if (d.doFlush && pos > 0U) {
            FlushHistoryOntoState(workState, pos, d.curV, d.alignCurV, brcbRepeats);
        }

        // Read-Only-State Algebraic Elimination for all curTok draft tokens (ONLY 2*curTok 2D passes!)
        // Pre-populate wHistUb_[0..histCnt-1] with committed backward decay products and [histCnt..histCnt+curTok-1]
        // with 1.0f ONCE before the draft loop -> zero scalar Gram GetValue / Axpy loop!
        float cumDecay = 1.0f;
        const uint32_t histBase = d.doFlush ? pos : 0U;
        const uint32_t histCnt = d.doFlush ? 0U : pos;
        if (histCnt > 0U) {
            float wHistInit[RING_MAX_HIST];
            wHistInit[histCnt - 1U] = 1.0f;
            for (int32_t h = static_cast<int32_t>(histCnt) - 2; h >= 0; --h) {
                wHistInit[h] = wHistInit[h + 1] * gHistUb_.GetValue(static_cast<uint32_t>(h) + 1U);
            }
            cumDecay = wHistInit[0] * gHistUb_.GetValue(0U);
            for (uint32_t h = 0U; h < histCnt; ++h) {
                wHistUb_.SetValue(h, wHistInit[h]);
            }
        }
        for (uint32_t ti = 0U; ti < curTok; ++ti) {
            wHistUb_.SetValue(histCnt + ti, 1.0f);
        }
        SetFlag<HardEvent::S_V>(evtSV_);
        WaitFlag<HardEvent::S_V>(evtSV_);

        for (uint32_t ti = 0U; ti < curTok; ++ti) {
            const uint32_t qOff = ti * alignK_;
            const uint32_t kOff = (pos + ti) * alignK_;
            const uint32_t vOff = (pos + ti) * d.alignCurV;
            const uint32_t nPrev = histCnt + ti;
            const float betaVal = betaUb_.GetValue(ti * BF16_PER_BLOCK);

            if (hasScalarDecay) {
                const float gCur = gDraftUb_.GetValue(ti * FP32_PER_BLOCK);
                cumDecay *= gCur;
                if (nPrev > 0U) {
                    Muls(wHistUb_, wHistUb_, gCur, nPrev);
                    PipeBarrier<PIPE_V>();
                }
            }

            // 1) proj = cumDecay * (S_base @ k_ti) + sum_{j<nPrev} (wHist[j] * <k_j, k_ti>) * delta_j
            MatVecDot(workState, kAllUb_[kOff], projUb_, d.curV);
            if (cumDecay != 1.0f) {
                Muls(projUb_, projUb_, cumDecay, d.curV);
                PipeBarrier<PIPE_V>();
            }
            if (nPrev > 0U) {
                AccumHistoryRows(projUb_, dAllUb_[histBase * d.alignCurV], gramKKUb_[ti * RING_GRAM_STRIDE], nPrev,
                                 d.curV, d.alignCurV);
            }

            // 2) delta_ti = beta_ti * (v_ti - proj) stored un-decayed into dAllUb_[vOff]
            Sub(dAllUb_[vOff], dAllUb_[vOff], projUb_, d.curV);
            PipeBarrier<PIPE_V>();
            Muls(dAllUb_[vOff], dAllUb_[vOff], betaVal, d.curV);
            PipeBarrier<PIPE_V>();

            // 3) out_ti = cumDecay * (S_base @ q_ti) + sum_{j<=nPrev} (wHist[j] * <k_j, q_ti>) * delta_j
            LocalTensor<float> outRow = attnChunkUb_[ti * d.alignCurV];
            MatVecDot(workState, qUb_[qOff], outRow, d.curV);
            if (cumDecay != 1.0f) {
                Muls(outRow, outRow, cumDecay, d.curV);
                PipeBarrier<PIPE_V>();
            }
            AccumHistoryRows(outRow, dAllUb_[histBase * d.alignCurV], gramKQUb_[ti * RING_GRAM_STRIDE], nPrev + 1U,
                             d.curV, d.alignCurV);
        }

        SetFlag<HardEvent::S_V>(evtSV_);
        WaitFlag<HardEvent::S_V>(evtSV_);

        // Prepare MTE3 outputs (out + ring cache entries + optional 1S flushed checkpoint state)
        WaitPendingOutMte3();
        Cast(outOutUb_, attnChunkUb_, RoundMode::CAST_RINT, curTok * d.alignCurV);
        Cast(dCacheOutUb_, dAllUb_[pos * d.alignCurV], RoundMode::CAST_RINT, curTok * d.alignCurV);
        if (d.writeKCache) {
            Cast(kCacheOutUb_, kAllUb_[pos * alignK_], RoundMode::CAST_RINT, curTok * alignK_);
        }
        if (d.writeGCache) {
            DataCopy(gCacheOutUb_, gDraftUb_, curTok * FP32_PER_BLOCK);
        }
        SetFlag<HardEvent::V_MTE3>(evtOutVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtOutVMte3_);

        // Issue MTE3 writes for out + ring entries (2-bank disjoint destination: ZERO cross-core WAR race!)
        const uint32_t ringWritePos = d.writeBasePos;
        const uint64_t outBase = (static_cast<uint64_t>(d.seq0) * NV_ + d.headIdx) * realV_ + d.vStart;
        const uint32_t outSrcStride = (d.alignCurV - d.curV) / BF16_PER_BLOCK;
        DataCopyExtParams outP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(d.curV * sizeof(bfloat16_t)),
                               outSrcStride, static_cast<uint32_t>((NV_ * realV_ - d.curV) * sizeof(bfloat16_t)), 0};
        DataCopyPad(outGm_[outBase], outOutUb_, outP);

        const uint64_t dDstBase = ((d.bufSlot * NV_ + d.headIdx) * LTotal_ + ringWritePos) * realV_ + d.vStart;
        DataCopyExtParams dDstP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(d.curV * sizeof(half)),
                                outSrcStride, static_cast<uint32_t>((realV_ - d.curV) * sizeof(half)), 0};
        DataCopyPad(dCacheOutGm_[dDstBase], dCacheOutUb_, dDstP);

        if (d.writeKCache) {
            const uint64_t kDstBase = ((d.bufSlot * NK_ + d.kHeadIdx) * LTotal_ + ringWritePos) * realK_;
            const uint32_t kSrcStride = (alignK_ - realK_) / FP16_PER_BLOCK;
            DataCopyExtParams kDstP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(realK_ * sizeof(half)),
                                    kSrcStride, 0, 0};
            DataCopyPad(kCacheOutGm_[kDstBase], kCacheOutUb_, kDstP);
        }
        if (d.writeGCache) {
            const uint64_t gDstBase = (d.bufSlot * NV_ + d.headIdx) * LTotal_ + ringWritePos;
            DataCopyExtParams gDstP{static_cast<uint16_t>(curTok), sizeof(float), 0, 0, 0};
            DataCopyPad(gCacheOutGm_[gDstBase], gCacheOutUb_, gDstP);
        }

        SetFlag<HardEvent::MTE3_V>(evtOutMte3V_);
        outMte3Pending_ = true;

        // If Flush (pos > 0): write back materialized 1S checkpoint S_committed to stateOutGm_[stateSlot]!
        if (d.doFlush && pos > 0U) {
            if constexpr (!STATE_FP32) {
                Cast(stateBf16InSlot_[slotIdx], stateFp32WorkUb_, RoundMode::CAST_RINT, alignK_ * d.curV);
            }
            SetFlag<HardEvent::V_MTE3>(evtStateVMte3_[slotIdx]);
            WaitFlag<HardEvent::V_MTE3>(evtStateVMte3_[slotIdx]);

            const uint64_t dstStateOffset =
                d.stateSlot * stateStride0_ + static_cast<uint64_t>(d.headIdx) * stateStride1_ +
                static_cast<uint64_t>(d.vStart) * realK_;
            constexpr uint32_t blockElems = STATE_FP32 ? FP32_PER_BLOCK : BF16_PER_BLOCK;
            const uint32_t srcStride = (alignK_ - realK_) / blockElems;
            DataCopyExtParams stOutP{static_cast<uint16_t>(d.curV),
                                     static_cast<uint32_t>(realK_ * sizeof(StateType)), srcStride, 0, 0};
            if constexpr (STATE_FP32) {
                DataCopyPad(stateOutGm_[dstStateOffset], stateFp32InSlot_[slotIdx], stOutP);
            } else {
                DataCopyPad(stateOutGm_[dstStateOffset], stateBf16InSlot_[slotIdx], stOutP);
            }
            SetFlag<HardEvent::MTE3_MTE2>(evtStateMte3Mte2_[slotIdx]);
            inSlotPendingMte3_[slotIdx] = true;
        }

        SetFlag<HardEvent::V_MTE2>(evtVMte2_[slotIdx]);
        inSlotPendingV_[slotIdx] = true;
    }

    __aicore__ __attribute__((noinline)) void ZeroOutputsForTile(const RingTaskDesc &d)
    {
        const uint32_t curTok = MinU32(RING_MAX_DRAFT, d.seqLen);
        WaitPendingOutMte3();
        Duplicate<bfloat16_t>(outOutUb_, static_cast<bfloat16_t>(0.0f), curTok * d.alignCurV);
        SetFlag<HardEvent::V_MTE3>(evtOutVMte3_);
        WaitFlag<HardEvent::V_MTE3>(evtOutVMte3_);

        const uint64_t outBase = (static_cast<uint64_t>(d.seq0) * NV_ + d.headIdx) * realV_ + d.vStart;
        const uint32_t outSrcStride = (d.alignCurV - d.curV) / BF16_PER_BLOCK;
        DataCopyExtParams outP{static_cast<uint16_t>(curTok), static_cast<uint32_t>(d.curV * sizeof(bfloat16_t)),
                               outSrcStride, static_cast<uint32_t>((NV_ * realV_ - d.curV) * sizeof(bfloat16_t)), 0};
        DataCopyPad(outGm_[outBase], outOutUb_, outP);
        SetFlag<HardEvent::MTE3_V>(evtOutMte3V_);
        outMte3Pending_ = true;
    }

private:
    const RecurrentGatedDeltaRuleFastRingTilingData *td_;
    TPipe *pipe_{nullptr};

    GlobalTensor<bfloat16_t> queryGm_, keyGm_, valueGm_, betaGm_, aGm_, dtBiasBf16Gm_, outGm_;
    GlobalTensor<StateType> stateGm_, stateOutGm_;
    GlobalTensor<half> dCacheGm_, dCacheOutGm_, kCacheGm_, kCacheOutGm_;
    GlobalTensor<float> gCacheGm_, gCacheOutGm_, gGm_, aLogGm_, dtBiasFp32Gm_;
    GlobalTensor<int32_t> seqLenGm_, stateIdxGm_, bufIdxGm_, writePosGm_, isFlushGm_;

    TBuf<TPosition::VECCALC> tmpBuf_;
    LocalTensor<int32_t> seqLenUb_, stateIdxUb_, bufIdxUb_, writePosUb_, isFlushUb_;
    LocalTensor<float> aLogUb_, dtBiasUb_;

    LocalTensor<float> stateFp32InSlot_[2];
    LocalTensor<bfloat16_t> stateBf16InSlot_[2];
    LocalTensor<float> stateFp32WorkUb_;
    LocalTensor<float> workMatUb_;
    LocalTensor<float> reduceTmpUb_;
    LocalTensor<float> wHistUb_;

    LocalTensor<float> kAllUb_, dAllUb_, qUb_, attnChunkUb_, betaUb_, gDraftUb_, gHistUb_;
    LocalTensor<float> projUb_, gramKKUb_, gramKQUb_, vecTmpUb_;

    LocalTensor<half> kHistInSlot_[2], dHistInSlot_[2];
    LocalTensor<float> gHistInSlot_[2];
    LocalTensor<bfloat16_t> qInSlot_[2], kInSlot_[2], vInSlot_[2], betaInSlot_[2], aInSlot_[2];
    LocalTensor<float> gInSlot_[2];

    LocalTensor<bfloat16_t> outOutUb_;
    LocalTensor<half> dCacheOutUb_, kCacheOutUb_;
    LocalTensor<float> gCacheOutUb_;

    uint32_t B_{0}, T_{0}, NK_{0}, realK_{0}, NV_{0}, realV_{0}, headRatio_{1}, L_{16}, LTotal_{32};
    uint32_t vStep_{64}, inBufNum_{2};
    uint32_t alignK_{0}, alignVStep_{0}, alignNv_{0}, alignL_{16}, numVTiles_{1}, workMatElems_{0};
    uint32_t blockIdx_{0}, blockDim_{1}, seqLenMode_{0};
    int32_t nullBlockId_{-1};
    float scale_{1.0f};
    bool hasG_{false}, useQkL2Norm_{false}, useBetaSigmoid_{false}, hasFusedGating_{false}, dtBiasFp32_{false};

    uint64_t stateStride0_{0}, stateStride1_{0}, qStride0_{0}, kStride0_{0}, vStride0_{0}, betaStride0_{0}, aStride0_{0};

    bool metaLoaded_{false};
    uint32_t metaChunkStart_{0}, trackedBatch_{0}, trackedSeq0_{0};
    bool batchMetaCached_{false};
    uint32_t cachedBatchIdx_{0}, cachedSeq0_{0}, cachedSeqLen_{0}, cachedHistLen_{0};
    uint32_t cachedReadBasePos_{0}, cachedWriteBasePos_{0};
    uint64_t cachedStateSlot_{0}, cachedBufSlot_{0};
    bool cachedValid_{false}, cachedDoFlush_{false};
    bool qkCachedValid_{false};
    uint32_t qkCachedBatch_{0}, qkCachedKHead_{0};

    TEventID evtMte2V_[2]{}, evtVMte2_[2]{}, evtOutVMte3_{}, evtOutMte3V_{};
    TEventID evtStateVMte3_[2]{}, evtStateMte3Mte2_[2]{}, evtMetaMte2S_{}, evtMetaSMte2_{}, evtVS_{}, evtSV_{};
    bool inSlotPendingV_[2]{false, false}, inSlotPendingMte3_[2]{false, false}, outMte3Pending_{false};
};

} // namespace RecurrentGatedDeltaRuleFastRingNs

#endif // RECURRENT_GATED_DELTA_RULE_FAST_RING_ARCH22_H
