/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_FAST_RING_Q1_ARCH22_H
#define RECURRENT_GATED_DELTA_RULE_FAST_RING_Q1_ARCH22_H

#include <type_traits>
#include "kernel_operator.h"
#include "recurrent_gated_delta_rule_fast_ring_arch22.h"

namespace RecurrentGatedDeltaRuleFastRingNs {

using namespace AscendC;

constexpr uint32_t Q1_MAX_DRAFT = 1;
constexpr uint32_t Q1_DOT_ROW_CHUNK = 32;

struct RingQ1TaskDesc {
    uint32_t batchIdx;
    uint32_t headIdx;
    uint32_t kHeadIdx;
    uint32_t vTileIdx;
    uint32_t vStart;
    uint32_t curV;
    uint32_t alignCurV;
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

/**
 * Ultra-lean Q=1 (Normal Decode, uniform seqLen=1, seq0=batchIdx) FastRing kernel for DAV_2201:
 *   1. Compact Q=1 UB layout fits vStep=128 with double-buffered inBufNum=2 on BOTH FP32 and BF16
 *      (halving total tasks, per-task metadata/gating overhead, and MTE3 burst count).
 *   2. Per-batch vectorized beta-sigmoid & fused-gating precompute (1 load + 1 vector pass per batch
 *      instead of 64 single-element PipeBarrier chains per batch).
 *   3. Zero V_S stall in Non-Flush compute path (gHist read directly on Scalar via MTE2_S/S_MTE2).
 *   4. Double-buffered MTE3 output staging (2 x ~800B) for full MTE2 || PIPE_V || MTE3 overlap.
 *   5. Noinline cold/shared helpers keep hot loop strictly inside the 32 KB AIV L1 I-cache.
 */
template <typename StateType>
class RGDRFastRingQ1Arch22 {
public:
    static constexpr bool STATE_FP32 = std::is_same_v<StateType, float>;

    __aicore__ inline explicit RGDRFastRingQ1Arch22(const RecurrentGatedDeltaRuleFastRingTilingData *td) : td_(td)
    {
        B_ = td->b;
        T_ = td->t;
        NK_ = td->nk;
        realK_ = td->dk;
        NV_ = td->nv;
        realV_ = td->dv;
        headRatio_ = NV_ / NK_;
        LTotal_ = td->ringLen;
        L_ = LTotal_ / 2U;
        scale_ = td->scale;
        vStep_ = td->vStep;
        inBufNum_ = td->inBufNum;
        hasG_ = (td->hasG != 0U);
        useQkL2Norm_ = (td->useQkL2Norm != 0U);
        useBetaSigmoid_ = (td->useBetaSigmoid != 0U);
        hasFusedGating_ = (td->hasFusedGating != 0U);
        dtBiasFp32_ = (td->dtBiasFp32 != 0U);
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
        const uint32_t dotElems = MinU32(alignVStep_, Q1_DOT_ROW_CHUNK) * compactK;
        const uint32_t brcbElems = alignVStep_ * FP32_PER_BLOCK;
        const uint32_t histReduceElems = (L_ + Q1_MAX_DRAFT) * MinU32(alignVStep_, REPEAT_LEN);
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

        RingQ1TaskDesc curDesc = BuildTaskDesc(static_cast<uint32_t>(taskBegin));
        uint32_t curSlot = 0U;
        if (curDesc.valid) {
            PrefetchTask(curDesc, curSlot);
        }

        for (uint64_t tid = taskBegin; tid < taskEnd; ++tid) {
            RingQ1TaskDesc nextDesc{};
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
            } else {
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

        for (uint32_t ob = 0U; ob < 2U; ++ob) {
            if (outMte3Pending_[ob]) {
                WaitFlag<HardEvent::MTE3_V>(evtOutMte3V_[ob]);
                outMte3Pending_[ob] = false;
            }
        }
        for (uint32_t p = 0U; p < inBufNum_; ++p) {
            if (inSlotPendingMte3_[p]) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtStateMte3Mte2_[p]);
                inSlotPendingMte3_[p] = false;
            }
            if (inSlotPendingS_[p]) {
                WaitFlag<HardEvent::S_MTE2>(evtGHistSMte2_[p]);
                inSlotPendingS_[p] = false;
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

        stateIdxUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        bufIdxUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        writePosUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        isFlushUb_ = tmpBuf_.GetWithOffset<int32_t>(RING_META_CHUNK, offset);
        offset = AlignBytes(offset + RING_META_CHUNK * sizeof(int32_t));

        betaBatchUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
        offset = AlignBytes(offset + alignNv_ * sizeof(float));

        gBatchUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
        offset = AlignBytes(offset + alignNv_ * sizeof(float));

        betaBatchInUb_ = tmpBuf_.GetWithOffset<bfloat16_t>(alignNv_, offset);
        offset = AlignBytes(offset + alignNv_ * sizeof(bfloat16_t));

        aOrGBatchInUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
        offset = AlignBytes(offset + alignNv_ * sizeof(float));

        if (hasFusedGating_) {
            aLogUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
            offset = AlignBytes(offset + alignNv_ * sizeof(float));
            dtBiasUb_ = tmpBuf_.GetWithOffset<float>(alignNv_, offset);
            offset = AlignBytes(offset + alignNv_ * sizeof(float));
        }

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

        offset = AlignBank(offset, 256U);
        workMatUb_ = tmpBuf_.GetWithOffset<float>(workMatElems_, offset);
        offset += workMatElems_ * sizeof(float);

        offset = AlignBank(offset, 0U);
        reduceTmpUb_ = tmpBuf_.GetWithOffset<float>(Q1_DOT_ROW_CHUNK * FP32_PER_BLOCK, offset);
        offset += Q1_DOT_ROW_CHUNK * FP32_PER_BLOCK * sizeof(float);

        offset = AlignBytes(offset);
        wHistUb_ = tmpBuf_.GetWithOffset<float>(RING_GRAM_STRIDE, offset);
        offset += RING_GRAM_STRIDE * sizeof(float);

        const uint32_t maxAll = L_ + Q1_MAX_DRAFT;
        offset = AlignBank(offset, 256U);
        kAllUb_ = tmpBuf_.GetWithOffset<float>(maxAll * alignK_, offset);
        offset += maxAll * alignK_ * sizeof(float);

        offset = AlignBytes(offset);
        dAllUb_ = tmpBuf_.GetWithOffset<float>(maxAll * alignVStep_, offset);
        offset += maxAll * alignVStep_ * sizeof(float);

        offset = AlignBank(offset, 256U);
        qUb_ = tmpBuf_.GetWithOffset<float>(alignK_, offset);
        offset += alignK_ * sizeof(float);

        offset = AlignBytes(offset);
        outWorkUb_ = tmpBuf_.GetWithOffset<float>(alignVStep_, offset);
        offset += alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        projUb_ = tmpBuf_.GetWithOffset<float>(alignVStep_, offset);
        offset += alignVStep_ * sizeof(float);

        offset = AlignBytes(offset);
        gramKKUb_ = tmpBuf_.GetWithOffset<float>(RING_GRAM_STRIDE, offset);
        offset += RING_GRAM_STRIDE * sizeof(float);

        offset = AlignBytes(offset);
        gramKQUb_ = tmpBuf_.GetWithOffset<float>(RING_GRAM_STRIDE, offset);
        offset += RING_GRAM_STRIDE * sizeof(float);

        offset = AlignBytes(offset);
        const uint32_t vecTmpElems = MaxU32(alignK_, alignNv_);
        vecTmpUb_ = tmpBuf_.GetWithOffset<float>(vecTmpElems, offset);
        offset += vecTmpElems * sizeof(float);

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
            qInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(alignK_, offset);
            offset += alignK_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            kInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(alignK_, offset);
            offset += alignK_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            vInSlot_[p] = tmpBuf_.GetWithOffset<bfloat16_t>(alignVStep_, offset);
            offset += alignVStep_ * sizeof(bfloat16_t);
            offset = AlignBlock(offset);
        }

        for (uint32_t ob = 0U; ob < 2U; ++ob) {
            offset = AlignBlock(offset);
            outOutUb_[ob] = tmpBuf_.GetWithOffset<bfloat16_t>(alignVStep_, offset);
            offset += alignVStep_ * sizeof(bfloat16_t);

            offset = AlignBlock(offset);
            dCacheOutUb_[ob] = tmpBuf_.GetWithOffset<half>(alignVStep_, offset);
            offset += alignVStep_ * sizeof(half);

            offset = AlignBlock(offset);
            kCacheOutUb_[ob] = tmpBuf_.GetWithOffset<half>(alignK_, offset);
            offset += alignK_ * sizeof(half);

            offset = AlignBlock(offset);
            gCacheOutUb_[ob] = tmpBuf_.GetWithOffset<float>(FP32_PER_BLOCK, offset);
            offset += FP32_PER_BLOCK * sizeof(float);
        }
    }

    __aicore__ inline void InitEvents()
    {
        evtMte2V_[0] = EVENT_ID0;
        evtMte2V_[1] = EVENT_ID1;
        evtBatchMte2V_ = EVENT_ID2;

        evtVMte2_[0] = EVENT_ID0;
        evtVMte2_[1] = EVENT_ID1;

        evtOutVMte3_[0] = EVENT_ID0;
        evtOutVMte3_[1] = EVENT_ID1;
        evtStateVMte3_[0] = EVENT_ID2;
        evtStateVMte3_[1] = EVENT_ID3;

        evtOutMte3V_[0] = EVENT_ID0;
        evtOutMte3V_[1] = EVENT_ID1;

        evtStateMte3Mte2_[0] = EVENT_ID0;
        evtStateMte3Mte2_[1] = EVENT_ID1;

        evtMetaMte2S_ = EVENT_ID0;
        evtGHistMte2S_[0] = EVENT_ID1;
        evtGHistMte2S_[1] = EVENT_ID2;

        evtMetaSMte2_ = EVENT_ID0;
        evtBatchSMte2_ = EVENT_ID1;
        evtGHistSMte2_[0] = EVENT_ID2;
        evtGHistSMte2_[1] = EVENT_ID3;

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
            SetFlag<HardEvent::MTE2_V>(evtBatchMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evtBatchMte2V_);
        } else {
            LocalTensor<bfloat16_t> dtBiasTmp = vecTmpUb_.ReinterpretCast<bfloat16_t>();
            DataCopyExtParams dtParams{1, static_cast<uint32_t>(NV_ * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> dtPad{true, 0, static_cast<uint8_t>(alignNv_ - NV_), 0};
            DataCopyPad(dtBiasTmp, dtBiasBf16Gm_[0], dtParams, dtPad);
            SetFlag<HardEvent::MTE2_V>(evtBatchMte2V_);
            WaitFlag<HardEvent::MTE2_V>(evtBatchMte2V_);
            Cast(dtBiasUb_, dtBiasTmp, RoundMode::CAST_NONE, alignNv_);
            PipeBarrier<PIPE_V>();
        }
        Exp(aLogUb_, aLogUb_, alignNvFp32);
        PipeBarrier<PIPE_V>();
        Muls(aLogUb_, aLogUb_, -1.0f, alignNvFp32);
        PipeBarrier<PIPE_V>();
    }

    // Load and vector-compute beta[b, 0..NV-1] and g_decay[b, 0..NV-1] ONCE per batch (eliminates 63/64
    // scalar MTE2 loads and 63/64 single-element sigmoid/softplus PipeBarrier chains!).
    __aicore__ __attribute__((noinline)) void EnsureBatchGatingLoaded(uint32_t batchIdx)
    {
        if (gatingLoaded_ && gatingBatchIdx_ == batchIdx) {
            return;
        }
        if (gatingLoaded_) {
            SetFlag<HardEvent::S_MTE2>(evtBatchSMte2_);
            WaitFlag<HardEvent::S_MTE2>(evtBatchSMte2_);
            SetFlag<HardEvent::S_V>(evtSV_);
            WaitFlag<HardEvent::S_V>(evtSV_);
        }

        const uint64_t betaBase = static_cast<uint64_t>(batchIdx) * betaStride0_;
        DataCopyExtParams bf16P{1, static_cast<uint32_t>(NV_ * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> bf16Pad{true, 0, static_cast<uint8_t>(alignNv_ - NV_), 0};
        DataCopyPad(betaBatchInUb_, betaGm_[betaBase], bf16P, bf16Pad);

        if (hasFusedGating_) {
            const uint64_t aBase = static_cast<uint64_t>(batchIdx) * aStride0_;
            LocalTensor<bfloat16_t> aInBf16 = aOrGBatchInUb_.ReinterpretCast<bfloat16_t>();
            DataCopyPad(aInBf16, aGm_[aBase], bf16P, bf16Pad);
        } else if (hasG_) {
            const uint32_t alignNvFp32 = CeilU32(NV_, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            const uint64_t gBase = static_cast<uint64_t>(batchIdx) * NV_;
            DataCopyExtParams gP{1, static_cast<uint32_t>(NV_ * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> gPad{true, 0, static_cast<uint8_t>(alignNvFp32 - NV_), 0};
            DataCopyPad(aOrGBatchInUb_, gGm_[gBase], gP, gPad);
        }

        SetFlag<HardEvent::MTE2_V>(evtBatchMte2V_);
        WaitFlag<HardEvent::MTE2_V>(evtBatchMte2V_);

        Cast(betaBatchUb_, betaBatchInUb_, RoundMode::CAST_NONE, alignNv_);
        PipeBarrier<PIPE_V>();
        if (useBetaSigmoid_) {
            Muls(betaBatchUb_, betaBatchUb_, -1.0f, alignNv_);
            PipeBarrier<PIPE_V>();
            Exp(betaBatchUb_, betaBatchUb_, alignNv_);
            PipeBarrier<PIPE_V>();
            Adds(betaBatchUb_, betaBatchUb_, 1.0f, alignNv_);
            PipeBarrier<PIPE_V>();
            Reciprocal(betaBatchUb_, betaBatchUb_, alignNv_);
            PipeBarrier<PIPE_V>();
        }

        if (hasFusedGating_) {
            LocalTensor<bfloat16_t> aInBf16 = aOrGBatchInUb_.ReinterpretCast<bfloat16_t>();
            Cast(vecTmpUb_, aInBf16, RoundMode::CAST_NONE, alignNv_);
            PipeBarrier<PIPE_V>();
            Add(vecTmpUb_, vecTmpUb_, dtBiasUb_, alignNv_);
            PipeBarrier<PIPE_V>();
            Mins(gBatchUb_, vecTmpUb_, SOFTPLUS_THRESHOLD, alignNv_);
            PipeBarrier<PIPE_V>();
            Exp(gBatchUb_, gBatchUb_, alignNv_);
            PipeBarrier<PIPE_V>();
            Adds(gBatchUb_, gBatchUb_, 1.0f, alignNv_);
            PipeBarrier<PIPE_V>();
            Ln(gBatchUb_, gBatchUb_, alignNv_);
            PipeBarrier<PIPE_V>();
            Max(gBatchUb_, gBatchUb_, vecTmpUb_, alignNv_);
            PipeBarrier<PIPE_V>();
            Mul(gBatchUb_, gBatchUb_, aLogUb_, alignNv_);
            PipeBarrier<PIPE_V>();
            Exp(gBatchUb_, gBatchUb_, alignNv_);
        } else if (hasG_) {
            const uint32_t alignNvFp32 = CeilU32(NV_, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            Exp(gBatchUb_, aOrGBatchInUb_, alignNvFp32);
        } else {
            Duplicate<float>(gBatchUb_, 1.0f, alignNv_);
        }

        SetFlag<HardEvent::V_S>(evtVS_);
        WaitFlag<HardEvent::V_S>(evtVS_);
        gatingLoaded_ = true;
        gatingBatchIdx_ = batchIdx;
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

    __aicore__ __attribute__((noinline)) RingQ1TaskDesc BuildTaskDesc(uint32_t taskId)
    {
        RingQ1TaskDesc d{};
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
            d.valid = (sSlot > nullBlockId_) && (bSlot > nullBlockId_);
            d.stateSlot = d.valid ? static_cast<uint64_t>(sSlot) : 0ULL;
            d.bufSlot = d.valid ? static_cast<uint64_t>(bSlot) : 0ULL;
            d.doFlush = d.valid && ((flFlag != 0) || (pos + 1U > L_));
            const uint32_t writeBank = d.doFlush ? (1U - readBank) : readBank;
            d.readBasePos = readBank * L_;
            d.writeBasePos = writeBank * L_ + (d.doFlush ? 0U : pos);

            batchMetaCached_ = true;
            cachedBatchIdx_ = d.batchIdx;
            cachedHistLen_ = d.histLen;
            cachedValid_ = d.valid;
            cachedStateSlot_ = d.stateSlot;
            cachedBufSlot_ = d.bufSlot;
            cachedDoFlush_ = d.doFlush;
            cachedReadBasePos_ = d.readBasePos;
            cachedWriteBasePos_ = d.writeBasePos;
        }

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

    __aicore__ __attribute__((noinline)) void MatVecDot(const LocalTensor<float> &mat, const LocalTensor<float> &vec,
                                                        LocalTensor<float> dst, uint32_t rows)
    {
        const uint8_t kBlocks = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
        if (alignK_ < REPEAT_LEN) {
            for (uint32_t j = 0U; j < rows; j += Q1_DOT_ROW_CHUNK) {
                const uint8_t rep = static_cast<uint8_t>(MinU32(Q1_DOT_ROW_CHUNK, rows - j));
                Mul(workMatUb_, mat[j * alignK_], vec, alignK_, rep, {1, 1, 1, kBlocks, kBlocks, 0});
                PipeBarrier<PIPE_V>();
                WholeReduceSum(dst[j], workMatUb_, alignK_, rep, 1, 1, kBlocks);
                PipeBarrier<PIPE_V>();
            }
        } else {
            constexpr uint8_t compactRepStride = REPEAT_LEN / FP32_PER_BLOCK;
            for (uint32_t j = 0U; j < rows; j += Q1_DOT_ROW_CHUNK) {
                const uint32_t curRows = MinU32(Q1_DOT_ROW_CHUNK, rows - j);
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

    __aicore__ __attribute__((noinline)) void NormalizeSingleVecInPlace(LocalTensor<float> vec, float postScale)
    {
        Mul(vecTmpUb_, vec, vec, alignK_);
        PipeBarrier<PIPE_V>();
        if (alignK_ <= REPEAT_LEN) {
            WholeReduceSum(reduceTmpUb_, vecTmpUb_, alignK_, 1, 1, 1, 0);
        } else {
            for (uint32_t off = REPEAT_LEN; off < alignK_; off += REPEAT_LEN) {
                const uint32_t chunk = MinU32(REPEAT_LEN, alignK_ - off);
                Add(vecTmpUb_, vecTmpUb_, vecTmpUb_[off], chunk);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(reduceTmpUb_, vecTmpUb_, REPEAT_LEN, 1, 1, 1, 0);
        }
        PipeBarrier<PIPE_V>();
        Adds(reduceTmpUb_, reduceTmpUb_, L2NORM_EPS, 1U);
        PipeBarrier<PIPE_V>();
        Rsqrt(reduceTmpUb_, reduceTmpUb_, 1U);
        PipeBarrier<PIPE_V>();
        if (postScale != 1.0f) {
            Muls(reduceTmpUb_, reduceTmpUb_, postScale, 1U);
            PipeBarrier<PIPE_V>();
        }
        Brcb(vecTmpUb_, reduceTmpUb_, 1U, {1, FP32_PER_BLOCK});
        PipeBarrier<PIPE_V>();
        for (uint32_t off = 0U; off < alignK_; off += REPEAT_LEN) {
            const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - off);
            Mul(vec[off], vec[off], vecTmpUb_, mask, 1U, {1, 1, 0, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ __attribute__((noinline)) void DotSingleVec(const LocalTensor<float> &a, const LocalTensor<float> &b,
                                                           LocalTensor<float> dstScalar)
    {
        Mul(vecTmpUb_, a, b, alignK_);
        PipeBarrier<PIPE_V>();
        if (alignK_ <= REPEAT_LEN) {
            WholeReduceSum(dstScalar, vecTmpUb_, alignK_, 1, 1, 1, 0);
        } else {
            for (uint32_t off = REPEAT_LEN; off < alignK_; off += REPEAT_LEN) {
                const uint32_t chunk = MinU32(REPEAT_LEN, alignK_ - off);
                Add(vecTmpUb_, vecTmpUb_, vecTmpUb_[off], chunk);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(dstScalar, vecTmpUb_, REPEAT_LEN, 1, 1, 1, 0);
        }
        PipeBarrier<PIPE_V>();
    }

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

    __aicore__ __attribute__((noinline)) void FlushHistoryOntoState(LocalTensor<float> &workState, uint32_t slotIdx,
                                                                    uint32_t pos, uint32_t curV, uint32_t alignCurV)
    {
        float wFl[RING_MAX_HIST];
        wFl[pos - 1U] = 1.0f;
        for (int32_t h = static_cast<int32_t>(pos) - 2; h >= 0; --h) {
            wFl[h] = wFl[h + 1] * gHistInSlot_[slotIdx].GetValue(static_cast<uint32_t>(h) + 1U);
        }
        const float totalDecay = wFl[0] * gHistInSlot_[slotIdx].GetValue(0U);

        Muls(workState, workState, totalDecay, alignK_ * curV);
        for (uint32_t h = 0U; h < pos; ++h) {
            if (wFl[h] != 1.0f) {
                Muls(kAllUb_[h * alignK_], kAllUb_[h * alignK_], wFl[h], alignK_);
            }
        }
        PipeBarrier<PIPE_V>();

        const uint8_t brcbRepeats = static_cast<uint8_t>(CeilU32(curV, FP32_PER_BLOCK));
        const uint8_t dstRepStride = static_cast<uint8_t>(alignK_ / FP32_PER_BLOCK);
        for (uint32_t h = 0U; h < pos; ++h) {
            Brcb(workMatUb_, dAllUb_[h * alignCurV], brcbRepeats, {1, FP32_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0U; i < alignK_; i += REPEAT_LEN) {
                const uint64_t mask = MinU32(REPEAT_LEN, alignK_ - i);
                for (uint32_t j = 0U; j < curV; j += MAX_REPEAT_TIME) {
                    const uint8_t repeatTime = static_cast<uint8_t>(MinU32(MAX_REPEAT_TIME, curV - j));
                    MulAddDst(workState[j * alignK_ + i], kAllUb_[h * alignK_ + i], workMatUb_[j * FP32_PER_BLOCK],
                              mask, repeatTime, {1, 1, 0, dstRepStride, 0, 1});
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ __attribute__((noinline)) void PrefetchTask(const RingQ1TaskDesc &d, uint32_t slotIdx)
    {
        if (inSlotPendingMte3_[slotIdx]) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtStateMte3Mte2_[slotIdx]);
            inSlotPendingMte3_[slotIdx] = false;
        }
        if (inSlotPendingS_[slotIdx]) {
            WaitFlag<HardEvent::S_MTE2>(evtGHistSMte2_[slotIdx]);
            inSlotPendingS_[slotIdx] = false;
        }
        if (inSlotPendingV_[slotIdx]) {
            WaitFlag<HardEvent::V_MTE2>(evtVMte2_[slotIdx]);
            inSlotPendingV_[slotIdx] = false;
        }

        // 1. Load checkpoint S_0 (strictly 1S, full vStep=128 contiguous 64KB/32KB burst!)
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

        // 2. Load committed ring history from active read bank
        if (d.histLen > 0U) {
            const uint64_t gHistBase = (d.bufSlot * NV_ + d.headIdx) * LTotal_ + d.readBasePos;
            const uint32_t alignHistG = CeilU32(d.histLen, FP32_PER_BLOCK) * FP32_PER_BLOCK;
            DataCopyExtParams gHistP{1, static_cast<uint32_t>(d.histLen * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> gHistPad{true, 0, static_cast<uint8_t>(alignHistG - d.histLen), 0};
            DataCopyPad(gHistInSlot_[slotIdx], gCacheGm_[gHistBase], gHistP, gHistPad);
            SetFlag<HardEvent::MTE2_S>(evtGHistMte2S_[slotIdx]);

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
        }

        // 3. Load single token Q, K, V (beta & a/g are precomputed ONCE per batch!)
        if (!d.reuseQKAndGram) {
            const uint64_t qBase = static_cast<uint64_t>(d.batchIdx) * qStride0_ +
                                   static_cast<uint64_t>(d.kHeadIdx) * realK_;
            const uint64_t kBase = static_cast<uint64_t>(d.batchIdx) * kStride0_ +
                                   static_cast<uint64_t>(d.kHeadIdx) * realK_;
            DataCopyExtParams qkP{1, static_cast<uint32_t>(realK_ * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> qkPad{true, 0, static_cast<uint8_t>(alignK_ - realK_), 0};
            DataCopyPad(qInSlot_[slotIdx], queryGm_[qBase], qkP, qkPad);
            DataCopyPad(kInSlot_[slotIdx], keyGm_[kBase], qkP, qkPad);
        }

        const uint64_t vBase = static_cast<uint64_t>(d.batchIdx) * vStride0_ +
                               static_cast<uint64_t>(d.headIdx) * realV_ + d.vStart;
        DataCopyExtParams vP{1, static_cast<uint32_t>(d.curV * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> vPad{true, 0, static_cast<uint8_t>(d.alignCurV - d.curV), 0};
        DataCopyPad(vInSlot_[slotIdx], valueGm_[vBase], vP, vPad);

        SetFlag<HardEvent::MTE2_V>(evtMte2V_[slotIdx]);
    }

    __aicore__ inline void ComputeTask(const RingQ1TaskDesc &d, uint32_t slotIdx)
    {
        EnsureBatchGatingLoaded(d.batchIdx);
        WaitFlag<HardEvent::MTE2_V>(evtMte2V_[slotIdx]);

        const uint32_t pos = d.histLen;
        const float betaVal = betaBatchUb_.GetValue(d.headIdx);
        const float gCur = gBatchUb_.GetValue(d.headIdx);

        LocalTensor<float> workState = stateFp32WorkUb_;
        if constexpr (STATE_FP32) {
            workState = stateFp32InSlot_[slotIdx];
        } else {
            Cast(stateFp32WorkUb_, stateBf16InSlot_[slotIdx], RoundMode::CAST_NONE, alignK_ * d.curV);
            PipeBarrier<PIPE_V>();
        }

        if (pos > 0U) {
            Cast(dAllUb_, dHistInSlot_[slotIdx], RoundMode::CAST_NONE, pos * d.alignCurV);
            if (!d.reuseQKAndGram) {
                Cast(kAllUb_, kHistInSlot_[slotIdx], RoundMode::CAST_NONE, pos * alignK_);
            }
        }
        const uint32_t draftKBase = pos * alignK_;
        const uint32_t draftVBase = pos * d.alignCurV;
        if (!d.reuseQKAndGram) {
            Cast(qUb_, qInSlot_[slotIdx], RoundMode::CAST_NONE, alignK_);
            Cast(kAllUb_[draftKBase], kInSlot_[slotIdx], RoundMode::CAST_NONE, alignK_);
        }
        Cast(dAllUb_[draftVBase], vInSlot_[slotIdx], RoundMode::CAST_NONE, d.alignCurV);
        PipeBarrier<PIPE_V>();

        if (!d.reuseQKAndGram) {
            if (useQkL2Norm_) {
                NormalizeSingleVecInPlace(qUb_, scale_);
                NormalizeSingleVecInPlace(kAllUb_[draftKBase], 1.0f);
            } else {
                Muls(qUb_, qUb_, scale_, alignK_);
                PipeBarrier<PIPE_V>();
            }
        }

        // Compute Gram entries (on Flush or pos==0 only single <k_cur, q_cur> is needed!)
        if (d.doFlush || pos == 0U) {
            if (!d.reuseQKAndGram) {
                DotSingleVec(kAllUb_[draftKBase], qUb_, gramKQUb_);
            }
        } else if (!d.reuseQKAndGram) {
            MatVecDot(kAllUb_, kAllUb_[draftKBase], gramKKUb_, pos);
            MatVecDot(kAllUb_, qUb_, gramKQUb_, pos + 1U);
        }

        // Scalar reads gHist directly from MTE2 buffer (ZERO V_S pipeline drain!)
        float cumDecay = gCur;
        if (pos > 0U) {
            WaitFlag<HardEvent::MTE2_S>(evtGHistMte2S_[slotIdx]);
            if (d.doFlush) {
                FlushHistoryOntoState(workState, slotIdx, pos, d.curV, d.alignCurV);
            } else {
                float wHistInit[RING_MAX_HIST];
                wHistInit[pos - 1U] = gCur;
                for (int32_t h = static_cast<int32_t>(pos) - 2; h >= 0; --h) {
                    wHistInit[h] = wHistInit[h + 1] * gHistInSlot_[slotIdx].GetValue(static_cast<uint32_t>(h) + 1U);
                }
                cumDecay = wHistInit[0] * gHistInSlot_[slotIdx].GetValue(0U);
                for (uint32_t h = 0U; h < pos; ++h) {
                    wHistUb_.SetValue(h, wHistInit[h]);
                }
                wHistUb_.SetValue(pos, 1.0f);
                SetFlag<HardEvent::S_V>(evtSV_);
                WaitFlag<HardEvent::S_V>(evtSV_);
            }
            SetFlag<HardEvent::S_MTE2>(evtGHistSMte2_[slotIdx]);
            inSlotPendingS_[slotIdx] = true;
        }

        const uint32_t histCnt = d.doFlush ? 0U : pos;

        // 1) proj = cumDecay * (S_base @ k_cur) + sum_{j<histCnt} (wHist[j] * <k_j, k_cur>) * delta_j
        MatVecDot(workState, kAllUb_[draftKBase], projUb_, d.curV);
        if (cumDecay != 1.0f) {
            Muls(projUb_, projUb_, cumDecay, d.curV);
            PipeBarrier<PIPE_V>();
        }
        if (histCnt > 0U) {
            AccumHistoryRows(projUb_, dAllUb_, gramKKUb_, histCnt, d.curV, d.alignCurV);
        }

        // 2) delta = beta * (v - proj)
        Sub(dAllUb_[draftVBase], dAllUb_[draftVBase], projUb_, d.curV);
        PipeBarrier<PIPE_V>();
        Muls(dAllUb_[draftVBase], dAllUb_[draftVBase], betaVal, d.curV);
        PipeBarrier<PIPE_V>();

        // 3) out = cumDecay * (S_base @ q_cur) + history/self rank-1 correction
        MatVecDot(workState, qUb_, outWorkUb_, d.curV);
        if (cumDecay != 1.0f) {
            Muls(outWorkUb_, outWorkUb_, cumDecay, d.curV);
            PipeBarrier<PIPE_V>();
        }
        if (histCnt > 0U) {
            AccumHistoryRows(outWorkUb_, dAllUb_, gramKQUb_, histCnt + 1U, d.curV, d.alignCurV);
        } else {
            // Fast single-token self term: out += <k_cur, q_cur> * delta (zero V_S stall!)
            Brcb(reduceTmpUb_, gramKQUb_, 1U, {1, FP32_PER_BLOCK});
            PipeBarrier<PIPE_V>();
            for (uint32_t off = 0U; off < d.curV; off += REPEAT_LEN) {
                const uint64_t mask = MinU32(REPEAT_LEN, d.curV - off);
                Mul(vecTmpUb_[off], dAllUb_[draftVBase + off], reduceTmpUb_, mask, 1U, {1, 1, 0, 8, 8, 0});
            }
            PipeBarrier<PIPE_V>();
            Add(outWorkUb_, outWorkUb_, vecTmpUb_, d.curV);
            PipeBarrier<PIPE_V>();
        }

        // 4) Double-buffered MTE3 outputs (out + ring cache entries)
        const uint32_t ob = curOutBuf_;
        curOutBuf_ ^= 1U;
        if (outMte3Pending_[ob]) {
            WaitFlag<HardEvent::MTE3_V>(evtOutMte3V_[ob]);
            outMte3Pending_[ob] = false;
        }
        Cast(outOutUb_[ob], outWorkUb_, RoundMode::CAST_RINT, d.alignCurV);
        Cast(dCacheOutUb_[ob], dAllUb_[draftVBase], RoundMode::CAST_RINT, d.alignCurV);
        if (d.writeKCache) {
            Cast(kCacheOutUb_[ob], kAllUb_[draftKBase], RoundMode::CAST_RINT, alignK_);
        }
        if (d.writeGCache) {
            Duplicate<float>(gCacheOutUb_[ob], gCur, FP32_PER_BLOCK);
        }
        SetFlag<HardEvent::V_MTE3>(evtOutVMte3_[ob]);
        WaitFlag<HardEvent::V_MTE3>(evtOutVMte3_[ob]);

        const uint32_t ringWritePos = d.writeBasePos;
        const uint64_t outBase = (static_cast<uint64_t>(d.batchIdx) * NV_ + d.headIdx) * realV_ + d.vStart;
        DataCopyExtParams outP{1, static_cast<uint32_t>(d.curV * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(outGm_[outBase], outOutUb_[ob], outP);

        const uint64_t dDstBase = ((d.bufSlot * NV_ + d.headIdx) * LTotal_ + ringWritePos) * realV_ + d.vStart;
        DataCopyExtParams dDstP{1, static_cast<uint32_t>(d.curV * sizeof(half)), 0, 0, 0};
        DataCopyPad(dCacheOutGm_[dDstBase], dCacheOutUb_[ob], dDstP);

        if (d.writeKCache) {
            const uint64_t kDstBase = ((d.bufSlot * NK_ + d.kHeadIdx) * LTotal_ + ringWritePos) * realK_;
            DataCopyExtParams kDstP{1, static_cast<uint32_t>(realK_ * sizeof(half)), 0, 0, 0};
            DataCopyPad(kCacheOutGm_[kDstBase], kCacheOutUb_[ob], kDstP);
        }
        if (d.writeGCache) {
            const uint64_t gDstBase = (d.bufSlot * NV_ + d.headIdx) * LTotal_ + ringWritePos;
            DataCopyExtParams gDstP{1, sizeof(float), 0, 0, 0};
            DataCopyPad(gCacheOutGm_[gDstBase], gCacheOutUb_[ob], gDstP);
        }

        SetFlag<HardEvent::MTE3_V>(evtOutMte3V_[ob]);
        outMte3Pending_[ob] = true;

        // 5) Optional flushed 1S checkpoint writeback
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

    __aicore__ __attribute__((noinline)) void ZeroOutputsForTile(const RingQ1TaskDesc &d)
    {
        const uint32_t ob = curOutBuf_;
        curOutBuf_ ^= 1U;
        if (outMte3Pending_[ob]) {
            WaitFlag<HardEvent::MTE3_V>(evtOutMte3V_[ob]);
            outMte3Pending_[ob] = false;
        }
        Duplicate<bfloat16_t>(outOutUb_[ob], static_cast<bfloat16_t>(0.0f), d.alignCurV);
        SetFlag<HardEvent::V_MTE3>(evtOutVMte3_[ob]);
        WaitFlag<HardEvent::V_MTE3>(evtOutVMte3_[ob]);

        const uint64_t outBase = (static_cast<uint64_t>(d.batchIdx) * NV_ + d.headIdx) * realV_ + d.vStart;
        DataCopyExtParams outP{1, static_cast<uint32_t>(d.curV * sizeof(bfloat16_t)), 0, 0, 0};
        DataCopyPad(outGm_[outBase], outOutUb_[ob], outP);
        SetFlag<HardEvent::MTE3_V>(evtOutMte3V_[ob]);
        outMte3Pending_[ob] = true;
    }

private:
    const RecurrentGatedDeltaRuleFastRingTilingData *td_;
    TPipe *pipe_{nullptr};

    GlobalTensor<bfloat16_t> queryGm_, keyGm_, valueGm_, betaGm_, aGm_, dtBiasBf16Gm_, outGm_;
    GlobalTensor<StateType> stateGm_, stateOutGm_;
    GlobalTensor<half> dCacheGm_, dCacheOutGm_, kCacheGm_, kCacheOutGm_;
    GlobalTensor<float> gCacheGm_, gCacheOutGm_, gGm_, aLogGm_, dtBiasFp32Gm_;
    GlobalTensor<int32_t> stateIdxGm_, bufIdxGm_, writePosGm_, isFlushGm_;

    TBuf<TPosition::VECCALC> tmpBuf_;
    LocalTensor<int32_t> stateIdxUb_, bufIdxUb_, writePosUb_, isFlushUb_;
    LocalTensor<float> betaBatchUb_, gBatchUb_, aOrGBatchInUb_, aLogUb_, dtBiasUb_;
    LocalTensor<bfloat16_t> betaBatchInUb_;

    LocalTensor<float> stateFp32InSlot_[2];
    LocalTensor<bfloat16_t> stateBf16InSlot_[2];
    LocalTensor<float> stateFp32WorkUb_;
    LocalTensor<float> workMatUb_;
    LocalTensor<float> reduceTmpUb_;
    LocalTensor<float> wHistUb_;

    LocalTensor<float> kAllUb_, dAllUb_, qUb_, outWorkUb_, projUb_, gramKKUb_, gramKQUb_, vecTmpUb_;

    LocalTensor<half> kHistInSlot_[2], dHistInSlot_[2];
    LocalTensor<float> gHistInSlot_[2];
    LocalTensor<bfloat16_t> qInSlot_[2], kInSlot_[2], vInSlot_[2];

    LocalTensor<bfloat16_t> outOutUb_[2];
    LocalTensor<half> dCacheOutUb_[2], kCacheOutUb_[2];
    LocalTensor<float> gCacheOutUb_[2];

    uint32_t B_{0}, T_{0}, NK_{0}, realK_{0}, NV_{0}, realV_{0}, headRatio_{1}, L_{16}, LTotal_{32};
    uint32_t vStep_{128}, inBufNum_{2};
    uint32_t alignK_{0}, alignVStep_{0}, alignNv_{0}, alignL_{16}, numVTiles_{1}, workMatElems_{0};
    uint32_t blockIdx_{0}, blockDim_{1};
    int32_t nullBlockId_{-1};
    float scale_{1.0f};
    bool hasG_{false}, useQkL2Norm_{false}, useBetaSigmoid_{false}, hasFusedGating_{false}, dtBiasFp32_{false};

    uint64_t stateStride0_{0}, stateStride1_{0}, qStride0_{0}, kStride0_{0}, vStride0_{0}, betaStride0_{0}, aStride0_{0};

    bool metaLoaded_{false};
    uint32_t metaChunkStart_{0};
    bool gatingLoaded_{false};
    uint32_t gatingBatchIdx_{0};

    bool batchMetaCached_{false};
    uint32_t cachedBatchIdx_{0}, cachedHistLen_{0}, cachedReadBasePos_{0}, cachedWriteBasePos_{0};
    uint64_t cachedStateSlot_{0}, cachedBufSlot_{0};
    bool cachedValid_{false}, cachedDoFlush_{false};

    bool qkCachedValid_{false};
    uint32_t qkCachedBatch_{0}, qkCachedKHead_{0};

    uint32_t curOutBuf_{0};
    TEventID evtMte2V_[2]{}, evtBatchMte2V_{}, evtVMte2_[2]{};
    TEventID evtOutVMte3_[2]{}, evtStateVMte3_[2]{}, evtOutMte3V_[2]{}, evtStateMte3Mte2_[2]{};
    TEventID evtMetaMte2S_{}, evtGHistMte2S_[2]{}, evtMetaSMte2_{}, evtBatchSMte2_{}, evtGHistSMte2_[2]{};
    TEventID evtVS_{}, evtSV_{};
    bool inSlotPendingV_[2]{false, false}, inSlotPendingMte3_[2]{false, false}, inSlotPendingS_[2]{false, false};
    bool outMte3Pending_[2]{false, false};
};

} // namespace RecurrentGatedDeltaRuleFastRingNs

#endif // RECURRENT_GATED_DELTA_RULE_FAST_RING_Q1_ARCH22_H
