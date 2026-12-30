/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_ARCH35_REGBASE_H
#define FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_ARCH35_REGBASE_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#include "kernel_operator.h"

namespace FusedCurrentGatedDeltaRuleReplayssm {
namespace Arch35RegBase {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t kVlFp32 = 64U;
constexpr uint32_t kTile128 = 128U;
constexpr uint32_t kMaxChunk = 4U;

constexpr CastTrait kCastB16ToB32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr CastTrait kCastB32ToB16Rint = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// Cast prevU (FP16 -> FP32, scaled by suffix decay suf[s]) and optionally prevK (FP16 -> FP32) in one VF.
__aicore__ inline void CastPrevInputs128VF(const LocalTensor<float> &prevUOut, const LocalTensor<float> &prevKOut,
                                           const LocalTensor<half> &prevUIn, const LocalTensor<half> &prevKIn,
                                           const float suf[kMaxChunk], uint32_t prevAcc, uint32_t curV,
                                           uint32_t alignCurV, bool loadPrevK)
{
    __local_mem__ float *uOutAddr = (__local_mem__ float *)prevUOut.GetPhyAddr();
    __local_mem__ half *uInAddr = (__local_mem__ half *)prevUIn.GetPhyAddr();
    __local_mem__ float *kOutAddr = (__local_mem__ float *)prevKOut.GetPhyAddr();
    __local_mem__ half *kInAddr = (__local_mem__ half *)prevKIn.GetPhyAddr();
    const uint16_t prevAcc16 = static_cast<uint16_t>(prevAcc);
    const uint16_t vSegs16 = static_cast<uint16_t>((curV + kVlFp32 - 1U) / kVlFp32);
    const float suf0 = suf[0];
    const float suf1 = (prevAcc >= 2U) ? suf[1] : 1.0f;
    const float suf2 = (prevAcc >= 3U) ? suf[2] : 1.0f;
    const float suf3 = (prevAcc >= 4U) ? suf[3] : 1.0f;

    __VEC_SCOPE__
    {
        RegTensor<half> in16;
        RegTensor<float> val32;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();

        uint32_t rem0 = curV;
        for (uint16_t seg = 0; seg < vSegs16; ++seg) {
            MaskReg m = UpdateMask<float>(rem0);
            const uint32_t off = static_cast<uint32_t>(seg) * kVlFp32;
            DataCopy<half, LoadDist::DIST_UNPACK_B16>(in16, uInAddr + off);
            Cast<float, half, kCastB16ToB32>(val32, in16, m);
            Muls(val32, val32, suf0, m);
            DataCopy<float, StoreDist::DIST_NORM>(uOutAddr + off, val32, m);
        }
        if (prevAcc >= 2U) {
            uint32_t rem1 = curV;
            for (uint16_t seg = 0; seg < vSegs16; ++seg) {
                MaskReg m = UpdateMask<float>(rem1);
                const uint32_t off = alignCurV + static_cast<uint32_t>(seg) * kVlFp32;
                DataCopy<half, LoadDist::DIST_UNPACK_B16>(in16, uInAddr + off);
                Cast<float, half, kCastB16ToB32>(val32, in16, m);
                Muls(val32, val32, suf1, m);
                DataCopy<float, StoreDist::DIST_NORM>(uOutAddr + off, val32, m);
            }
        }
        if (prevAcc >= 3U) {
            uint32_t rem2 = curV;
            for (uint16_t seg = 0; seg < vSegs16; ++seg) {
                MaskReg m = UpdateMask<float>(rem2);
                const uint32_t off = 2U * alignCurV + static_cast<uint32_t>(seg) * kVlFp32;
                DataCopy<half, LoadDist::DIST_UNPACK_B16>(in16, uInAddr + off);
                Cast<float, half, kCastB16ToB32>(val32, in16, m);
                Muls(val32, val32, suf2, m);
                DataCopy<float, StoreDist::DIST_NORM>(uOutAddr + off, val32, m);
            }
        }
        if (prevAcc >= 4U) {
            uint32_t rem3 = curV;
            for (uint16_t seg = 0; seg < vSegs16; ++seg) {
                MaskReg m = UpdateMask<float>(rem3);
                const uint32_t off = 3U * alignCurV + static_cast<uint32_t>(seg) * kVlFp32;
                DataCopy<half, LoadDist::DIST_UNPACK_B16>(in16, uInAddr + off);
                Cast<float, half, kCastB16ToB32>(val32, in16, m);
                Muls(val32, val32, suf3, m);
                DataCopy<float, StoreDist::DIST_NORM>(uOutAddr + off, val32, m);
            }
        }
        if (loadPrevK) {
            for (uint16_t s = 0; s < prevAcc16; ++s) {
                const uint32_t off = static_cast<uint32_t>(s) * kTile128;
                DataCopy<half, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + off);
                Cast<float, half, kCastB16ToB32>(val32, in16, full);
                DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + off, val32, full);

                DataCopy<half, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + off + kVlFp32);
                Cast<float, half, kCastB16ToB32>(val32, in16, full);
                DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + off + kVlFp32, val32, full);
            }
        }
    }
}

template <bool STATE_FP32, uint32_t PREV_ACC>
__aicore__ __attribute__((noinline)) void FusedPrevCommit128OddTail(const LocalTensor<float> &stateFp32,
                                                                    const LocalTensor<bfloat16_t> &stateIo,
                                                                    const LocalTensor<float> &prevU32,
                                                                    const LocalTensor<float> &prevK32, float alphaTotal,
                                                                    uint32_t tailRow, uint32_t alignCurV)
{
    __local_mem__ float *sFp32Addr = (__local_mem__ float *)stateFp32.GetPhyAddr();
    __local_mem__ bfloat16_t *sIoAddr = (__local_mem__ bfloat16_t *)stateIo.GetPhyAddr();
    __local_mem__ float *uAddr = (__local_mem__ float *)prevU32.GetPhyAddr();
    __local_mem__ float *kAddr = (__local_mem__ float *)prevK32.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> pk0, pk1, s0, s1, uReg;
        RegTensor<bfloat16_t> io0, io1;
        const uint32_t rowOff = tailRow * kTile128;
        if constexpr (STATE_FP32) {
            DataCopy<float, LoadDist::DIST_NORM>(s0, sFp32Addr + rowOff);
            DataCopy<float, LoadDist::DIST_NORM>(s1, sFp32Addr + rowOff + kVlFp32);
        } else {
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + rowOff);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + rowOff + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(s0, io0, full);
            Cast<float, bfloat16_t, kCastB16ToB32>(s1, io1, full);
        }
        Muls(s0, s0, alphaTotal, full);
        Muls(s1, s1, alphaTotal, full);
        DataCopy<float, LoadDist::DIST_NORM>(pk0, kAddr);
        DataCopy<float, LoadDist::DIST_NORM>(pk1, kAddr + kVlFp32);
        DataCopy<float, LoadDist::DIST_BRC_B32>(uReg, uAddr + tailRow);
        MulAddDst(s0, uReg, pk0, full);
        MulAddDst(s1, uReg, pk1, full);
        if constexpr (PREV_ACC >= 2U) {
            DataCopy<float, LoadDist::DIST_NORM>(pk0, kAddr + kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(pk1, kAddr + kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_BRC_B32>(uReg, uAddr + alignCurV + tailRow);
            MulAddDst(s0, uReg, pk0, full);
            MulAddDst(s1, uReg, pk1, full);
        }
        if constexpr (PREV_ACC >= 3U) {
            DataCopy<float, LoadDist::DIST_NORM>(pk0, kAddr + 2U * kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(pk1, kAddr + 2U * kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_BRC_B32>(uReg, uAddr + 2U * alignCurV + tailRow);
            MulAddDst(s0, uReg, pk0, full);
            MulAddDst(s1, uReg, pk1, full);
        }
        if constexpr (PREV_ACC >= 4U) {
            DataCopy<float, LoadDist::DIST_NORM>(pk0, kAddr + 3U * kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(pk1, kAddr + 3U * kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_BRC_B32>(uReg, uAddr + 3U * alignCurV + tailRow);
            MulAddDst(s0, uReg, pk0, full);
            MulAddDst(s1, uReg, pk1, full);
        }
        DataCopy<float, StoreDist::DIST_NORM>(sFp32Addr + rowOff, s0, full);
        DataCopy<float, StoreDist::DIST_NORM>(sFp32Addr + rowOff + kVlFp32, s1, full);
        if constexpr (!STATE_FP32) {
            Cast<bfloat16_t, float, kCastB32ToB16Rint>(io0, s0, full);
            Cast<bfloat16_t, float, kCastB32ToB16Rint>(io1, s1, full);
            DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(sIoAddr + rowOff, io0, full);
            DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(sIoAddr + rowOff + kVlFp32, io1, full);
        }
    }
}

// Compile-time specialized single-pass Phase 1 state commit:
// S_eff = alphaTotal * S + sum_{s=0}^{PREV_ACC-1} u_s * k_s^T.
// Zero runtime branches inside the __VEC_SCOPE__ row loop (preserves DAV_3510 Hardware Loop & 2-row ILP).
template <bool STATE_FP32, uint32_t PREV_ACC>
__aicore__ inline void FusedPrevCommit128Body(const LocalTensor<float> &stateFp32,
                                              const LocalTensor<bfloat16_t> &stateIo,
                                              const LocalTensor<float> &prevU32, const LocalTensor<float> &prevK32,
                                              float alphaTotal, uint32_t curV, uint32_t alignCurV)
{
    __local_mem__ float *sFp32Addr = (__local_mem__ float *)stateFp32.GetPhyAddr();
    __local_mem__ bfloat16_t *sIoAddr = (__local_mem__ bfloat16_t *)stateIo.GetPhyAddr();
    __local_mem__ float *uAddr = (__local_mem__ float *)prevU32.GetPhyAddr();
    __local_mem__ float *kAddr = (__local_mem__ float *)prevK32.GetPhyAddr();
    const uint16_t pairs16 = static_cast<uint16_t>(curV >> 1);

    __VEC_SCOPE__
    {
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> pk0_0, pk1_0, pk0_1, pk1_1, pk0_2, pk1_2, pk0_3, pk1_3;
        DataCopy<float, LoadDist::DIST_NORM>(pk0_0, kAddr);
        DataCopy<float, LoadDist::DIST_NORM>(pk1_0, kAddr + kVlFp32);
        if constexpr (PREV_ACC >= 2U) {
            DataCopy<float, LoadDist::DIST_NORM>(pk0_1, kAddr + kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(pk1_1, kAddr + kTile128 + kVlFp32);
        }
        if constexpr (PREV_ACC >= 3U) {
            DataCopy<float, LoadDist::DIST_NORM>(pk0_2, kAddr + 2U * kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(pk1_2, kAddr + 2U * kTile128 + kVlFp32);
        }
        if constexpr (PREV_ACC >= 4U) {
            DataCopy<float, LoadDist::DIST_NORM>(pk0_3, kAddr + 3U * kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(pk1_3, kAddr + 3U * kTile128 + kVlFp32);
        }

        RegTensor<float> s0a, s1a, s0b, s1b;
        RegTensor<float> u0a, u1a, u2a, u3a, u0b, u1b, u2b, u3b;
        RegTensor<bfloat16_t> io0a, io1a, io0b, io1b;
        for (uint16_t pair = 0; pair < pairs16; ++pair) {
            const uint32_t rA = static_cast<uint32_t>(pair) * 2U;
            const uint32_t rB = rA + 1U;
            const uint32_t offA = rA * kTile128;
            const uint32_t offB = rB * kTile128;

            if constexpr (STATE_FP32) {
                DataCopy<float, LoadDist::DIST_NORM>(s0a, sFp32Addr + offA);
                DataCopy<float, LoadDist::DIST_NORM>(s1a, sFp32Addr + offA + kVlFp32);
                DataCopy<float, LoadDist::DIST_NORM>(s0b, sFp32Addr + offB);
                DataCopy<float, LoadDist::DIST_NORM>(s1b, sFp32Addr + offB + kVlFp32);
            } else {
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0a, sIoAddr + offA);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1a, sIoAddr + offA + kVlFp32);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0b, sIoAddr + offB);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1b, sIoAddr + offB + kVlFp32);
                Cast<float, bfloat16_t, kCastB16ToB32>(s0a, io0a, full);
                Cast<float, bfloat16_t, kCastB16ToB32>(s1a, io1a, full);
                Cast<float, bfloat16_t, kCastB16ToB32>(s0b, io0b, full);
                Cast<float, bfloat16_t, kCastB16ToB32>(s1b, io1b, full);
            }

            DataCopy<float, LoadDist::DIST_BRC_B32>(u0a, uAddr + rA);
            DataCopy<float, LoadDist::DIST_BRC_B32>(u0b, uAddr + rB);
            if constexpr (PREV_ACC >= 2U) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(u1a, uAddr + alignCurV + rA);
                DataCopy<float, LoadDist::DIST_BRC_B32>(u1b, uAddr + alignCurV + rB);
            }

            Muls(s0a, s0a, alphaTotal, full);
            Muls(s1a, s1a, alphaTotal, full);
            Muls(s0b, s0b, alphaTotal, full);
            Muls(s1b, s1b, alphaTotal, full);

            if constexpr (PREV_ACC >= 3U) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(u2a, uAddr + 2U * alignCurV + rA);
                DataCopy<float, LoadDist::DIST_BRC_B32>(u2b, uAddr + 2U * alignCurV + rB);
            }
            if constexpr (PREV_ACC >= 4U) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(u3a, uAddr + 3U * alignCurV + rA);
                DataCopy<float, LoadDist::DIST_BRC_B32>(u3b, uAddr + 3U * alignCurV + rB);
            }

            MulAddDst(s0a, u0a, pk0_0, full);
            MulAddDst(s1a, u0a, pk1_0, full);
            MulAddDst(s0b, u0b, pk0_0, full);
            MulAddDst(s1b, u0b, pk1_0, full);

            if constexpr (PREV_ACC >= 2U) {
                MulAddDst(s0a, u1a, pk0_1, full);
                MulAddDst(s1a, u1a, pk1_1, full);
                MulAddDst(s0b, u1b, pk0_1, full);
                MulAddDst(s1b, u1b, pk1_1, full);
            }
            if constexpr (PREV_ACC >= 3U) {
                MulAddDst(s0a, u2a, pk0_2, full);
                MulAddDst(s1a, u2a, pk1_2, full);
                MulAddDst(s0b, u2b, pk0_2, full);
                MulAddDst(s1b, u2b, pk1_2, full);
            }
            if constexpr (PREV_ACC >= 4U) {
                MulAddDst(s0a, u3a, pk0_3, full);
                MulAddDst(s1a, u3a, pk1_3, full);
                MulAddDst(s0b, u3b, pk0_3, full);
                MulAddDst(s1b, u3b, pk1_3, full);
            }

            DataCopy<float, StoreDist::DIST_NORM>(sFp32Addr + offA, s0a, full);
            DataCopy<float, StoreDist::DIST_NORM>(sFp32Addr + offA + kVlFp32, s1a, full);
            DataCopy<float, StoreDist::DIST_NORM>(sFp32Addr + offB, s0b, full);
            DataCopy<float, StoreDist::DIST_NORM>(sFp32Addr + offB + kVlFp32, s1b, full);
            if constexpr (!STATE_FP32) {
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(io0a, s0a, full);
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(io1a, s1a, full);
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(io0b, s0b, full);
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(io1b, s1b, full);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(sIoAddr + offA, io0a, full);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(sIoAddr + offA + kVlFp32, io1a, full);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(sIoAddr + offB, io0b, full);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(sIoAddr + offB + kVlFp32, io1b, full);
            }
        }
    }

    if ((curV & 1U) != 0U) {
        FusedPrevCommit128OddTail<STATE_FP32, PREV_ACC>(stateFp32, stateIo, prevU32, prevK32, alphaTotal, curV - 1U,
                                                        alignCurV);
    }
}

template <bool STATE_FP32, uint32_t PREV_ACC>
__aicore__ __attribute__((noinline)) void FusedPrevCommit128Cold(const LocalTensor<float> &stateFp32,
                                                                 const LocalTensor<bfloat16_t> &stateIo,
                                                                 const LocalTensor<float> &prevU32,
                                                                 const LocalTensor<float> &prevK32, float alphaTotal,
                                                                 uint32_t curV, uint32_t alignCurV)
{
    FusedPrevCommit128Body<STATE_FP32, PREV_ACC>(stateFp32, stateIo, prevU32, prevK32, alphaTotal, curV, alignCurV);
}

template <bool STATE_FP32>
__aicore__ inline void FusedPrevCommit128VF(const LocalTensor<float> &stateFp32,
                                            const LocalTensor<bfloat16_t> &stateIo,
                                            const LocalTensor<float> &prevU32, const LocalTensor<float> &prevK32,
                                            float alphaTotal, uint32_t prevAcc, uint32_t curV, uint32_t alignCurV)
{
    if (prevAcc == 4U) {
        FusedPrevCommit128Body<STATE_FP32, 4U>(stateFp32, stateIo, prevU32, prevK32, alphaTotal, curV, alignCurV);
    } else if (prevAcc == 2U) {
        FusedPrevCommit128Cold<STATE_FP32, 2U>(stateFp32, stateIo, prevU32, prevK32, alphaTotal, curV, alignCurV);
    } else if (prevAcc == 1U) {
        FusedPrevCommit128Cold<STATE_FP32, 1U>(stateFp32, stateIo, prevU32, prevK32, alphaTotal, curV, alignCurV);
    } else {
        FusedPrevCommit128Cold<STATE_FP32, 3U>(stateFp32, stateIo, prevU32, prevK32, alphaTotal, curV, alignCurV);
    }
}

// Single-VF preprocessing for V (BF16->FP32), beta (sigmoid), and gate a (exp(negA * softplus(a + dtBias))).
__aicore__ inline void PreprocessBetaGateV128VF(const LocalTensor<float> &vOut, const LocalTensor<float> &betaOut,
                                                const LocalTensor<float> &aOut, const LocalTensor<bfloat16_t> &vIn,
                                                const LocalTensor<bfloat16_t> &betaIn,
                                                const LocalTensor<bfloat16_t> &aIn, float negA, float dtBias,
                                                uint32_t curTok, uint32_t curV, uint32_t alignCurV)
{
    __local_mem__ float *vOutAddr = (__local_mem__ float *)vOut.GetPhyAddr();
    __local_mem__ bfloat16_t *vInAddr = (__local_mem__ bfloat16_t *)vIn.GetPhyAddr();
    __local_mem__ float *betaOutAddr = (__local_mem__ float *)betaOut.GetPhyAddr();
    __local_mem__ bfloat16_t *betaInAddr = (__local_mem__ bfloat16_t *)betaIn.GetPhyAddr();
    __local_mem__ float *aOutAddr = (__local_mem__ float *)aOut.GetPhyAddr();
    __local_mem__ bfloat16_t *aInAddr = (__local_mem__ bfloat16_t *)aIn.GetPhyAddr();
    const uint16_t curTok16 = static_cast<uint16_t>(curTok);
    const uint16_t vSegs16 = static_cast<uint16_t>((curV + kVlFp32 - 1U) / kVlFp32);
    const uint32_t elem16 = curTok * 16U;

    __VEC_SCOPE__
    {
        RegTensor<bfloat16_t> in16;
        RegTensor<float> val32, tmp32, one32;
        uint32_t remBA = elem16;
        MaskReg mBA = UpdateMask<float>(remBA);
        Duplicate(one32, 1.0f, mBA);

        // Beta: 1 / (1 + exp(-max(beta, -80)))
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, betaInAddr);
        Cast<float, bfloat16_t, kCastB16ToB32>(val32, in16, mBA);
        Maxs(val32, val32, -80.0f, mBA);
        Muls(val32, val32, -1.0f, mBA);
        Exp(val32, val32, mBA);
        Adds(val32, val32, 1.0f, mBA);
        Div(val32, one32, val32, mBA);
        DataCopy<float, StoreDist::DIST_NORM>(betaOutAddr, val32, mBA);

        // Gate: exp(negA * (max(x, 0) + ln(1 + exp(-|x|)))) where x = a + dtBias
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, aInAddr);
        Cast<float, bfloat16_t, kCastB16ToB32>(val32, in16, mBA);
        Adds(val32, val32, dtBias, mBA);
        Abs(tmp32, val32, mBA);
        Maxs(val32, val32, 0.0f, mBA);
        Muls(tmp32, tmp32, -1.0f, mBA);
        Exp(tmp32, tmp32, mBA);
        Adds(tmp32, tmp32, 1.0f, mBA);
        Ln(tmp32, tmp32, mBA);
        Add(val32, val32, tmp32, mBA);
        Muls(val32, val32, negA, mBA);
        Exp(val32, val32, mBA);
        DataCopy<float, StoreDist::DIST_NORM>(aOutAddr, val32, mBA);

        // Value BF16 -> FP32
        for (uint16_t t = 0; t < curTok16; ++t) {
            uint32_t remV = curV;
            const uint32_t base = static_cast<uint32_t>(t) * alignCurV;
            for (uint16_t seg = 0; seg < vSegs16; ++seg) {
                MaskReg mV = UpdateMask<float>(remV);
                const uint32_t off = base + static_cast<uint32_t>(seg) * kVlFp32;
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, vInAddr + off);
                Cast<float, bfloat16_t, kCastB16ToB32>(val32, in16, mV);
                DataCopy<float, StoreDist::DIST_NORM>(vOutAddr + off, val32, mV);
            }
        }
    }
}

// Q/K BF16->FP32 + L2Norm (q scaled by scale) + ALL K@K^T & K@Q^T Gram dots in ONE single VF
// with ZERO PipeBarrier and ZERO UB re-load of q/k (holds k_0..3 in 8 vector regs, peak 16 <= 32 regs).
__aicore__ inline void PreprocessQKAndGram128VF(const LocalTensor<float> &qOut, const LocalTensor<float> &kOut,
                                                const LocalTensor<float> &kkDotOut, const LocalTensor<float> &kqDotOut,
                                                const LocalTensor<bfloat16_t> &qIn, const LocalTensor<bfloat16_t> &kIn,
                                                float scale, uint32_t curTok)
{
    __local_mem__ float *qOutAddr = (__local_mem__ float *)qOut.GetPhyAddr();
    __local_mem__ float *kOutAddr = (__local_mem__ float *)kOut.GetPhyAddr();
    __local_mem__ bfloat16_t *qInAddr = (__local_mem__ bfloat16_t *)qIn.GetPhyAddr();
    __local_mem__ bfloat16_t *kInAddr = (__local_mem__ bfloat16_t *)kIn.GetPhyAddr();
    __local_mem__ float *kkAddr = (__local_mem__ float *)kkDotOut.GetPhyAddr();
    __local_mem__ float *kqAddr = (__local_mem__ float *)kqDotOut.GetPhyAddr();

    __VEC_SCOPE__
    {
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        uint32_t oneCnt = 1U;
        MaskReg lane0 = UpdateMask<float>(oneCnt);
        RegTensor<bfloat16_t> in16;
        RegTensor<float> p0, p1, sum0, one, scaleReg;
        RegTensor<float> q0, q1;
        RegTensor<float> k0_0, k1_0, k0_1, k1_1, k0_2, k1_2, k0_3, k1_3;
        Duplicate(one, 1.0f, full);
        Duplicate(scaleReg, scale, full);

        // t = 0
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr);
        Cast<float, bfloat16_t, kCastB16ToB32>(q0, in16, full);
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + kVlFp32);
        Cast<float, bfloat16_t, kCastB16ToB32>(q1, in16, full);
        Mul(p0, q0, q0, full);
        MulAddDst(p0, q1, q1, full);
        ReduceSum(sum0, p0, full);
        Adds(sum0, sum0, 1e-6f, lane0);
        Sqrt(sum0, sum0, lane0);
        Duplicate(p1, sum0, full);
        Div(p1, scaleReg, p1, full);
        Mul(q0, q0, p1, full);
        Mul(q1, q1, p1, full);
        DataCopy<float, StoreDist::DIST_NORM>(qOutAddr, q0, full);
        DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + kVlFp32, q1, full);

        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr);
        Cast<float, bfloat16_t, kCastB16ToB32>(k0_0, in16, full);
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + kVlFp32);
        Cast<float, bfloat16_t, kCastB16ToB32>(k1_0, in16, full);
        Mul(p0, k0_0, k0_0, full);
        MulAddDst(p0, k1_0, k1_0, full);
        ReduceSum(sum0, p0, full);
        Adds(sum0, sum0, 1e-6f, lane0);
        Sqrt(sum0, sum0, lane0);
        Duplicate(p1, sum0, full);
        Div(p1, one, p1, full);
        Mul(k0_0, k0_0, p1, full);
        Mul(k1_0, k1_0, p1, full);
        DataCopy<float, StoreDist::DIST_NORM>(kOutAddr, k0_0, full);
        DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + kVlFp32, k1_0, full);

        Mul(p0, k0_0, q0, full);
        MulAddDst(p0, k1_0, q1, full);
        ReduceSum(sum0, p0, full);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr, sum0, full);

        if (curTok >= 2U) {
            constexpr uint32_t o1 = kTile128;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + o1);
            Cast<float, bfloat16_t, kCastB16ToB32>(q0, in16, full);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + o1 + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(q1, in16, full);
            Mul(p0, q0, q0, full);
            MulAddDst(p0, q1, q1, full);
            ReduceSum(sum0, p0, full);
            Adds(sum0, sum0, 1e-6f, lane0);
            Sqrt(sum0, sum0, lane0);
            Duplicate(p1, sum0, full);
            Div(p1, scaleReg, p1, full);
            Mul(q0, q0, p1, full);
            Mul(q1, q1, p1, full);
            DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + o1, q0, full);
            DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + o1 + kVlFp32, q1, full);

            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + o1);
            Cast<float, bfloat16_t, kCastB16ToB32>(k0_1, in16, full);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + o1 + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(k1_1, in16, full);
            Mul(p0, k0_1, k0_1, full);
            MulAddDst(p0, k1_1, k1_1, full);
            ReduceSum(sum0, p0, full);
            Adds(sum0, sum0, 1e-6f, lane0);
            Sqrt(sum0, sum0, lane0);
            Duplicate(p1, sum0, full);
            Div(p1, one, p1, full);
            Mul(k0_1, k0_1, p1, full);
            Mul(k1_1, k1_1, p1, full);
            DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + o1, k0_1, full);
            DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + o1 + kVlFp32, k1_1, full);

            Mul(p0, k0_0, q0, full);
            MulAddDst(p0, k1_0, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 8U, sum0, full);
            Mul(p0, k0_1, q0, full);
            MulAddDst(p0, k1_1, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 9U, sum0, full);
            Mul(p0, k0_0, k0_1, full);
            MulAddDst(p0, k1_0, k1_1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kkAddr + 8U, sum0, full);
        }

        if (curTok >= 3U) {
            constexpr uint32_t o2 = 2U * kTile128;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + o2);
            Cast<float, bfloat16_t, kCastB16ToB32>(q0, in16, full);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + o2 + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(q1, in16, full);
            Mul(p0, q0, q0, full);
            MulAddDst(p0, q1, q1, full);
            ReduceSum(sum0, p0, full);
            Adds(sum0, sum0, 1e-6f, lane0);
            Sqrt(sum0, sum0, lane0);
            Duplicate(p1, sum0, full);
            Div(p1, scaleReg, p1, full);
            Mul(q0, q0, p1, full);
            Mul(q1, q1, p1, full);
            DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + o2, q0, full);
            DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + o2 + kVlFp32, q1, full);

            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + o2);
            Cast<float, bfloat16_t, kCastB16ToB32>(k0_2, in16, full);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + o2 + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(k1_2, in16, full);
            Mul(p0, k0_2, k0_2, full);
            MulAddDst(p0, k1_2, k1_2, full);
            ReduceSum(sum0, p0, full);
            Adds(sum0, sum0, 1e-6f, lane0);
            Sqrt(sum0, sum0, lane0);
            Duplicate(p1, sum0, full);
            Div(p1, one, p1, full);
            Mul(k0_2, k0_2, p1, full);
            Mul(k1_2, k1_2, p1, full);
            DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + o2, k0_2, full);
            DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + o2 + kVlFp32, k1_2, full);

            Mul(p0, k0_0, q0, full);
            MulAddDst(p0, k1_0, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 16U, sum0, full);
            Mul(p0, k0_1, q0, full);
            MulAddDst(p0, k1_1, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 17U, sum0, full);
            Mul(p0, k0_2, q0, full);
            MulAddDst(p0, k1_2, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 18U, sum0, full);

            Mul(p0, k0_0, k0_2, full);
            MulAddDst(p0, k1_0, k1_2, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kkAddr + 16U, sum0, full);
            Mul(p0, k0_1, k0_2, full);
            MulAddDst(p0, k1_1, k1_2, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kkAddr + 17U, sum0, full);
        }

        if (curTok >= 4U) {
            constexpr uint32_t o3 = 3U * kTile128;
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + o3);
            Cast<float, bfloat16_t, kCastB16ToB32>(q0, in16, full);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, qInAddr + o3 + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(q1, in16, full);
            Mul(p0, q0, q0, full);
            MulAddDst(p0, q1, q1, full);
            ReduceSum(sum0, p0, full);
            Adds(sum0, sum0, 1e-6f, lane0);
            Sqrt(sum0, sum0, lane0);
            Duplicate(p1, sum0, full);
            Div(p1, scaleReg, p1, full);
            Mul(q0, q0, p1, full);
            Mul(q1, q1, p1, full);
            DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + o3, q0, full);
            DataCopy<float, StoreDist::DIST_NORM>(qOutAddr + o3 + kVlFp32, q1, full);

            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + o3);
            Cast<float, bfloat16_t, kCastB16ToB32>(k0_3, in16, full);
            DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(in16, kInAddr + o3 + kVlFp32);
            Cast<float, bfloat16_t, kCastB16ToB32>(k1_3, in16, full);
            Mul(p0, k0_3, k0_3, full);
            MulAddDst(p0, k1_3, k1_3, full);
            ReduceSum(sum0, p0, full);
            Adds(sum0, sum0, 1e-6f, lane0);
            Sqrt(sum0, sum0, lane0);
            Duplicate(p1, sum0, full);
            Div(p1, one, p1, full);
            Mul(k0_3, k0_3, p1, full);
            Mul(k1_3, k1_3, p1, full);
            DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + o3, k0_3, full);
            DataCopy<float, StoreDist::DIST_NORM>(kOutAddr + o3 + kVlFp32, k1_3, full);

            Mul(p0, k0_0, q0, full);
            MulAddDst(p0, k1_0, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 24U, sum0, full);
            Mul(p0, k0_1, q0, full);
            MulAddDst(p0, k1_1, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 25U, sum0, full);
            Mul(p0, k0_2, q0, full);
            MulAddDst(p0, k1_2, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 26U, sum0, full);
            Mul(p0, k0_3, q0, full);
            MulAddDst(p0, k1_3, q1, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kqAddr + 27U, sum0, full);

            Mul(p0, k0_0, k0_3, full);
            MulAddDst(p0, k1_0, k1_3, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kkAddr + 24U, sum0, full);
            Mul(p0, k0_1, k0_3, full);
            MulAddDst(p0, k1_1, k1_3, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kkAddr + 25U, sum0, full);
            Mul(p0, k0_2, k0_3, full);
            MulAddDst(p0, k1_2, k1_3, full);
            ReduceSum(sum0, p0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(kkAddr + 26U, sum0, full);
        }
    }
}

// Unified compile-time specialized single-pass K+Q projection for CUR_TOK in {1, 2, 3, 4}.
// Reads each row of S_eff ONCE with ZERO runtime branches inside __VEC_SCOPE__ row loops.
template <bool SRC_FP32, uint32_t CUR_TOK>
__aicore__ inline void BatchProjectKQ128Impl(const LocalTensor<float> &stateFp32,
                                             const LocalTensor<bfloat16_t> &stateIo, const LocalTensor<float> &kVecs,
                                             const LocalTensor<float> &qVecs, const LocalTensor<float> &projAll,
                                             const LocalTensor<float> &attnAll, uint32_t curV, uint32_t alignCurV)
{
    __local_mem__ float *sFp32Addr = (__local_mem__ float *)stateFp32.GetPhyAddr();
    __local_mem__ bfloat16_t *sIoAddr = (__local_mem__ bfloat16_t *)stateIo.GetPhyAddr();
    __local_mem__ float *kAddr = (__local_mem__ float *)kVecs.GetPhyAddr();
    __local_mem__ float *qAddr = (__local_mem__ float *)qVecs.GetPhyAddr();
    __local_mem__ float *pAddr = (__local_mem__ float *)projAll.GetPhyAddr();
    __local_mem__ float *aAddr = (__local_mem__ float *)attnAll.GetPhyAddr();

    if constexpr (CUR_TOK == 1U) {
        const uint16_t quads16 = static_cast<uint16_t>(curV >> 2);
        const uint32_t remStart = static_cast<uint32_t>(quads16) * 4U;
        const uint16_t remCnt16 = static_cast<uint16_t>(curV - remStart);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> k0, k1, q0, q1;
            DataCopy<float, LoadDist::DIST_NORM>(k0, kAddr);
            DataCopy<float, LoadDist::DIST_NORM>(k1, kAddr + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(q0, qAddr);
            DataCopy<float, LoadDist::DIST_NORM>(q1, qAddr + kVlFp32);

            RegTensor<float> s0_0, s1_0, s0_1, s1_1, s0_2, s1_2, s0_3, s1_3;
            RegTensor<float> p0, p1, p2, p3, r0, r1, r2, r3;
            RegTensor<bfloat16_t> io0, io1;
            for (uint16_t q = 0; q < quads16; ++q) {
                const uint32_t rA = static_cast<uint32_t>(q) * 4U;
                const uint32_t o0 = rA * kTile128;
                const uint32_t o1 = (rA + 1U) * kTile128;
                const uint32_t o2 = (rA + 2U) * kTile128;
                const uint32_t o3 = (rA + 3U) * kTile128;
                if constexpr (SRC_FP32) {
                    DataCopy<float, LoadDist::DIST_NORM>(s0_0, sFp32Addr + o0);
                    DataCopy<float, LoadDist::DIST_NORM>(s1_0, sFp32Addr + o0 + kVlFp32);
                    DataCopy<float, LoadDist::DIST_NORM>(s0_1, sFp32Addr + o1);
                    DataCopy<float, LoadDist::DIST_NORM>(s1_1, sFp32Addr + o1 + kVlFp32);
                    DataCopy<float, LoadDist::DIST_NORM>(s0_2, sFp32Addr + o2);
                    DataCopy<float, LoadDist::DIST_NORM>(s1_2, sFp32Addr + o2 + kVlFp32);
                    DataCopy<float, LoadDist::DIST_NORM>(s0_3, sFp32Addr + o3);
                    DataCopy<float, LoadDist::DIST_NORM>(s1_3, sFp32Addr + o3 + kVlFp32);
                } else {
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + o0);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + o0 + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0_0, io0, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1_0, io1, full);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + o1);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + o1 + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0_1, io0, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1_1, io1, full);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + o2);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + o2 + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0_2, io0, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1_2, io1, full);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + o3);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + o3 + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0_3, io0, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1_3, io1, full);
                }
                // 4-row K projection (4-way ILP)
                Mul(p0, s0_0, k0, full);
                Mul(p1, s0_1, k0, full);
                Mul(p2, s0_2, k0, full);
                Mul(p3, s0_3, k0, full);
                MulAddDst(p0, s1_0, k1, full);
                MulAddDst(p1, s1_1, k1, full);
                MulAddDst(p2, s1_2, k1, full);
                MulAddDst(p3, s1_3, k1, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);
                ReduceSum(r3, p3, full);

                // Overlap 4-row Q Mul with K ReduceSum + StoreFirst
                Mul(p0, s0_0, q0, full);
                Mul(p1, s0_1, q0, full);
                Mul(p2, s0_2, q0, full);
                Mul(p3, s0_3, q0, full);

                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + rA, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + rA + 1U, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + rA + 2U, r2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + rA + 3U, r3, full);

                MulAddDst(p0, s1_0, q1, full);
                MulAddDst(p1, s1_1, q1, full);
                MulAddDst(p2, s1_2, q1, full);
                MulAddDst(p3, s1_3, q1, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);
                ReduceSum(r3, p3, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + rA, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + rA + 1U, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + rA + 2U, r2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + rA + 3U, r3, full);
            }
            for (uint16_t idx = 0; idx < remCnt16; ++idx) {
                const uint32_t r = remStart + static_cast<uint32_t>(idx);
                const uint32_t off = r * kTile128;
                if constexpr (SRC_FP32) {
                    DataCopy<float, LoadDist::DIST_NORM>(s0_0, sFp32Addr + off);
                    DataCopy<float, LoadDist::DIST_NORM>(s1_0, sFp32Addr + off + kVlFp32);
                } else {
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + off);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + off + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0_0, io0, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1_0, io1, full);
                }
                Mul(p0, s0_0, k0, full);
                MulAddDst(p0, s1_0, k1, full);
                ReduceSum(r0, p0, full);
                Mul(p1, s0_0, q0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + r, r0, full);
                MulAddDst(p1, s1_0, q1, full);
                ReduceSum(r1, p1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + r, r1, full);
            }
        }
        return;
    }

    if constexpr (CUR_TOK == 2U) {
        const uint16_t pairs16 = static_cast<uint16_t>(curV >> 1);
        const bool hasOddTail = ((curV & 1U) != 0U);
        const uint32_t tailRow = curV - 1U;
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> k0_0, k1_0, k0_1, k1_1;
            RegTensor<float> q0_0, q1_0, q0_1, q1_1;
            DataCopy<float, LoadDist::DIST_NORM>(k0_0, kAddr);
            DataCopy<float, LoadDist::DIST_NORM>(k1_0, kAddr + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(k0_1, kAddr + kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(k1_1, kAddr + kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(q0_0, qAddr);
            DataCopy<float, LoadDist::DIST_NORM>(q1_0, qAddr + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(q0_1, qAddr + kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(q1_1, qAddr + kTile128 + kVlFp32);

            RegTensor<float> s0a, s1a, s0b, s1b, p0, p1, p2, p3, r0, r1, r2, r3;
            RegTensor<bfloat16_t> io0a, io1a, io0b, io1b;
            for (uint16_t pair = 0; pair < pairs16; ++pair) {
                const uint32_t rA = static_cast<uint32_t>(pair) * 2U;
                const uint32_t rB = rA + 1U;
                const uint32_t offA = rA * kTile128;
                const uint32_t offB = rB * kTile128;
                if constexpr (SRC_FP32) {
                    DataCopy<float, LoadDist::DIST_NORM>(s0a, sFp32Addr + offA);
                    DataCopy<float, LoadDist::DIST_NORM>(s1a, sFp32Addr + offA + kVlFp32);
                    DataCopy<float, LoadDist::DIST_NORM>(s0b, sFp32Addr + offB);
                    DataCopy<float, LoadDist::DIST_NORM>(s1b, sFp32Addr + offB + kVlFp32);
                } else {
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0a, sIoAddr + offA);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1a, sIoAddr + offA + kVlFp32);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0b, sIoAddr + offB);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1b, sIoAddr + offB + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0a, io0a, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1a, io1a, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0b, io0b, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1b, io1b, full);
                }
                // 2-row x 2-K (4-way ILP)
                Mul(p0, s0a, k0_0, full);
                Mul(p1, s0a, k0_1, full);
                Mul(p2, s0b, k0_0, full);
                Mul(p3, s0b, k0_1, full);
                MulAddDst(p0, s1a, k1_0, full);
                MulAddDst(p1, s1a, k1_1, full);
                MulAddDst(p2, s1b, k1_0, full);
                MulAddDst(p3, s1b, k1_1, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);
                ReduceSum(r3, p3, full);

                // Overlap 2-row x 2-Q Mul with K ReduceSum + StoreFirst
                Mul(p0, s0a, q0_0, full);
                Mul(p1, s0a, q0_1, full);
                Mul(p2, s0b, q0_0, full);
                Mul(p3, s0b, q0_1, full);

                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + rA, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + alignCurV + rA, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + rB, r2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + alignCurV + rB, r3, full);

                MulAddDst(p0, s1a, q1_0, full);
                MulAddDst(p1, s1a, q1_1, full);
                MulAddDst(p2, s1b, q1_0, full);
                MulAddDst(p3, s1b, q1_1, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);
                ReduceSum(r3, p3, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + rA, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + alignCurV + rA, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + rB, r2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + alignCurV + rB, r3, full);
            }
            if (hasOddTail) {
                const uint32_t off = tailRow * kTile128;
                if constexpr (SRC_FP32) {
                    DataCopy<float, LoadDist::DIST_NORM>(s0a, sFp32Addr + off);
                    DataCopy<float, LoadDist::DIST_NORM>(s1a, sFp32Addr + off + kVlFp32);
                } else {
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0a, sIoAddr + off);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1a, sIoAddr + off + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0a, io0a, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1a, io1a, full);
                }
                Mul(p0, s0a, k0_0, full);
                Mul(p1, s0a, k0_1, full);
                Mul(p2, s0a, q0_0, full);
                Mul(p3, s0a, q0_1, full);
                MulAddDst(p0, s1a, k1_0, full);
                MulAddDst(p1, s1a, k1_1, full);
                MulAddDst(p2, s1a, q1_0, full);
                MulAddDst(p3, s1a, q1_1, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);
                ReduceSum(r3, p3, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + tailRow, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + alignCurV + tailRow, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + tailRow, r2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + alignCurV + tailRow, r3, full);
            }
        }
        return;
    }

    if constexpr (CUR_TOK == 3U) {
        const uint16_t curV16 = static_cast<uint16_t>(curV);
        __VEC_SCOPE__
        {
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> k0_0, k1_0, k0_1, k1_1, k0_2, k1_2;
            RegTensor<float> q0_0, q1_0, q0_1, q1_1, q0_2, q1_2;
            DataCopy<float, LoadDist::DIST_NORM>(k0_0, kAddr);
            DataCopy<float, LoadDist::DIST_NORM>(k1_0, kAddr + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(k0_1, kAddr + kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(k1_1, kAddr + kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(k0_2, kAddr + 2U * kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(k1_2, kAddr + 2U * kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(q0_0, qAddr);
            DataCopy<float, LoadDist::DIST_NORM>(q1_0, qAddr + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(q0_1, qAddr + kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(q1_1, qAddr + kTile128 + kVlFp32);
            DataCopy<float, LoadDist::DIST_NORM>(q0_2, qAddr + 2U * kTile128);
            DataCopy<float, LoadDist::DIST_NORM>(q1_2, qAddr + 2U * kTile128 + kVlFp32);

            RegTensor<float> s0, s1, p0, p1, p2, r0, r1, r2;
            RegTensor<bfloat16_t> io0, io1;
            for (uint16_t r = 0; r < curV16; ++r) {
                const uint32_t rowOff = static_cast<uint32_t>(r) * kTile128;
                if constexpr (SRC_FP32) {
                    DataCopy<float, LoadDist::DIST_NORM>(s0, sFp32Addr + rowOff);
                    DataCopy<float, LoadDist::DIST_NORM>(s1, sFp32Addr + rowOff + kVlFp32);
                } else {
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + rowOff);
                    DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + rowOff + kVlFp32);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s0, io0, full);
                    Cast<float, bfloat16_t, kCastB16ToB32>(s1, io1, full);
                }
                Mul(p0, s0, k0_0, full);
                Mul(p1, s0, k0_1, full);
                Mul(p2, s0, k0_2, full);
                MulAddDst(p0, s1, k1_0, full);
                MulAddDst(p1, s1, k1_1, full);
                MulAddDst(p2, s1, k1_2, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);

                Mul(p0, s0, q0_0, full);
                Mul(p1, s0, q0_1, full);
                Mul(p2, s0, q0_2, full);

                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + r, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + alignCurV + r, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + 2U * alignCurV + r, r2, full);

                MulAddDst(p0, s1, q1_0, full);
                MulAddDst(p1, s1, q1_1, full);
                MulAddDst(p2, s1, q1_2, full);
                ReduceSum(r0, p0, full);
                ReduceSum(r1, p1, full);
                ReduceSum(r2, p2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + r, r0, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + alignCurV + r, r1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + 2U * alignCurV + r, r2, full);
            }
        }
        return;
    }

    // CUR_TOK == 4U
    const uint16_t curV16 = static_cast<uint16_t>(curV);
    __VEC_SCOPE__
    {
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> k0_0, k1_0, k0_1, k1_1, k0_2, k1_2, k0_3, k1_3;
        RegTensor<float> q0_0, q1_0, q0_1, q1_1, q0_2, q1_2, q0_3, q1_3;
        DataCopy<float, LoadDist::DIST_NORM>(k0_0, kAddr);
        DataCopy<float, LoadDist::DIST_NORM>(k1_0, kAddr + kVlFp32);
        DataCopy<float, LoadDist::DIST_NORM>(k0_1, kAddr + kTile128);
        DataCopy<float, LoadDist::DIST_NORM>(k1_1, kAddr + kTile128 + kVlFp32);
        DataCopy<float, LoadDist::DIST_NORM>(k0_2, kAddr + 2U * kTile128);
        DataCopy<float, LoadDist::DIST_NORM>(k1_2, kAddr + 2U * kTile128 + kVlFp32);
        DataCopy<float, LoadDist::DIST_NORM>(k0_3, kAddr + 3U * kTile128);
        DataCopy<float, LoadDist::DIST_NORM>(k1_3, kAddr + 3U * kTile128 + kVlFp32);

        DataCopy<float, LoadDist::DIST_NORM>(q0_0, qAddr);
        DataCopy<float, LoadDist::DIST_NORM>(q1_0, qAddr + kVlFp32);
        DataCopy<float, LoadDist::DIST_NORM>(q0_1, qAddr + kTile128);
        DataCopy<float, LoadDist::DIST_NORM>(q1_1, qAddr + kTile128 + kVlFp32);
        DataCopy<float, LoadDist::DIST_NORM>(q0_2, qAddr + 2U * kTile128);
        DataCopy<float, LoadDist::DIST_NORM>(q1_2, qAddr + 2U * kTile128 + kVlFp32);
        DataCopy<float, LoadDist::DIST_NORM>(q0_3, qAddr + 3U * kTile128);
        DataCopy<float, LoadDist::DIST_NORM>(q1_3, qAddr + 3U * kTile128 + kVlFp32);

        RegTensor<float> s0, s1, p0, p1, p2, p3, r0, r1, r2, r3;
        RegTensor<bfloat16_t> io0, io1;
        for (uint16_t r = 0; r < curV16; ++r) {
            const uint32_t rowOff = static_cast<uint32_t>(r) * kTile128;
            if constexpr (SRC_FP32) {
                DataCopy<float, LoadDist::DIST_NORM>(s0, sFp32Addr + rowOff);
                DataCopy<float, LoadDist::DIST_NORM>(s1, sFp32Addr + rowOff + kVlFp32);
            } else {
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io0, sIoAddr + rowOff);
                DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(io1, sIoAddr + rowOff + kVlFp32);
                Cast<float, bfloat16_t, kCastB16ToB32>(s0, io0, full);
                Cast<float, bfloat16_t, kCastB16ToB32>(s1, io1, full);
            }

            // K projections (4-way ILP)
            Mul(p0, s0, k0_0, full);
            Mul(p1, s0, k0_1, full);
            Mul(p2, s0, k0_2, full);
            Mul(p3, s0, k0_3, full);
            MulAddDst(p0, s1, k1_0, full);
            MulAddDst(p1, s1, k1_1, full);
            MulAddDst(p2, s1, k1_2, full);
            MulAddDst(p3, s1, k1_3, full);
            ReduceSum(r0, p0, full);
            ReduceSum(r1, p1, full);
            ReduceSum(r2, p2, full);
            ReduceSum(r3, p3, full);

            // Overlap Q Mul with K ReduceSum + StoreFirst!
            Mul(p0, s0, q0_0, full);
            Mul(p1, s0, q0_1, full);
            Mul(p2, s0, q0_2, full);
            Mul(p3, s0, q0_3, full);

            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + r, r0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + alignCurV + r, r1, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + 2U * alignCurV + r, r2, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(pAddr + 3U * alignCurV + r, r3, full);

            MulAddDst(p0, s1, q1_0, full);
            MulAddDst(p1, s1, q1_1, full);
            MulAddDst(p2, s1, q1_2, full);
            MulAddDst(p3, s1, q1_3, full);
            ReduceSum(r0, p0, full);
            ReduceSum(r1, p1, full);
            ReduceSum(r2, p2, full);
            ReduceSum(r3, p3, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + r, r0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + alignCurV + r, r1, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + 2U * alignCurV + r, r2, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(aAddr + 3U * alignCurV + r, r3, full);
        }
    }
}

template <bool SRC_FP32, uint32_t CUR_TOK>
__aicore__ __attribute__((noinline)) void BatchProjectKQ128Cold(const LocalTensor<float> &stateFp32,
                                                                const LocalTensor<bfloat16_t> &stateIo,
                                                                const LocalTensor<float> &kVecs,
                                                                const LocalTensor<float> &qVecs,
                                                                const LocalTensor<float> &projAll,
                                                                const LocalTensor<float> &attnAll, uint32_t curV,
                                                                uint32_t alignCurV)
{
    BatchProjectKQ128Impl<SRC_FP32, CUR_TOK>(stateFp32, stateIo, kVecs, qVecs, projAll, attnAll, curV, alignCurV);
}

template <bool SRC_FP32>
__aicore__ inline void BatchProjectKQ128VF(const LocalTensor<float> &stateFp32,
                                           const LocalTensor<bfloat16_t> &stateIo, const LocalTensor<float> &kVecs,
                                           const LocalTensor<float> &qVecs, const LocalTensor<float> &projAll,
                                           const LocalTensor<float> &attnAll, uint32_t curTok, uint32_t curV,
                                           uint32_t alignCurV)
{
    if (curTok == 4U) {
        BatchProjectKQ128Impl<SRC_FP32, 4U>(stateFp32, stateIo, kVecs, qVecs, projAll, attnAll, curV, alignCurV);
    } else if (curTok == 1U) {
        BatchProjectKQ128Cold<SRC_FP32, 1U>(stateFp32, stateIo, kVecs, qVecs, projAll, attnAll, curV, alignCurV);
    } else if (curTok == 2U) {
        BatchProjectKQ128Cold<SRC_FP32, 2U>(stateFp32, stateIo, kVecs, qVecs, projAll, attnAll, curV, alignCurV);
    } else {
        BatchProjectKQ128Cold<SRC_FP32, 3U>(stateFp32, stateIo, kVecs, qVecs, projAll, attnAll, curV, alignCurV);
    }
}

// Single-VF 1D replay over curTok <= 4 tokens + fused BF16 out pack + FP16 d/k pack + scalar decay copy.
__aicore__ inline void Verify1DReplayAndPack128VF(const LocalTensor<float> &vUb, const LocalTensor<float> &projAllUb,
                                                  const LocalTensor<float> &attnAllUb,
                                                  const LocalTensor<bfloat16_t> &outBufUb,
                                                  const LocalTensor<half> &dOutBufUb, const LocalTensor<float> &kUb,
                                                  const LocalTensor<half> &kOutUb, const LocalTensor<float> &decOutUb,
                                                  const float betaVals[kMaxChunk], const float alphaVals[kMaxChunk],
                                                  const float prefixP[kMaxChunk],
                                                  const float decayPair[kMaxChunk][kMaxChunk],
                                                  const float kkDot[kMaxChunk][kMaxChunk],
                                                  const float kqDot[kMaxChunk][kMaxChunk], uint32_t curTok,
                                                  uint32_t storeTok, uint32_t curV, uint32_t alignCurV, bool writeK,
                                                  bool writeDecay)
{
    __local_mem__ float *vAddr = (__local_mem__ float *)vUb.GetPhyAddr();
    __local_mem__ float *projAddr = (__local_mem__ float *)projAllUb.GetPhyAddr();
    __local_mem__ float *attnAddr = (__local_mem__ float *)attnAllUb.GetPhyAddr();
    __local_mem__ bfloat16_t *outAddr = (__local_mem__ bfloat16_t *)outBufUb.GetPhyAddr();
    __local_mem__ half *dOutAddr = (__local_mem__ half *)dOutBufUb.GetPhyAddr();
    __local_mem__ float *kAddr = (__local_mem__ float *)kUb.GetPhyAddr();
    __local_mem__ half *kOutAddr = (__local_mem__ half *)kOutUb.GetPhyAddr();
    __local_mem__ float *decOutAddr = (__local_mem__ float *)decOutUb.GetPhyAddr();
    const uint16_t vSegs16 = static_cast<uint16_t>((curV + kVlFp32 - 1U) / kVlFp32);
    const uint16_t storeTok16 = static_cast<uint16_t>(storeTok);
    const float b0 = betaVals[0];
    const float b1 = (curTok >= 2U) ? betaVals[1] : 0.0f;
    const float b2 = (curTok >= 3U) ? betaVals[2] : 0.0f;
    const float b3 = (curTok >= 4U) ? betaVals[3] : 0.0f;
    const float p0 = prefixP[0];
    const float p1 = (curTok >= 2U) ? prefixP[1] : 1.0f;
    const float p2 = (curTok >= 3U) ? prefixP[2] : 1.0f;
    const float p3 = (curTok >= 4U) ? prefixP[3] : 1.0f;
    const float a0 = alphaVals[0];
    const float a1 = (storeTok >= 2U) ? alphaVals[1] : 1.0f;
    const float a2 = (storeTok >= 3U) ? alphaVals[2] : 1.0f;
    const float a3 = (storeTok >= 4U) ? alphaVals[3] : 1.0f;
    const float kq00 = kqDot[0][0];
    const float kk10 = (curTok >= 2U) ? (decayPair[0][1] * kkDot[1][0]) : 0.0f;
    const float kq10 = (curTok >= 2U) ? (decayPair[0][1] * kqDot[1][0]) : 0.0f;
    const float kq11 = (curTok >= 2U) ? kqDot[1][1] : 0.0f;
    const float kk20 = (curTok >= 3U) ? (decayPair[0][2] * kkDot[2][0]) : 0.0f;
    const float kk21 = (curTok >= 3U) ? (decayPair[1][2] * kkDot[2][1]) : 0.0f;
    const float kq20 = (curTok >= 3U) ? (decayPair[0][2] * kqDot[2][0]) : 0.0f;
    const float kq21 = (curTok >= 3U) ? (decayPair[1][2] * kqDot[2][1]) : 0.0f;
    const float kq22 = (curTok >= 3U) ? kqDot[2][2] : 0.0f;
    const float kk30 = (curTok >= 4U) ? (decayPair[0][3] * kkDot[3][0]) : 0.0f;
    const float kk31 = (curTok >= 4U) ? (decayPair[1][3] * kkDot[3][1]) : 0.0f;
    const float kk32 = (curTok >= 4U) ? (decayPair[2][3] * kkDot[3][2]) : 0.0f;
    const float kq30 = (curTok >= 4U) ? (decayPair[0][3] * kqDot[3][0]) : 0.0f;
    const float kq31 = (curTok >= 4U) ? (decayPair[1][3] * kqDot[3][1]) : 0.0f;
    const float kq32 = (curTok >= 4U) ? (decayPair[2][3] * kqDot[3][2]) : 0.0f;
    const float kq33 = (curTok >= 4U) ? kqDot[3][3] : 0.0f;

    __VEC_SCOPE__
    {
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        uint32_t remV = curV;
        for (uint16_t seg = 0; seg < vSegs16; ++seg) {
            MaskReg m = UpdateMask<float>(remV);
            const uint32_t segOff = static_cast<uint32_t>(seg) * kVlFp32;
            RegTensor<float> u0, u1, u2, u3, proj, attn;
            RegTensor<bfloat16_t> out16;
            RegTensor<half> d16;

            // t = 0
            DataCopy<float, LoadDist::DIST_NORM>(u0, vAddr + segOff);
            DataCopy<float, LoadDist::DIST_NORM>(proj, projAddr + segOff);
            Muls(proj, proj, p0, m);
            Sub(u0, u0, proj, m);
            Muls(u0, u0, b0, m);
            if (storeTok >= 1U) {
                Cast<half, float, kCastB32ToB16Rint>(d16, u0, m);
                DataCopy<half, StoreDist::DIST_PACK_B32>(dOutAddr + segOff, d16, m);
            }
            DataCopy<float, LoadDist::DIST_NORM>(attn, attnAddr + segOff);
            Muls(attn, attn, p0, m);
            Axpy(attn, u0, kq00, m);
            Cast<bfloat16_t, float, kCastB32ToB16Rint>(out16, attn, m);
            DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + segOff, out16, m);

            if (curTok >= 2U) {
                const uint32_t o1 = alignCurV + segOff;
                DataCopy<float, LoadDist::DIST_NORM>(u1, vAddr + o1);
                DataCopy<float, LoadDist::DIST_NORM>(proj, projAddr + o1);
                Muls(proj, proj, p1, m);
                Axpy(proj, u0, kk10, m);
                Sub(u1, u1, proj, m);
                Muls(u1, u1, b1, m);
                if (storeTok >= 2U) {
                    Cast<half, float, kCastB32ToB16Rint>(d16, u1, m);
                    DataCopy<half, StoreDist::DIST_PACK_B32>(dOutAddr + o1, d16, m);
                }
                DataCopy<float, LoadDist::DIST_NORM>(attn, attnAddr + o1);
                Muls(attn, attn, p1, m);
                Axpy(attn, u0, kq10, m);
                Axpy(attn, u1, kq11, m);
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(out16, attn, m);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + o1, out16, m);
            }

            if (curTok >= 3U) {
                const uint32_t o2 = 2U * alignCurV + segOff;
                DataCopy<float, LoadDist::DIST_NORM>(u2, vAddr + o2);
                DataCopy<float, LoadDist::DIST_NORM>(proj, projAddr + o2);
                Muls(proj, proj, p2, m);
                Axpy(proj, u0, kk20, m);
                Axpy(proj, u1, kk21, m);
                Sub(u2, u2, proj, m);
                Muls(u2, u2, b2, m);
                if (storeTok >= 3U) {
                    Cast<half, float, kCastB32ToB16Rint>(d16, u2, m);
                    DataCopy<half, StoreDist::DIST_PACK_B32>(dOutAddr + o2, d16, m);
                }
                DataCopy<float, LoadDist::DIST_NORM>(attn, attnAddr + o2);
                Muls(attn, attn, p2, m);
                Axpy(attn, u0, kq20, m);
                Axpy(attn, u1, kq21, m);
                Axpy(attn, u2, kq22, m);
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(out16, attn, m);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + o2, out16, m);
            }

            if (curTok >= 4U) {
                const uint32_t o3 = 3U * alignCurV + segOff;
                DataCopy<float, LoadDist::DIST_NORM>(u3, vAddr + o3);
                DataCopy<float, LoadDist::DIST_NORM>(proj, projAddr + o3);
                Muls(proj, proj, p3, m);
                Axpy(proj, u0, kk30, m);
                Axpy(proj, u1, kk31, m);
                Axpy(proj, u2, kk32, m);
                Sub(u3, u3, proj, m);
                Muls(u3, u3, b3, m);
                if (storeTok >= 4U) {
                    Cast<half, float, kCastB32ToB16Rint>(d16, u3, m);
                    DataCopy<half, StoreDist::DIST_PACK_B32>(dOutAddr + o3, d16, m);
                }
                DataCopy<float, LoadDist::DIST_NORM>(attn, attnAddr + o3);
                Muls(attn, attn, p3, m);
                Axpy(attn, u0, kq30, m);
                Axpy(attn, u1, kq31, m);
                Axpy(attn, u2, kq32, m);
                Axpy(attn, u3, kq33, m);
                Cast<bfloat16_t, float, kCastB32ToB16Rint>(out16, attn, m);
                DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(outAddr + o3, out16, m);
            }
        }

        if (storeTok > 0U && writeK) {
            RegTensor<float> kf;
            RegTensor<half> kh;
            for (uint16_t s = 0; s < storeTok16; ++s) {
                const uint32_t off = static_cast<uint32_t>(s) * kTile128;
                DataCopy<float, LoadDist::DIST_NORM>(kf, kAddr + off);
                Cast<half, float, kCastB32ToB16Rint>(kh, kf, full);
                DataCopy<half, StoreDist::DIST_PACK_B32>(kOutAddr + off, kh, full);

                DataCopy<float, LoadDist::DIST_NORM>(kf, kAddr + off + kVlFp32);
                Cast<half, float, kCastB32ToB16Rint>(kh, kf, full);
                DataCopy<half, StoreDist::DIST_PACK_B32>(kOutAddr + off + kVlFp32, kh, full);
            }
        }
        if (storeTok > 0U && writeDecay) {
            RegTensor<float> dVal;
            Duplicate(dVal, a0, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(decOutAddr, dVal, full);
            if (storeTok >= 2U) {
                Duplicate(dVal, a1, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(decOutAddr + 8U, dVal, full);
            }
            if (storeTok >= 3U) {
                Duplicate(dVal, a2, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(decOutAddr + 16U, dVal, full);
            }
            if (storeTok >= 4U) {
                Duplicate(dVal, a3, full);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(decOutAddr + 24U, dVal, full);
            }
        }
    }
}

// General RegBase MatVecDot for arbitrary alignK (multiples of 16) on arch35 fallback path.
__aicore__ inline void MatVecDotGeneralVF(const LocalTensor<float> &mat, const LocalTensor<float> &vec,
                                          const LocalTensor<float> &dst, uint32_t rows, uint32_t alignK)
{
    __local_mem__ float *mAddr = (__local_mem__ float *)mat.GetPhyAddr();
    __local_mem__ float *vAddr = (__local_mem__ float *)vec.GetPhyAddr();
    __local_mem__ float *dAddr = (__local_mem__ float *)dst.GetPhyAddr();
    const uint16_t rows16 = static_cast<uint16_t>(rows);
    const uint16_t kSegs16 = static_cast<uint16_t>((alignK + kVlFp32 - 1U) / kVlFp32);

    __VEC_SCOPE__
    {
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> mReg, vReg, prod, acc, part;
        for (uint16_t r = 0; r < rows16; ++r) {
            Duplicate(acc, 0.0f, full);
            uint32_t remK = alignK;
            const uint32_t rowOff = static_cast<uint32_t>(r) * alignK;
            for (uint16_t seg = 0; seg < kSegs16; ++seg) {
                MaskReg mk = UpdateMask<float>(remK);
                const uint32_t off = static_cast<uint32_t>(seg) * kVlFp32;
                DataCopy<float, LoadDist::DIST_NORM>(mReg, mAddr + rowOff + off);
                DataCopy<float, LoadDist::DIST_NORM>(vReg, vAddr + off);
                Mul(prod, mReg, vReg, mk);
                Add(acc, acc, prod, full);
            }
            ReduceSum(part, acc, full);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dAddr + r, part, full);
        }
    }
}

} // namespace Arch35RegBase
} // namespace FusedCurrentGatedDeltaRuleReplayssm

#endif // defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#endif // FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_ARCH35_REGBASE_H
