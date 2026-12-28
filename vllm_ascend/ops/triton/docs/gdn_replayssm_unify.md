# Unified Periodic-Checkpoint ReplaySSM for Qwen GDN (V2)

## Overview

Unified Periodic-Checkpoint ReplaySSM provides a single 1-slot checkpoint + compact
`O(max_num_seqs)` ring-buffer execution path for Gated DeltaNet (GDN) layers on
Ascend A3 (`ascend910_93`), covering **both**:

1. **Standard Decode (`num_speculative_tokens = 0`, `Q = 1`)**:
   Enabled automatically when `--use-replayssm` is passed on supported Qwen GDN models.
   Eliminates per-step `[HV, V, K]` state writeback for `L - 1` out of every `L = 16`
   decode steps (`~1.9x` less SSM HBM traffic per decode token).
2. **Speculative Decode (`num_speculative_tokens >= 1`, `Q = num_spec + 1 <= 8`)**:
   Opt-in via `--use-replayssm` with `VLLM_ASCEND_GDN_PERIODIC_REPLAYSSM=1`.
   Keeps checkpoint `S_0` read-only during non-flush verification and replaces heavy
   every-step state commit with an `O(1)` device cursor update while preserving
   `prepare_commit_plan` and `compact_conv_state` for `causal_conv1d`.

## Backend Ownership

All backend selection, ring cache allocation, cursor tables, and ACLGraph-safe
static scratch buffers live inside
[`vllm_ascend/attention/gdn_replayssm_state.py`](../../../attention/gdn_replayssm_state.py):

- **`ascendc_ring` (V2, auto-selected when built)**:
  In-tree Ascend C operator `csrc/attention/recurrent_gated_delta_rule_fast_ring`
  (`torch.ops._C_ascend.npu_recurrent_gated_delta_rule_fast_ring_out`), featuring:
  - 2-bank ping-pong ring (`LTotal = 2 * L = 32`) with boundary flush guard
    `cur_pos + seq_len >= L`.
  - Dual-TilingKey dispatch: specialized `Q = 1` kernel (`RGDRFastRingQ1Arch22`,
    `8.9 KB` `.text`, `vStep = 128`, per-batch vectorized gating, direct `MTE2_S`
    `gHist`, double-buffered `MTE3`) and general `Q >= 2` speculative verify kernel
    (`RGDRFastRingArch22`, `17.4 KB` `.text`, GQA Q/K/Gram reuse).
- **`triton` (automatic fallback / explicit override)**:
  - `vllm_ascend/ops/triton/gdn/gdn_replayssm_decode.py` (RSI-v3 `Q = 1`)
  - `vllm_ascend/ops/triton/gdn/gdn_replayssm_spec.py` (circular-ring `Q >= 2`)

## Configuration

| Environment Variable | Default | Description |
| --- | --- | --- |
| `VLLM_ASCEND_GDN_PERIODIC_REPLAYSSM` | `0` | Set to `1` to use Unified Periodic-Checkpoint ReplaySSM during speculative decode (`num_spec >= 1`). Standard decode (`num_spec = 0`) with `--use-replayssm` enables it automatically. |
| `VLLM_ASCEND_GDN_REPLAYSSM_BACKEND` | `auto` | `auto` (prefers Ascend C FastRing V2, falls back to Triton), `ascendc_ring`, or `triton`. |
| `VLLM_ASCEND_GDN_REPLAYSSM_RING_WINDOW` | `16` | Periodic flush window `L` (power of 2 `>= 4`). |
| `VLLM_ASCEND_GDN_REPLAYSSM_COMPACT_SLOTS` | `320` | Compact ring-buffer pool size per KV cache group. |

## Verification Summary (Atlas A3, Qwen4-35B-A3B-W4A8-MTP, `H=16, HV=32, K=V=128, L=16`)

- **Operator Parity**: 10/10 PASS vs FP64 serial golden (Normal `Q=1` 40 steps & MTP3 `Q=4` 16 steps with variable acceptance `1..4`, FP32 & BF16 checkpoints, cosine similarity `>= 0.999999`).
- **30-Layer NPUGraph Operator Latency (`B=128`)**:
  - Normal `Q=1` FP32: `294.3 us/L` (V2 AscendC) vs `394.2 us/L` (Triton) vs `508.1 us/L` (Native Baseline) — **`1.73x` vs Baseline**.
  - Normal `Q=1` BF16: `291.5 us/L` (V2 AscendC) vs `338.6 us/L` (Triton) vs `442.8 us/L` (Native Baseline) — **`1.52x` vs Baseline**.
  - MTP3 `Q=4` FP32: `1067.1 us/L` (V2 AscendC) vs `1847.1 us/L` (Triton) vs `2257.1 us/L` (Upstream RecoverSSM) — **`2.12x` vs RecoverSSM** (`1.18x` vs Multi-Slot Baseline `1259.7 us/L`).
  - MTP3 `Q=4` BF16: `1044.0 us/L` (V2 AscendC) vs `1837.1 us/L` (Triton) vs `2401.2 us/L` (Upstream RecoverSSM) — **`2.30x` vs RecoverSSM** (`1.20x` vs Multi-Slot Baseline `1256.7 us/L`).
- **40-Layer Live Qwen4-35B-A3B-W4A8-MTP E2E Decode (1-Die Atlas A3, FP32 SSM)**:
  - Normal `Q=1` (`B=32/64`): V2 AscendC `29.84ms (1,072 tok/s)` / `38.18ms (1,676 tok/s)` vs Baseline `31.41ms (1,019 tok/s)` / `41.38ms (1,547 tok/s)` (**`+8.3%`** at `B=64`).
  - MTP3 `Q=4` (`B=16/32/64`): V2 AscendC `16.53ms (968 tok/s)` / `22.68ms (1,411 tok/s)` / `29.02ms (2,205 tok/s)` vs Upstream RecoverSSM `18.98ms (843 tok/s)` / `24.47ms (1,308 tok/s)` / `31.59ms (2,026 tok/s)` (**`+14.8%` / `+7.9%` / `+8.8%`**).
- **Full-Precision Accuracy**:
  - 128K GPQA Diamond (`198Q`, `max_tokens=131072`): Normal V2 **`88.38%` (`175/198`)** vs Baseline `87.88%` (`+0.50%`); MTP3 V2 **`86.87%` (`172/198`)** at `2.0x` per-die throughput.
  - AIME 2025 + AIME 2026 (`240` rollouts): Normal AIME25 **`84.17%` (`101/120`, exact match to Baseline)**; MTP3 V2 combined **`82.08%` (`197/240`)** vs MTP3 Baseline `81.25%` (`+0.83%`).
