# GDN Speculative ReplaySSM & Atlas A3 Algebraic RecoverSSM Verify

## Description

This module provides two complementary Atlas A3 speculative GDN optimizations:

1. **Drop-in Atlas A3 Algebraic Verify for `gdn_recoverssm_verify`**:
   - Keeps checkpoint $S_0 \in \mathbb{R}^{128 \times 128}$ immutable in Vector Core UB instead of mutating a `[BV, 128]` matrix on every speculative token.
   - Halves UB pressure so full-head `BV=128` fits in Atlas A3's 192 KB UB with persistent 48-AIV scheduling, eliminating 2× redundant Q/K loads/norms/gating and per-token `[BV, 128]` matrix scale + outer-product updates while emitting the exact same FP32 `replay_cache[P, HV, Q, V+K+1]` records.
2. **Circular-Ring Deferred-Flush Speculative ReplaySSM (`gdn_replayssm_spec_decode`)**:
   - Replaces every-step checkpoint commit (`3×` state HBM/step in RecoverSSM) with an `L`-slot circular ring buffer (`L=16` default), O(1) device-only cursor commit/rollback (`commit_gdn_replayssm_spec`), hoisted precompute, persistent `BV=128` Pure-AIV verify, and amortized Ascend Cube `torch.bmm` flush (reducing speculative state HBM traffic from `3×/step` to `~1.25×/step`).

## Constraints

- Algebraic A3 fast path in `gdn_recoverssm_verify` activates automatically on non-950 devices when `K == V == 128`, `spec_query_len <= 8`, and `rows * hv >= 48`; ragged shapes and tiny batches use `_gdn_recoverssm_verify_kernel`.
- `gdn_replayssm_spec_decode` requires a power-of-two ring capacity `buf` (`d_cache.shape[2]`) with `max_cache_len >= 2 * max_spec_len`.
- Cursor kernels clamp `BLOCK >= 16` for Triton-Ascend `B=1` ACLGraph safety.

## Test Cases

```bash
pytest -sv \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_recoverssm_verify_npu.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_replayssm_spec_npu.py
```
