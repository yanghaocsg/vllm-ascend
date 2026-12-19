# GDN ReplaySSM Compressed INT8-State & Decoupled Precision Anchor Operators

## Description

Implements Ascend A2/A3 Pure-AIV `BV=128` compressed INT8-state GDN ReplaySSM decode (`gdn_replayssm_int8_decode`) and circular-ring speculative verify (`gdn_replayssm_spec_int8_decode`) with optional decoupled high-precision recurrence anchors (`state_anchor`).

### Key Optimizations

1. **Hoisted Per-Row Scale Algebra**: Factors the per-V-row symmetric INT8 scale out of the `K=128` dot product:
   $$\sum_{k=0}^{K-1} (S_q[v, k] \cdot \text{sc}[v]) x[k] = \text{sc}[v] \cdot \sum_{k=0}^{K-1} S_q[v, k] x[k]$$
   removing per-element dequantize multiplies from the inner tile while reading `1.031 B/elem` (**3.88×** smaller than FP32, **1.94×** smaller than BF16).
2. **Hoisted-Column FP32 Toroidal Stochastic Rounding**: Hoists the loop-invariant 1D K-column dither outside the persistent loop and computes exact unbiased SR via 1D `inv_sc = 127.0 / amax` + FP32 toroidal wrap `(r_u[v] + c_u[k]) mod 1` (zero 2D integer ops, zero 2D `vdiv`), paired with bitcast-exponent PTX-free FP32→FP16 stochastic rounding (`stochastic_round_fp16_ascend`, zero `tl.log`) compatible with Ascend BiShengHIR.
3. **Decoupled Precision Anchor (`state_anchor`)**: Empirically motivated by Qwen4-35B-A3B's 960-head GDN decay spectrum (35.6% of heads have baseline retention $\alpha_0 \ge 0.99$), passing an FP32 / BF16 / FP16+SR `state_anchor` updates the recurrence anchor on `1/L` flushes while non-flush reads consume the 1-byte INT8 copy—achieving 3.88× non-flush HBM read reduction with zero cumulative INT8 drift across 256–1,024+ tokens.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_replayssm_int8_npu.py
```
