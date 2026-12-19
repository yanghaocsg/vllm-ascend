# GDN Periodic-Checkpoint ReplaySSM Standard Decode

## Description

- **Function**: Perform periodic-checkpoint ReplaySSM autoregressive decoding for Gated DeltaNet (GDN) layers on Ascend A2/A3 without mutating the checkpoint state on non-flush steps.
- **Formula**: Given checkpoint $S_0 \in \mathbb{R}^{V \times K}$ and $t \in [0, L-1]$ cached history steps $\{(d_j, \hat{k}_j, g_j)\}_{j=0}^{t-1}$ with cumulative log-decay $G_j = \sum_{r=0}^{j} g_r$:
  - **Non-flush step** ($t < L - 1$, `is_flush == 0`):
    $$S_{\text{prev}} \hat{q}_t = e^{g_t}\left(e^{G_{t-1}} S_0 \hat{q}_t + \sum_{j=0}^{t-1} e^{G_{t-1}-G_j} \langle \hat{k}_j, \hat{q}_t \rangle d_j\right)$$
    $$S_{\text{prev}} \hat{k}_t = e^{g_t}\left(e^{G_{t-1}} S_0 \hat{k}_t + \sum_{j=0}^{t-1} e^{G_{t-1}-G_j} \langle \hat{k}_j, \hat{k}_t \rangle d_j\right)$$
    $$d_t = \beta_t (v_t - S_{\text{prev}} \hat{k}_t), \qquad o_t = S_{\text{prev}} \hat{q}_t + d_t \langle \hat{k}_t, \hat{q}_t \rangle$$
    Checkpoint $S_0$ stays read-only; $(d_t, \hat{k}_t, g_t)$ are appended at `write_pos`.
  - **Flush step** (`is_flush != 0`):
    $$\Delta S = \sum_{j=0}^{t-1} e^{G_{t-1}-G_j} d_j \hat{k}_j^\top = \tilde{D}^\top K_{\text{hist}}, \qquad S_t = e^{g_t}(e^{G_{t-1}} S_0 + \Delta S) + d_t \hat{k}_t^\top$$
- **Algorithm flow**:
  1. `_gdn_replayssm_precompute_kernel` (Pure-AIV, persistent): hoists `A_log`/`dt_bias`, computes vectorized `[BHV, BC]` gating/cumsum/decay and `[BH, BK]` Q/K L2-norm + `k_cache`/`g_cache` append and history dot products once per key head.
  2. `_gdn_replayssm_nf_kernel` (Pure-AIV, persistent `BV=128`): streams `[128, 128]` checkpoint read-only at peak Atlas A3 HBM bandwidth without Mix-core overhead.
  3. Flush path: `_gdn_fl_prep_dk_kernel` + AscendC Cube `torch.bmm` + `_gdn_fl_finish_aiv_kernel` outside graph capture; `_gdn_replayssm_fl_aiv_kernel` (fixed-launch Pure-AIV with vectorized `any_flush == 0` fast-skip) inside ACLGraph capture or zero-sync mode.
- **Supported modes**: Eager, `PIECEWISE` ACLGraph, and `FULL_DECODE_ONLY` ACLGraph on Ascend A2/A3/A5.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Layout |
| --- | --- | --- | --- | --- |
| `mixed_qkv` | Input | Post-conv1d packed `[Q, K, V]` | `bfloat16` / `float16` | `[B, 2*H*K + HV*V]`, row-contiguous |
| `a`, `b` | Input | Raw gate and beta projections | `bfloat16` / `float32` | `[B, HV]` |
| `A_log`, `dt_bias` | Input | Per-value-head gate constants | `float32` / `bfloat16` | `[HV]` |
| `initial_state` | Input/Output | Paged checkpoint state (written only on flush) | `float32` or `bfloat16` | `[P, HV, V, K]`, explicit strides supported |
| `d_cache`, `k_cache`, `g_cache` | Input/Output | Bounded replay ring caches (`L` slots) | `bf16`, `bf16`, `fp32` | `[P_buf, HV, L, V]`, `[P_buf, H, L, K]`, `[P_buf, HV, L]` |
| `out` | Output | Decoded output | `bfloat16` / `float16` | `[B, HV, V]`, contiguous |
| `ssm_state_indices` | Input | Physical checkpoint slot IDs (`<= null_block_id` skipped) | `int32` / `int64` | `[B]` |
| `buf_state_indices` | Input (Optional) | Compact active-slot ring buffer IDs | `int32` / `int64` | `[B]` |
| `write_pos`, `is_flush` | Input | Per-row cursor in `[0, L-1]` and flush mask | `int32`, `int8`/`bool` | `[B]` |

## Constraints

- `HV` must be an integral multiple of `H` (`HV % H == 0`); non-power-of-two `HV` (e.g., `HV=24` or `48`) is supported.
- Explicit page and head strides on `initial_state` are preserved for hybrid KV pools.
- Null slots (`ssm_state_indices <= null_block_id`) emit zero output and leave checkpoint/ring buffers untouched.

## Origin and Differences

- Follows the periodic-checkpoint ReplaySSM algorithm (*Cache SSM Inputs, Not State*, arXiv:2610.13778) and upstream vLLM `--use-replayssm --replayssm-buffer-len L` semantics.
- Ascend A3 optimizations: Pure-AIV `BV=128` streaming non-flush (eliminating Mix-core sync overhead), Ascend Cube `torch.bmm` rank-`L` flush offload, zero-sync `any_flush` fast-skip for ACLGraph, and compact `buf_state_indices` ring indirection.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdn_replayssm_decode_npu.py
```
