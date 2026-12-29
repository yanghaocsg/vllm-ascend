# `recurrent_gated_delta_rule_fast_ring` (Ascend A3 Unified Periodic-Checkpoint ReplaySSM V2)

Single Ascend C operator implementing Option 1 **Unified Periodic-Checkpoint ReplaySSM** for Gated DeltaNet (GDN) across **both** standard decode (`Q = 1`) and speculative decode verification (`Q = num_spec + 1`, up to `8`) on Atlas A3 (`ascend910_93`, DAV_2201).

## Dual-TilingKey V2 Architecture

- **2-Bank Ping-Pong Ring (`LTotal = 2 * L`, default `L = 16`, `LTotal = 32`)**:
  Read-only checkpoint `S_0` during non-flush steps; race-free bank swap + in-place checkpoint materialization only on flush boundaries (`cur_pos + seq_len >= L`). Post-sampling speculative commit is an `O(1)` device cursor update (zero per-step checkpoint rewrite).
- **Specialized `Q = 1` Normal Decode Kernel (`TilingKey 2/3`, `seq_len_mode == 3`)**:
  - Dedicated `RGDRFastRingQ1Arch22` keeping hot `.text` compact (`~8.9 KB` < `32 KB` L1 I-Cache).
  - Full `vStep = 128` single-tile processing (no split-V), per-batch vectorized gating (`EnsureBatchGatingLoaded`), direct `MTE2_S` `gHist` reads, and double-buffered `MTE3` writeback.
- **General `Q >= 2` Speculative Verify Kernel (`TilingKey 0/1`, `seq_len_mode == 0/1/2`)**:
  - `RGDRFastRingArch22` with GQA Q/K/Gram reuse across `headRatio` value heads, fused L2-norm + softplus gating + sigmoid beta, and 1-slot checkpoint HBM contract (`~3.4x` SSM HBM reduction vs multi-slot speculative buffers).
- **Zero-Copy Strided Q/K/V Views**:
  Accepts non-contiguous `[T, H, K]` / `[T, HV, V]` views sliced directly from `mixed_qkv`.

## Torch Binding

```python
out = torch.ops._C_ascend.npu_recurrent_gated_delta_rule_fast_ring_out(
    query, key, value, beta, state,
    d_cache, k_cache, g_cache,
    actual_seq_lengths, ssm_state_indices, buf_state_indices,
    write_pos, is_flush, out,
    g=None, a=a, A_log=A_log, dt_bias=dt_bias,
    scale_value=scale,
    use_qk_l2norm_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    seq_len_mode=3,  # 3: Q=1 fast path, 2: cu_seqlens for Q>=2
    null_block_id=0,
)
```
