# Kurhah v2 (`v0.1.0`) — DeepSeek-V4.1-Flash-1214 Engine & `TKEX0001 v2` Architecture

## 1. End-to-End Execution Pipeline

`kurhah-serve` implements the exact `DeepSeek-V4.1-Flash-1214` transformer architecture natively in C++20/CUDA without PyTorch, Python, or `libllama`:

1. **Hyper-Connections (`mHC`, `ds_hc.cu`)**: Multi-stream Sinkhorn residual mixing across `4` streams (`n_embd = 5120`).
2. **Compressed Sparse Attention (`CSA`, `ds_attn.cu`, `ds_di_cache.cu`)**: Exact multi-query latent KV compression + sliding window + top-k indexer (`65,536+` token context in compact VRAM).
3. **Engram N-Gram Hash Table (`ds_engram.cpp/.cu`)**: `0 GiB` VRAM footprint — streams exact per-token Engram rows from NVMe asynchronously (`prefetch_next`) while the GPU executes the current layer.
4. **Dual-GPU `S2` Layer-Split (`--ds-split-gpu 20`)**:
   - **GPU 0** holds dense layers `0..19` + its own independent `ExpertCache` slot pool (`~1,834` slots for `HQ+`).
   - **GPU 1** holds dense layers `20..39` + output head + optional `DSpark-5 Q8_0` draft head + its own `ExpertCache` (`~1,800` slots).
   - Device-scoped `gpu_live_` ownership and transfer fences guarantee zero cross-GPU cache aliasing during concurrent cold promotion (`--disk-promote 1`).
5. **Hybrid 3-Tier Expert Memory Hierarchy (`VRAM → Pinned RAM Arena → NVMe io_uring O_DIRECT DiskTier`)**:
   - **Tier 0 (VRAM `ExpertCache`)**: Pre-pinned via `deepseek41-flash-1214-native.chrp` routing heat profile + online adaptive heat-protected swaps (`89.0%–94.7%` VRAM hit rate on `HQ+`).
   - **Tier 1 (Pinned Host RAM `ExpertArena`)**: Automatic headroom planner (`--ram-headroom-gib 3`), streamed over PCIe or executed directly on AVX2 CPU cores (`CpuPool` + `tarkh_tvq_cpu.cpp`).
   - **Tier 2 (`DiskTier`, `src/disk_tier.cpp`)**: Sector-aligned (`4096 B`) `io_uring` `O_DIRECT` async ring (`--disk-ring 192`) reading directly from native multi-shard `TKEX0001 v2` files.
6. **Lossless `DSpark-5 Q8_0` Speculative Verification (`src/ds_dspark.cu`, `src/tarkh_hazard_budget.h`)**:
   - Native CUDA `Q8_0` dequantization & GEMV inside the DSpark MTP head.
   - Hazard-aware dynamic draft budget selects optimal draft count `k*` per step so speculative verification never wastes PCIe bandwidth on low-confidence tokens.

---

## 2. `TKEX0001 v2` Binary Format Specification (`src/tarkh_expert_file.h/.cpp`)

`TKEX0001 v2` stores all `15,360` routed experts (`40 layers × 384 experts × [gate, up, down]`) as contiguous 256B-aligned TVQ blobs paired with per-layer Permuted Randomized Hadamard Transform (`Permuted-RHT`) metadata:

```text
Shard 0 (*.tkex):
  [0 .. 63]        TkexHeader (64 B):
                     magic="TKEX0001", version=2, n_layer=40, n_expert=384,
                     n_embd=5120, n_ff=2304, n_shards=N (e.g. 4 or 5),
                     rot_block=256, rht_table_off=4096, rht_layer_stride=15872
  [64 .. 1343]     40 × TkexLayerEntry (32 B each):
                     { gu_code, d_code, blob_bytes, file_offset, shard_idx, reserved }
  [4096 .. 638975] Per-layer Permuted-RHT table (40 × 15,872 B):
                     perm_in[5120] (u16), signs_in[160] (u32),
                     perm_mid[2304] (u16), signs_mid[72] (u32), 256B padded
  [638976 .. EOF]  4096B-aligned layer payloads for shard 0 (layers 0..L0-1)

Shard s >= 1 (*.tkex.shard{s}):
  [0 .. EOF]       4096B-aligned layer payloads directly at file_offset (no header duplication!)
```

### Online Permuted-RHT Activation Path (`src/tarkh_tvq_cuda.cu` & `src/tarkh_tvq_cpu.cpp`)
- Before expert GEMV, the `5120`-dim input activation is permuted (`perm_in`), sign-flipped (`signs_in`), transformed in-register with a **Sylvester `FWHT-256`** block Hadamard transform, and quantized to `INT8` (`tvq_cuda_quant_a8`).
- After `SiLU(gate) * up`, the `2304`-dim intermediate activation undergoes the exact paired `mid` Permuted-RHT (`perm_mid`, `signs_mid`, `FWHT-256`) before the `down` TVQ projection.
- Result: outlier energy is spread uniformly across all 256 coordinates, enabling **`139.5 GiB` (`HQ+`)** and **`174.3 GiB` (`XL`)** to match or outperform much larger `208.9–225.0 GiB` GGUF quants!
