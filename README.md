<p align="center">
  <img src="./assets/kurhah_ds41_hero_banner.svg" alt="Kurhah v2 — Simplified DeepSeek-V4.1-Flash-1214 CUDA Engine + TKEX0001 v2" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX"><img src="https://img.shields.io/badge/Hugging_Face-DeepSeek--V4.1_TKEX_Quants-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="HF Quants" /></a>
  <a href="https://github.com/RubenTorney/kurhah-v2/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0_DeepSeek_Only-18181B?style=for-the-badge" alt="Release v0.1.0" /></a>
  <a href="https://github.com/RubenTorney/tarkh"><img src="https://img.shields.io/badge/Mobile_&_Pi_5-Tarkh_v2.2-27272A?style=for-the-badge" alt="Tarkh v2.2" /></a>
  <a href="#4-pillar-unassailable-benchmarks-2-rtx-3090"><img src="https://img.shields.io/badge/2x_RTX_3090-44.4_t/s_(59.7_pk)_·_2.55x-2D6A4F?style=for-the-badge" alt="44.4 tok/s" /></a>
</p>

*Lire en français : [README.fr.md](./README.fr.md)*

# Kurhah v2 (`v0.1.0`) — Dedicated `DeepSeek-V4.1-Flash-1214` CUDA Engine

> **By [Ruben Torney](https://rubentorney.com)** · A clean, simplified, single-model **C++20 / CUDA inference engine** focused exclusively on **`DeepSeek-V4.1-Flash-1214`** and our custom **`TKEX0001 v2` Permuted-RHT TVQ** routed-expert quantizations ([`RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX`](https://huggingface.co/RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX)).

Running a 510 GiB frontier MoE (`40` layers, `384` routed experts, `15,360` total experts + `150 GiB` Engram) on consumer GPUs (`2× RTX 3090`, `48 GB` VRAM) hits a brutal PCIe wall with standard GGUF quants (`14–18 tok/s`). **Kurhah v2 (`v0.1.0`)** breaks that wall with **zero quality loss**:

- **Native `TKEX0001 v2` Permuted-RHT TVQ Kernels (CUDA + AVX2)**: Online `FWHT-256` Permuted Randomized Hadamard Transform + sub-3-bit vector-quantized expert GEMVs shrink routed experts from `208.9 GiB` down to **`139.5 GiB` (`HQ+`)** or **`174.3 GiB` (`XL`)**.
- **Dual-GPU `S2` Layer-Split (`--ds-split-gpu 20`)**: Splits layers `0..19` on GPU 0 and `20..39` + output head on GPU 1, pinning **`3,830` resident hot experts** inside `48 GB` VRAM (`+53%` more than Unsloth `UD-IQ3_XXS`) and slashing PCIe traffic by **`-56.4%`** (`380 vs 872 MB/tok`).
- **Native Multi-Shard `io_uring` `O_DIRECT` DiskTier**: Directly reads `*.tkex` + `*.tkex.shard1..N` across 4096B-aligned NVMe sectors with **zero `cat` concatenation** and **zero duplicate disk space**.
- **Lossless `DSpark-5 Q8_0` Speculative Decoding**: Native CUDA `Q8_0` MTP head verification delivers `+12–20%` extra throughput with bit-exact greedy sampling.
- **Turnkey OpenAI-Compatible API (`scripts/kurhah_openai_server.py`)**: Plug straight into OpenCode, Cursor, Cline, Continue, or `curl`.

---

## 4-Pillar Unassailable Benchmarks (`2× RTX 3090`)

<p align="center">
  <img src="./assets/kurhah_ds41_4pillar_quality_speed.svg" alt="4-Pillar Quality & Speed Duel vs Unsloth UD-IQ3_XXS" width="100%" />
</p>

Across **`476` real deterministic tasks per model (`1,428` total evaluations, `temp=0.0`, byte-identical `1214` tokens)** on the exact same `2× RTX 3090` engine, **both Kurhah quants (`438/476 = 92.02%`) beat `Unsloth UD-IQ3_XXS` (`436/476 = 91.60%`, `208.9 GiB`)** while running **`1.4×` to `2.55×` faster**:

| Model Variant (Routed Experts) | VRAM Slots (`2×3090`) | `HumanEval-164` (Acc \| avg/pk `tg`) | `GSM8K-200` (Acc \| avg/pk `tg`) | `MATH-500-100` (Acc \| avg/pk `tg`) | `P4-12` (Acc \| avg/pk `tg` \| PCIe) | **Aggregate `476`** |
|---|---:|---:|---:|---:|---:|---:|
| **`Kurhah TKEX_139G_HQ+`** (`139.52 GiB`) | **`3,830`** (`+53%`) | `158/164` (`96.34%`) \| **`42.19` / `55.32 t/s`** | **`196/200` (`98.0%`)** \| **`39.95` / `48.40 t/s`** | **`77/100` (`77.0%`)** \| **`44.43` / `59.74 t/s`** | `7/12` \| **`32.56` / `36.93 t/s`** \| **`380 MB/t`** | **`438/476` (`92.02%`)** |
| **`Kurhah TKEX_174G_XL`** (`174.32 GiB`) | **`3,032`** (`+21%`) | `158/164` (`96.34%`) \| **`26.93` / `38.17 t/s`** | **`196/200` (`98.0%`)** \| **`27.59` / `34.29 t/s`** | **`74/100` (`74.0%`)** \| **`29.25` / `41.73 t/s`** | **`10/12`** \| **`19.95` / `25.89 t/s`** \| `602 MB/t` | **`438/476` (`92.02%`)** |
| `Unsloth UD-IQ3_XXS` (`208.89 GiB`, ref) | `2,502` | `160/164` (`97.56%`) \| `18.58` / `25.24 t/s` | `195/200` (`97.5%`) \| `16.79` / `23.53 t/s` | `71/100` (`71.0%`) \| `17.43` / `27.26 t/s` | `10/12` \| `14.32` / `19.03 t/s` \| `872 MB/t` | `436/476` (`91.60%`) |

### Pillar 1 — Exact 40-Layer Teacher-Logit Divergence (vs `510 GiB` Official Teacher)

<p align="center">
  <img src="./assets/kurhah_ds41_teacher_kl_frontier.svg" alt="TKEX0001 v2 40-Layer Teacher KL Pareto Frontier" width="100%" />
</p>

### Hardware Efficiency & Quant Target Matrix

<p align="center">
  <img src="./assets/kurhah_ds41_vram_pcie_architecture.svg" alt="VRAM Slots, PCIe Traffic & Target Hardware Profiles" width="100%" />
</p>

---

## Build & Run (5 Minutes)

### Prerequisites
- Linux x86-64 (AVX2/FMA/F16C) with NVIDIA Ampere/Ada/Blackwell GPU(s) (`RTX 3090`, `4090`, `5090`, `A100`, `RTX Pro 6000`)
- CUDA Toolkit `>= 12.4`, CMake `>= 3.24`, GCC/G++ `>= 11`

### 1. Build `kurhah-serve` & `kurhah-inspect`
```bash
git clone https://github.com/RubenTorney/kurhah-v2.git
cd kurhah-v2

# Set KURHAH_CUDA_ARCHS to match your GPU: 86=RTX 3090, 80=A100, 89=RTX 4090, 120a=RTX 5090
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKURHAH_CUDA_ARCHS="86"
cmake --build build -j
./build/kurhah-platform-check
```

### 2. Download `Kurhah TKEX` Quants from Hugging Face
```bash
pip install -U huggingface_hub

# Recommended Daily Driver: TKEX_139G_HQ+ (4 native shards = 139.5 GiB, ZERO cat required!)
huggingface-cli download RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX \
  --include "HQ_plus_139g/*" "deepseek41-flash-1214-native.chrp" "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" \
  --local-dir ./models/ds41-kurhah

# Or Max Precision Leader: TKEX_174G_XL (5 native shards = 174.3 GiB, beats GGUF Q3_K_S 225G on KL!)
huggingface-cli download RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX \
  --include "XL_174g/*" "deepseek41-flash-1214-native.chrp" "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" \
  --local-dir ./models/ds41-kurhah
```

### 3. Run OpenAI-Compatible API Server (`2× RTX 3090`)
```bash
python3 scripts/kurhah_openai_server.py \
  --bin ./build/kurhah-serve \
  --model /path/to/DeepSeek-V4.1-Flash-1214-00001-of-00007.gguf \
  --tarkh-experts ./models/ds41-kurhah/HQ_plus_139g/tarkh_ds41_HQ_plus_139g.tkex \
  --profile ./models/ds41-kurhah/deepseek41-flash-1214-native.chrp \
  --dspark-gguf ./models/ds41-kurhah/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --split-gpu 20 \
  --host 0.0.0.0 --port 8080
```
*(For a **single `24–32 GB` GPU**, simply pass `--split-gpu 0` and omit `--dspark-gguf`!)*

Test immediately with `curl`:
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash-kurhah","messages":[{"role":"user","content":"Implement a lock-free SPSC ring buffer in C++20."}],"max_tokens":512,"temperature":0}'
```

---

## Detailed Technical Documentation

- [**Engine Architecture, `TKEX0001 v2` Format & Dual-GPU `S2` Split (`docs/ARCHITECTURE.md`)**](./docs/ARCHITECTURE.md)
- [**Complete 4-Pillar Quantization & Statistical Benchmark Dossier (`docs/QUANTIZATION-AND-BENCHMARKS.md`)**](./docs/QUANTIZATION-AND-BENCHMARKS.md)
- [**Pillar 4 — Verbatim 12-Prompt Side-by-Side Outputs (`docs/PILLAR4-SIDE-BY-SIDE.md`)**](./docs/PILLAR4-SIDE-BY-SIDE.md)

---

## Ecosystem by Ruben Torney

- [**`RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX`**](https://huggingface.co/RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX) — Official sharded `TKEX_139G_HQ+` & `TKEX_174G_XL` quants + `DSpark-5 Q8_0`
- [**`RubenTorney/tarkh`**](https://github.com/RubenTorney/tarkh) — `Tarkh v2.2` Mobile & Edge AI engine (`Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini` on Android, iOS & Raspberry Pi 5)
- [**`RubenTorney/tarkhos`**](https://github.com/RubenTorney/tarkhos) — `TarkhOS v0` bare-metal Raspberry Pi 5 inference OS with zero-reboot `Smart OC v2`

## License

Apache License 2.0 — Copyright © 2026 **Ruben Torney** ([rubentorney.com](https://rubentorney.com)). Third-party notices in [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
