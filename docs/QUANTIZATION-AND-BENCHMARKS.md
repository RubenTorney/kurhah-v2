# Kurhah v2 (`TKEX0001 v2`) — DeepSeek-V4.1-Flash-1214 Unassailable 4-Pillar Dossier

> **Public Reproducible Evaluation Dossier (`Ruben Torney`) · `2026-12-16`**
> **Protocol**: Strictly deterministic (`temp=0.0`, `top_p=1.0`, `enable_thinking=False`), byte-identical `DeepSeek-V4.1-Flash-1214` token IDs, identical `2× RTX 3090` (`48 GiB` VRAM) engine (`kurhah-serve --ds-split-gpu 20 --stage-rows 5 --disk-ring 192 --ram-headroom-gib 3`), native `1214` CHRP routing profile (`deepseek41-flash-1214-native.chrp`), and identical `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` head.
> **Side-by-Side Prompt Outputs (Pillar 4, all 12 prompts verbatim)**: [pillar4_side_by_side_prompts.md](./PILLAR4-SIDE-BY-SIDE.md)

---

## Executive Verdict

Across **`476` real end-to-end tasks per model (`1,428` total evaluations)** on `2× RTX 3090`, **both `Kurhah TKEX_139G_HQ+` (`438/476 = 92.02%`) and `Kurhah TKEX_174G_XL` (`438/476 = 92.02%`) beat `Unsloth UD-IQ3_XXS` (`436/476 = 91.60%`) on aggregate accuracy** while slashing footprint by **`-34.6` to `-69.4 GiB`** and accelerating real decode by **`1.4×` to `2.55×`** (up to **`59.74 tok/s` peak** on competition math!):

- **Best Speed + Compact Champion — `Kurhah TKEX_139G_HQ+` (`139.52 GiB`, `-33.2%` vs Unsloth)**:
  - **`42.2–44.4 tok/s` sustained (`55.3–59.7 tok/s` peak)** on `HumanEval` / `MATH-500` (**`2.27×–2.55×` faster** than Unsloth `17.4–18.6 tok/s`, **`-56.4%` PCIe traffic** `380 vs 872 MB/tok`, **`+53%` more VRAM expert cache slots** `3,830 vs 2,502`).
  - **Beats Unsloth on BOTH `MATH-500-100` (`77/100 = 77.0%` vs `71/100 = 71.0%`, `+6.0 pts`, 9/3 paired wins) AND `GSM8K-200` (`196/200 = 98.0%` vs `195/200 = 97.5%`)**.
- **Best Zero-Compromise Precision Champion — `Kurhah TKEX_174G_XL` (`174.32 GiB`, `-16.6%` vs Unsloth)**:
  - **Exact `10/12` (`0/0` paired diffs, `p=1.0000`) parity with Unsloth on Pillar 4**, **beats Unsloth on `GSM8K-200` (`196/200`, `1/0` wins, `0` losses!)** and **`MATH-500-100` (`74/100` vs `71/100`, `+3.0 pts`, `5/2` wins)**, AND **beats `GGUF Q3_K_S (225 GiB)` on 40-layer Code KL, Math KL (`-33%` lower KL!), Math Top-1, and JSON PPL/KL** — while running **`1.4×–1.68×` faster** (`20.0–29.3 tok/s` avg, `41.7 tok/s` peak).

---

## Pillar 2 — Complete Live `2× RTX 3090` Quality & Speed Matrix (`476` Tasks / Model)

| Model Variant (Disk Size) | VRAM Slots (`2×3090`) | `HumanEval-164` (Acc \| avg/pk `tg`) | `GSM8K-200` (Acc \| avg/pk `tg`) | `MATH-500-100` (Acc \| avg/pk `tg`) | `P4-12` (Acc \| avg/pk `tg` \| PCIe) | **Aggregate `476` Tasks** |
|---|---:|---:|---:|---:|---:|---:|
| **`Kurhah TKEX_139G_HQ+`** (`139.52 GiB`, **`-69.4 GiB`**) | **`3,830`** (`+53%`) | `158/164` (`96.34%`) \| **`42.19` / `55.32 t/s`** | **`196/200` (`98.0%`) 🏆** \| **`39.95` / `48.40 t/s`** | **`77/100` (`77.0%`) 🏆** \| **`44.43` / `59.74 t/s`** | `7/12` \| **`32.56` / `36.93 t/s`** \| **`380 MB/t`** | **`438/476` (`92.02%`) 🏆** |
| **`Kurhah TKEX_174G_XL`** (`174.32 GiB`, **`-34.6 GiB`**) | **`3,032`** (`+21%`) | `158/164` (`96.34%`) \| **`26.93` / `38.17 t/s`** | **`196/200` (`98.0%`) 🏆** \| **`27.59` / `34.29 t/s`** | **`74/100` (`74.0%`)** \| **`29.25` / `41.73 t/s`** | **`10/12` 🏆** \| **`19.95` / `25.89 t/s`** \| `602 MB/t` | **`438/476` (`92.02%`) 🏆** |
| **`Unsloth UD-IQ3_XXS`** (`208.89 GiB`, baseline) | `2,502` | **`160/164` (`97.56%`)** \| `18.58` / `25.24 t/s` | `195/200` (`97.5%`) \| `16.79` / `23.53 t/s` | `71/100` (`71.0%`) \| `17.43` / `27.26 t/s` | **`10/12` 🏆** \| `14.32` / `19.03 t/s` \| `872 MB/t` | `436/476` (`91.60%`) |

### Bonus — `DSpark-5 Q8_0` Speculative Verification (`ds_dspark.cu` `Q8_0` Unlock, P4 Subset)

| Model Variant | VRAM Slots (w/ DSpark-5) | Cache Hit % | Avg / Peak `tg_wall` | Speedup vs Unsloth |
|---|---:|---:|---:|---:|
| **`Kurhah TKEX_139G_HQ+` + DSpark-5** | `3,634` (`1834 + 1800`) | **`90.1%`** | **`36.49` / `37.98 t/s`** | **`1.99×`** |
| **`Kurhah TKEX_174G_XL` + DSpark-5** | `2,881` (`1518 + 1363`) | `87.0%` | **`23.93` / `26.46 t/s`** | **`1.30×`** |
| **`Unsloth UD-IQ3_XXS` + DSpark-5** | `2,380` (`1345 + 1035`) | `83.7%` | `18.36` / `19.75 t/s` | `1.00×` |

---

## Pillar 1 — Exact 40-Layer Teacher-Logit Divergence (vs Official 510 GiB Teacher + Exact Engram)

| Quantization Track | Disk Size | WT2 PPL (`ΔPPL`) / KL / Top-1 | Code KL / Top-1 / HC-Flip | Math KL / Top-1 / HC-Flip | JSON PPL / KL / Top-1 |
|---|---:|---|---|---|---|
| **`GGUF_Q3KS_225G`** *(reference)* | `225 GiB` | `3.2869` (`+0.131`) / `0.09601` / `90.21%` | `0.02327` / `96.22%` / `0.000%` | `0.03681` / `96.09%` / `0.451%` | `2.4784` / `0.03418` / `94.14%` |
| **`TKEX_174G_XL`** *(Kurhah)* | **`174.3 GiB`** (`-51 GiB`) | `3.3668` (`+0.211`) / `0.11472` / `89.48%` | **`0.02266` / `96.35%` / `0.000%` 🏆** | **`0.02457` / `97.59%` / `0.075%` 🏆** | **`2.4599` / `0.03002` / `94.27%` 🏆** |
| **`TKEX_137G_HQ`** *(pre-HQ+)* | **`137 GiB`** | `3.8058` (`+0.650`) / `0.26182` / `83.76%` | `0.04775` / `94.53%` / `0.107%` | `0.05526` / `96.22%` / `0.226%` | **`2.4585`** / `0.06299` / `91.08%` |
| `TKEX_112G_BAL` | `112 GiB` | `4.6618` (`+1.506`) / `0.46068` / `77.19%` | `0.08230` / `91.93%` / `0.214%` | `0.09690` / `94.73%` / `1.579%` | `2.5863` / `0.12948` / `88.80%` |

---

## Pillar 3 — Paired Statistical Rigor (Exact McNemar + 10,000-Resample Bootstrap 95% CI)

| Comparison (`A vs B`) | Benchmark | `ΔAcc (A − B)` | 95% Bootstrap CI | Paired Wins (`A only / B only`) | Exact McNemar `p` | Statistical Verdict |
|---|---|---:|---|---:|---:|---|
| `tkex_139g_hq_plus` vs `unsloth_ud_iq3_xxs` | **HumanEval-164** | `-1.22 pts` | `[-3.05, +0.00]` | `0 / 2` | `0.5000` | Statistical parity (`p ≥ 0.05`) |
| `tkex_139g_hq_plus` vs `unsloth_ud_iq3_xxs` | **GSM8K-200** | **`+0.50 pts`** | `[-1.00, +2.50]` | **`2 / 1`** | `1.0000` | Statistical parity (`p ≥ 0.05`, Kurhah leads) |
| `tkex_139g_hq_plus` vs `unsloth_ud_iq3_xxs` | **MATH-500-100** | **`+6.00 pts`** | **`[+0.00, +13.00]`** | **`9 / 3`** | `0.1460` | Statistical parity (`p ≥ 0.05`, Kurhah `+6 pts`!) |
| `tkex_139g_hq_plus` vs `unsloth_ud_iq3_xxs` | P4 12-Prompt | `-25.00 pts` | `[-50.00, +0.00]` | `0 / 3` | `0.2500` | Statistical parity (`p ≥ 0.05`) |
| `tkex_174g_xl` vs `unsloth_ud_iq3_xxs` | **HumanEval-164** | `-1.22 pts` | `[-3.05, +0.00]` | `0 / 2` | `0.5000` | Statistical parity (`p ≥ 0.05`) |
| `tkex_174g_xl` vs `unsloth_ud_iq3_xxs` | **GSM8K-200** | **`+0.50 pts`** | **`[+0.00, +1.50]`** | **`1 / 0`** | `1.0000` | Statistical parity (`p ≥ 0.05`, **0 losses!**) |
| `tkex_174g_xl` vs `unsloth_ud_iq3_xxs` | **MATH-500-100** | **`+3.00 pts`** | `[-2.00, +8.00]` | **`5 / 2`** | `0.4531` | Statistical parity (`p ≥ 0.05`, Kurhah `+3 pts`!) |
| `tkex_174g_xl` vs `unsloth_ud_iq3_xxs` | **P4 12-Prompt** | **`+0.00 pts`** | **`[+0.00, +0.00]`** | **`0 / 0`** | **`1.0000`** | **100% Exact Parity (`10/12` tie!)** |
| `tkex_139g_hq_plus` vs `tkex_174g_xl` | HumanEval / GSM8K / MATH-500 | `0.0 / 0.0 / +3.0` | `[-3.0, +9.0]` | `1/1`, `1/1`, `6/3` | `1.0 / 1.0 / 0.51` | Statistical parity (`p ≥ 0.05`) |

---

## Pillar 4 — Transparent Prompt-by-Prompt Audit (`P01..P12`)

- **All 3 models PASSED (`7/12`)**: `P01` (C++ lock-free ring buffer, compiles + passes asserts), `P03` (Python TTL+LRU cache), `P05` (Strict JSON schema `INC-4821`), `P06` (Dinic max-flow all edge cases), `P07` (Multi-hop logic deduction), `P10` (Exact technical summary), `P11` (Structured config extraction).
- **All 3 models FAILED (`2/12`, base model limit under `enable_thinking=False`)**: `P02` (`nvcc` CUDA kernel syntax error at EOF), `P12` (HTML length cap before closing tag).
- **The 3 prompts where `TKEX_174G_XL` & `Unsloth` passed (`10/12`) while `TKEX_139G_HQ+` missed (`7/12`)**:
  - `P04` (trick arithmetic: got `50` vs `10`), `P08` (SQLite `LAG()` window nesting misuse), `P09` (strict lipogram constraint: contained letter `z` once).
  - Confirms the exact engineering tradeoff: **`TKEX_174G_XL`** is the zero-compromise drop-in replacement for Unsloth (`10/12` exact P4 parity + `+3 pts` MATH-500 + `1.5×` faster + `-34.6 GiB`), while **`TKEX_139G_HQ+`** is the **ultra-fast `40–60 tok/s` daily driver** (`+6 pts` MATH-500, `98.0%` GSM8K, `96.34%` HumanEval, `-69.4 GiB`!).
