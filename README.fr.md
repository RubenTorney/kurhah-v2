<p align="center">
  <img src="./assets/kurhah_ds41_hero_banner.svg" alt="Kurhah v2 — Moteur CUDA simplifié DeepSeek-V4.1-Flash-1214 + TKEX0001 v2" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX"><img src="https://img.shields.io/badge/Hugging_Face-Quants_DeepSeek--V4.1_TKEX-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Quants HF" /></a>
  <a href="https://github.com/RubenTorney/kurhah-v2/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/Release-v0.1.0_DeepSeek_Uniquement-18181B?style=for-the-badge" alt="Release v0.1.0" /></a>
  <a href="https://github.com/RubenTorney/tarkh"><img src="https://img.shields.io/badge/Mobile_&_Pi_5-Tarkh_v2.2-27272A?style=for-the-badge" alt="Tarkh v2.2" /></a>
  <a href="#benchmarks-4-piliers-inattaquables-2-rtx-3090"><img src="https://img.shields.io/badge/2x_RTX_3090-44.4_t/s_(59.7_pic)_·_2.55x-2D6A4F?style=for-the-badge" alt="44.4 tok/s" /></a>
</p>

*Read in English: [README.md](./README.md)*

# Kurhah v2 (`v0.1.0`) — Moteur CUDA dédié `DeepSeek-V4.1-Flash-1214`

> **Par [Ruben Torney](https://rubentorney.com)** · Version publique simplifiée et épurée de **Kurhah v2**, dédiée exclusivement à l'inférence haute performance de **`DeepSeek-V4.1-Flash-1214`** et de mes quants **`TKEX0001 v2` Permuted-RHT TVQ** ([`RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX`](https://huggingface.co/RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX)).

Sur `2× RTX 3090` (`48 Go` VRAM), **mes deux quants maison `Kurhah TKEX` battent `Unsloth UD-IQ3_XXS` (`208.9 GiB`) sur l'ensemble des `476` tâches réelles (`438/476 = 92.02%` vs `436/476 = 91.60%`)**, tout en pesant **`-34.6` à `-69.4 GiB` de moins** et en tournant **`1.4×` à `2.55×` plus vite** (jusqu'à **`59.74 tok/s` en pic** sur `MATH-500` !).

---

## Benchmarks 4-Piliers inattaquables (`2× RTX 3090`)

<p align="center">
  <img src="./assets/kurhah_ds41_4pillar_quality_speed.svg" alt="Duel Qualité & Vitesse 4-Piliers contre Unsloth UD-IQ3_XXS" width="100%" />
</p>

| Variante (`476` tâches déterministes `temp=0.0`) | Taille Experts | Slots VRAM (`2×3090`) | `HumanEval-164` | `GSM8K-200` | `MATH-500-100` | `P4-12` | Débit réel (`avg / pic`) | **Total `476`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kurhah TKEX_139G_HQ+`** *(Recommandé)* | **`139.52 GiB`** (`4` shards) | **`3,830`** (`+53%`) | `158/164` (`96.3%`) | **`196/200` (`98.0%`)** | **`77/100` (`77.0%`, `+6 pts`)** | `7/12` | **`40–44.4` / `59.7 t/s`** (`2.55×`) | **`438/476` (`92.02%`)** |
| **`Kurhah TKEX_174G_XL`** *(Précision max)* | **`174.32 GiB`** (`5` shards) | **`3,032`** (`+21%`) | `158/164` (`96.3%`) | **`196/200` (`98.0%`)** | **`74/100` (`74.0%`, `+3 pts`)** | **`10/12`** | **`27–29.3` / `41.7 t/s`** (`1.68×`) | **`438/476` (`92.02%`)** |
| `Unsloth UD-IQ3_XXS` *(réf.)* | `208.89 GiB` | `2,502` | `160/164` (`97.6%`) | `195/200` (`97.5%`) | `71/100` (`71.0%`) | `10/12` | `14.3–18.6` / `27.3 t/s` | `436/476` (`91.60%`) |

<p align="center">
  <img src="./assets/kurhah_ds41_teacher_kl_frontier.svg" alt="Frontière de Pareto KL 40 couches" width="100%" />
</p>

<p align="center">
  <img src="./assets/kurhah_ds41_vram_pcie_architecture.svg" alt="Efficacité VRAM, trafic PCIe et cibles matérielles" width="100%" />
</p>

---

## Compilation & Lancement rapide

```bash
# 1. Compiler kurhah-serve (86=RTX 3090, 80=A100, 89=RTX 4090, 120a=RTX 5090)
git clone https://github.com/RubenTorney/kurhah-v2.git
cd kurhah-v2
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKURHAH_CUDA_ARCHS="86"
cmake --build build -j

# 2. Télécharger TKEX_139G_HQ+ (4 shards natifs, ZÉRO concaténation cat requise !)
huggingface-cli download RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX \
  --include "HQ_plus_139g/*" "deepseek41-flash-1214-native.chrp" "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" \
  --local-dir ./models/ds41-kurhah

# 3. Lancer le serveur OpenAI :8080 (2x RTX 3090, prêt pour OpenCode / Cursor / Cline)
python3 scripts/kurhah_openai_server.py \
  --bin ./build/kurhah-serve \
  --model /chemin/vers/DeepSeek-V4.1-Flash-1214-00001-of-00007.gguf \
  --tarkh-experts ./models/ds41-kurhah/HQ_plus_139g/tarkh_ds41_HQ_plus_139g.tkex \
  --profile ./models/ds41-kurhah/deepseek41-flash-1214-native.chrp \
  --dspark-gguf ./models/ds41-kurhah/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --split-gpu 20 --port 8080
```

## Documentation détaillée
- [Architecture du moteur, format `TKEX0001 v2` & Dual-GPU `S2`](./docs/ARCHITECTURE.md)
- [Dossier complet 4-Piliers (KL 40L, Benchmarks, McNemar & Cibles)](./docs/QUANTIZATION-AND-BENCHMARKS.md)
- [Pilier 4 — Réponses intégrales côte à côte des 12 prompts](./docs/PILLAR4-SIDE-BY-SIDE.md)

## Écosystème par Ruben Torney
- [**`RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX`**](https://huggingface.co/RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX) — Quants shardés natifs `TKEX_139G_HQ+` & `TKEX_174G_XL` + `DSpark-5 Q8_0`
- [**`RubenTorney/tarkh`**](https://github.com/RubenTorney/tarkh) — `Tarkh v2.2` moteur Mobile & Edge AI (`Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini` sur Android, iOS & Raspberry Pi 5)
- [**`RubenTorney/tarkhos`**](https://github.com/RubenTorney/tarkhos) — `TarkhOS v0` OS bare-metal Raspberry Pi 5 avec `Smart OC v2` sans reboot

## Licence
Apache License 2.0 — Copyright © 2026 **Ruben Torney** ([rubentorney.com](https://rubentorney.com)). Notices tierces dans [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
