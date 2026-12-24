# Cyrillic Handwriting Diffusion

[![CI](https://github.com/Apartman36/cyrillic-handwriting-diffusion/actions/workflows/ci.yml/badge.svg)](https://github.com/Apartman36/cyrillic-handwriting-diffusion/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Apartman36/cyrillic-handwriting-diffusion/badge)](https://scorecard.dev/viewer/?uri=github.com/Apartman36/cyrillic-handwriting-diffusion)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/Apartman36/cyrillic-handwriting-diffusion)](https://github.com/Apartman36/cyrillic-handwriting-diffusion/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Local, end-to-end Python pipeline for generating Russian cursive handwriting with a word-level diffusion model and compositing full pages onto ruled notebook paper.

Runs on consumer GPUs (under 1.5 GB VRAM for fine-tuning and under 1 GB VRAM for inference), with zero cloud dependencies and modular CLI entry points for every stage:

1. **Line slicing (`chw-slice-lines`):** auto-orients EXIF photos, deskews notebook pages via horizontal projection variance, isolates blue ballpoint ink (filtering red margin rules), and exports line crops.
2. **Batch VLM OCR (`chw-transcribe`):** builds numbered contact sheets and queries any local OpenAI-compatible vision server (`llama-server`, LM Studio, vLLM) with atomic disk caching.
3. **DP word segmentation (`chw-prepare`):** strips rules and speckles, then aligns words to reviewed line transcripts via dynamic programming to produce `train.json` and `validation.json`.
4. **Personalization (`chw-personalize`):** warm-start fine-tunes the pretrained Russian v9 diffusion UNet (`v9pre_fp16.pt`) on reviewed word crops with optional width normalization and ink-weighted MSE loss.
5. **Word synthesis (`chw-generate`):** generates cursive word masks using fast 32-step deterministic DDIM or 1000-step ancestral DDPM with classifier-free guidance (CFG).
6. **Page compositing (`chw-render`):** wraps and hyphenates Russian text (`pyphen`), blending neural word masks (with Marck Script fallback) via multiply compositing onto procedural ruled paper or custom scans.
7. **A/B evaluation (`chw-compare`):** renders side-by-side contact sheets comparing checkpoints or sampling schedules on fixed words.

## Visual Demos

Generated from the public upstream base weights (`v9pre_fp16.pt`), original CC0 Russian text, and the built-in procedural ruled-paper generator:

### Composed Notebook Page (`docs/assets/demo_page.jpg`)

![Synthetic Cyrillic notebook page](docs/assets/demo_page.jpg)

### 32-Step DDIM vs. 1000-Step Ancestral Sampling (`docs/assets/sampling_comparison.png`)

![32-step DDIM vs 1000-step ancestral comparison](docs/assets/sampling_comparison.png)

## Architecture

The core model (`src/cyrillic_handwriting/model.py`) is a 2D UNet operating on `64 x 288` word canvases, adapted from [Levos06/handwriting-diffusion](https://github.com/Levos06/handwriting-diffusion/tree/3f65c0fee358b5de313aa45f8b78e82db853d7d4):

- **Dual conditioning:** concatenates a rendered printed glyph strip (`co`) along the channel dimension and cross-attends to Transformer-encoded character embeddings (`ids`, 91-symbol Cyrillic and punctuation vocabulary).
- **Monotonic spatial alignment:** cross-attention layers (`XA` at `ds=8` and `ds=4`) add 1D sinusoidal horizontal positional encodings and a learnable quadratic monotonic bias tying column `j` to expected character index `(j * ds) / 19`.
- **Cosine diffusion schedule:** `T = 1000` steps with classifier-free guidance (`PDROP = 0.1`, default inference `guidance = 2.1`).
- **Safety defaults:** checkpoints load with `weights_only=True`, base weight downloads verify pinned SHA-256 digests, and manifest/index file lookups enforce base-directory path containment.

## Benchmarks (NVIDIA RTX 5060 Ti 16 GB, BF16 Autocast)

| Task | Settings | Wall Time | Peak VRAM |
| --- | --- | --- | --- |
| Warm-start fine-tuning (240 steps) | `batch=4`, `lr=2e-5` | ~13 s | ~980 MiB |
| Extended fine-tuning (1200 steps) | `batch=6`, `lr=9e-6`, `ink-weight=1.5` | ~77 s | ~1.43 GiB |
| Word generation (32-step DDIM) | `batch=8`, CFG `2.1` | ~0.2 s / word | ~700 MiB |
| Word generation (1000-step ancestral) | `batch=16`, CFG `2.1` | ~6.4 s / word | ~950 MiB |

## Quickstart

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[train]"
```

For CPU-only development and unit testing:

```bash
pip install -e ".[dev]"
```

### 2. Download Pretrained Base Weights

The pretrained Russian checkpoint (`v9pre_fp16.pt`, ~18.3 MB) is not stored in git. Download and verify its SHA-256 checksum:

```bash
python scripts/download_base_weights.py --out models/v9pre_fp16.pt
```

### 3. Generate Words & Render a Notebook Page

```bash
# Synthesize word masks (32-step deterministic DDIM)
chw-generate input.txt \
  --checkpoint models/v9pre_fp16.pt \
  --out generated_words \
  --steps 32 \
  --batch 16

# Composite onto procedural ruled notebook paper
chw-render input.txt \
  --words generated_words \
  --natural-proportions \
  --out rendered_page.jpg
```

For maximum stroke continuity at the cost of slower sampling, pass `--ancestral` (1000-step DDPM):

```bash
chw-generate input.txt \
  --checkpoint models/v9pre_fp16.pt \
  --out generated_words \
  --ancestral \
  --batch 16
```

## Personalizing on Your Own Handwriting

```bash
# 1. Deskew and slice photographed notebook pages
chw-slice-lines --samples samples/ --out dataset/ --preview

# 2. Run local VLM OCR against any OpenAI-compatible vision server
chw-transcribe \
  --endpoint http://127.0.0.1:1234/v1 \
  --model qwen3-vl-8b-instruct \
  --manifest dataset/manifest.csv

# 3. Review transcripts in dataset/reviewed_lines.tsv, then segment word crops
chw-prepare \
  --dataset-dir dataset/ \
  --val-pages p03 \
  --reject-file reject_list.txt

# 4. Warm-start fine-tune on your segmented word pairs
chw-personalize \
  --dataset-dir dataset/words \
  --init models/v9pre_fp16.pt \
  --out models/personalized.pt \
  --steps 600 \
  --batch 6 \
  --lr 1e-5 \
  --normalize-width \
  --ink-weight 1.5

# 5. Visually compare base vs. personalized checkpoints
chw-compare \
  --ckpt-a models/v9pre_fp16.pt \
  --ckpt-b models/personalized.pt \
  --label-a "Base v9pre" \
  --label-b "Personalized" \
  --words диффузия рукопись нейросеть тетрадь \
  --out comparison.png
```

## Development & Tests

All unit tests run offline on CPU with synthetic data and mocks:

```bash
python -m compileall -q src scripts tests
ruff check .
pytest -v
```

## Security

See [.github/SECURITY.md](.github/SECURITY.md) for the security model and private vulnerability reporting process.

## Licensing & Attribution

- Original code in this repository is licensed under the **MIT License** (`LICENSE`).
- `src/cyrillic_handwriting/model.py` and `charset.json` are adapted from `Levos06/handwriting-diffusion` (MIT License, Copyright (c) 2026 Lev Ossadtchi).
- `assets/fonts/MarckScript-Regular.ttf` is distributed unmodified under the **SIL Open Font License 1.1** (`assets/fonts/MarckScript-OFL.txt`) and remains under SIL OFL 1.1.

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for complete license notices.
