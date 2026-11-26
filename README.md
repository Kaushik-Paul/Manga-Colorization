---
title: Manga Colorization
emoji: 🎨
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: main/app.py
pinned: false
---

# Manga Colorization

Reference-guided manga colorization: upload a ZIP/CBZ of grayscale pages and get back a ZIP/CBZ
of colored pages, with each character's colors kept consistent across pages. The target is
100–200 pages/day on a private Hugging Face ZeroGPU Space (PRO quota).

**Current stage: feasibility probe.** The model is [Cobra](https://github.com/zhuang2002/Cobra)
(Apache-2.0), served from a minimal Gradio app so we can measure quality and real ZeroGPU cost
before building the ZIP pipeline. See [FEASIBILITY.md](FEASIBILITY.md) for the model comparison
and test protocol, and [PLAN.md](PLAN.md) for the full product plan.

## Project layout

```
manga-colorization/
├── main/                       # All application code (this is what the Space runs)
│   ├── app.py                  # Gradio app (ZeroGPU probe; API: /colorize_pages)
│   ├── config.py               # Settings from env vars
│   ├── archive.py              # Safe ZIP/CBZ reading, natural page order
│   ├── references.py           # Detect already-colored pages (reference candidates)
│   ├── colorizer/
│   │   ├── base.py             # Backend-neutral types (swap models behind this)
│   │   ├── cobra.py            # Cobra backend (port of upstream inference)
│   │   ├── cobra_utils.py      # Upstream helpers (Apache-2.0)
│   │   └── assets/prompt_tensor/  # Cobra's precomputed prompt embeddings
│   ├── vendor/diffusers/       # Cobra's diffusers fork (Apache-2.0), see vendor/README.md
│   └── scripts/
│       ├── prepare_test_set.py # Split ZIP/CBZ into pages/ + refs/ (colored covers)
│       ├── deploy_space.py     # Create/update the PRIVATE ZeroGPU Space
│       └── benchmark.py        # Call the Space on real pages, record time/quota forecast
├── manga_testing/              # Test pages and reference images (gitignored)
├── output/                     # Smoke/benchmark outputs (gitignored)
├── requirements.txt            # Space runtime deps (CUDA torch)
├── pyproject.toml / uv.lock    # Local tooling deps only (no torch)
├── FEASIBILITY.md              # Options, decision, test protocol, results
└── PLAN.md                     # Full product/test plan
```

## Setup

```bash
uv sync                       # local tooling only: deploy + benchmark (no torch)
cp .env.example .env          # set HF_SPACE_ID (HF_TOKEN optional if `hf auth login` was done)
```

## Feasibility workflow

Models never run on the local machine; all inference happens on the ZeroGPU Space.

```bash
# Split archives into pages/ and refs/ (colored covers become references)
uv run python -m main.scripts.prepare_test_set manga_testing/*.zip manga_testing/*.cbz

# T1: deploy the private ZeroGPU Space
uv run python -m main.scripts.deploy_space --repo-id <user>/manga-colorization-probe

# T2-T4: benchmark on your pages (each run spends ZeroGPU quota)
uv run python -m main.scripts.benchmark \
  --pages manga_testing/<series>/<chapter> --refs manga_testing/<series>/refs \
  --limit 8 --chunk-size 4 --steps 10 --top-k 3
```

Outputs land in `output/benchmarks/<timestamp>/`: colored pages (`<page>.png` is the raw model
output; `<page>_detail.png` keeps the original line art and text at full resolution and takes
only color from the model), `results.json`, and `summary.md` with a daily-quota forecast.

## Licensing

- Cobra code and weights: Apache-2.0. Vendored copies are in `main/vendor/` and
  `main/colorizer/cobra_utils.py`.
- Base model PixArt-α (PixArt-alpha/PixArt-XL-2-1024-MS): CreativeML OpenRAIL++-M, which has use restrictions.
- Manga pages and reference images you process are your responsibility; keep the Space private.
