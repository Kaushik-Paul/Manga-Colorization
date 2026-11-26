---
title: Manga Colorizer
emoji: 🎨
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: main/app.py
pinned: false
---

# Manga Colorizer

Upload a ZIP/CBZ of grayscale manga pages and get back the same archive, colored. The output
keeps the exact file name (brackets, unicode and all), every entry name, the page order and any
non-image files such as `ComicInfo.xml`. Pages that are already in color (like the cover) are
kept byte for byte and guide the colors, so characters keep their hair and outfit colors across
pages.

It runs on a Hugging Face ZeroGPU Space (PRO quota, about 2.9 GPU-seconds per page, so roughly
600–700 pages a day) with Google Cloud Storage for uploads, results and job state. Nothing
costs money beyond the HF PRO subscription and the GCS free tier. The model is
[Cobra](https://github.com/zhuang2002/Cobra) (Apache-2.0); [FEASIBILITY.md](FEASIBILITY.md)
explains the model choice and records every quality and speed experiment.

## Using the app

1. Open the Space and enter the password. The device stays signed in for 30 days.
2. Drop one or more `.zip`/`.cbz` files. The panel shows the page count and an estimated GPU time.
3. Optionally adjust:
   - **Color boost:** Off, Subtle (the default) or Medium.
   - **Background variety:** colors from a generic scene library.
   - **Carry colors from page to page:** experimental, off by default.
4. Press **Start colorizing**. You can close the tab; the job runs on the server.
5. When the card says **Done**, use **Download** (same name as the upload) or **Preview**. Preview
   shows each page next to its original with a slider.

Jobs survive closed tabs, other devices and Space restarts. Each batch of 4 pages is
checkpointed, so an interrupted job continues where it stopped. When the daily GPU quota runs
out, the job pauses and continues by itself after the reset. Files are deleted from the bucket
after 30 days.

## How it works

```
browser ──upload──▶ Space (Gradio, CPU) ──raw archive──▶ GCS  colorization/raw/<job>/<name>
                       │  background worker: 4 pages per GPU call
                       │  └─ calls the Space's own /gpu_handoff with HF_TOKEN
                       │     (so ZeroGPU bills the owner's PRO quota, not the anonymous one)
                       ├─ checkpoints ─▶ GCS  colorization/jobs/<job>/chunks/<n>.zip
                       └─ result ──────▶ GCS  colorization/colored/<job>/<name>
browser ◀── signed download link (exact file name) ──────────┘
```

Per page the model colors a 704×928-class version guided by the colored references (plus a
generic scene library for background variety). The final page then takes line art, text and
screentone from the original at full resolution and only color from the model.

## GPU quota

The status bar shows the real ZeroGPU quota left today, the same number as
huggingface.co/settings/billing (all your Spaces included), read with `HF_TOKEN` from the
Hub's billing usage stream (`main/quota.py`). The worker re-reads it before and after each job
and every minute while running, and pauses a job `GPU_QUOTA_RESERVE_MINUTES` before the quota
runs out (past zero ZeroGPU can bill prepaid credits), continuing after the daily reset. That
endpoint isn't a documented API: if it can't be read, the pill is hidden and the worker falls
back to a rolling 24 h budget of its own measured use.

## Space secrets

| Secret | What |
|---|---|
| `APP_PASSWORD` | Password for the app. Without it nobody can log in (fails closed). Changing it signs everyone out. |
| `HF_TOKEN` | Owner's token. Background jobs use it to call the Space's own GPU endpoint |
| `GCP_SERVICE_ACCOUNT_BASE64` | Base64 of the JSON key of a service account with `roles/storage.objectAdmin` on this bucket only |
| `GCP_BUCKET_NAME` | This project's own bucket; everything lives under `colorization/` |

The bucket is `us-east1`, Standard class (free-tier region), with a lifecycle rule that deletes
objects 30 days after upload and soft delete turned off (soft-deleted bytes are billed).

Optional variables (defaults in `main/config.py`): `GPU_QUOTA_RESERVE_MINUTES` (3),
`DAILY_GPU_BUDGET_MINUTES` (36, fallback only),
`MAX_PAGES_PER_CALL` (4), `MAX_UPLOAD_MB` (1024), `STORAGE_PREFIX` (`colorization`).

## Project layout

```
manga-colorization/
├── main/                       # Everything the Space runs
│   ├── app.py                  # Gradio app: login, uploads, job list, preview, hidden APIs
│   ├── gpu.py                  # Model, color library, caches, the @spaces.GPU function, handoff
│   ├── gpu_client.py           # How background jobs reach the GPU (self-call with HF_TOKEN)
│   ├── jobs.py                 # Job store + worker: checkpoints, resume, quota/budget guards
│   ├── storage.py              # GCS / local-folder storage, exact names, signed URLs
│   ├── auth.py                 # Password, signed sessions, internal API key, login rate limit
│   ├── archive.py              # Safe ZIP/CBZ reading, natural page order
│   ├── references.py           # Detect already-colored pages
│   ├── probe.py                # Hidden /colorize_pages API for benchmarks
│   ├── ui_render.py / ui_assets.py   # Job cards, status bar, theme, CSS, page script
│   ├── colorizer/              # Cobra backend, post-processing, color library
│   ├── vendor/diffusers/       # Cobra's diffusers fork (Apache-2.0)
│   └── scripts/                # deploy, benchmark, compare, ui_dev, library generation
├── tests/                      # pytest (CPU only, no model)
├── FEASIBILITY.md              # Model choice and all experiment results
└── PLAN.md                     # Original product plan
```

## Development

Models never run on the local machine. Everything below is CPU-only.

```bash
uv sync                                   # local tooling (no torch)
cp .env.example .env                      # HF_SPACE_ID, APP_PASSWORD, GCP_* (see .env.example)
uv run pytest                             # unit tests with a fake GPU and folder storage
uv run python -m main.scripts.ui_dev      # the real UI with a fake colorizer, password "dev"
uv run python -m main.scripts.deploy_space   # upload main/ to the Space
uv run python -m main.scripts.benchmark --pages <dir> --refs <dir>   # spends GPU quota
```

## Licensing

- Cobra code and weights: Apache-2.0. Vendored copies are in `main/vendor/` and
  `main/colorizer/cobra_utils.py`.
- Base model PixArt-α (PixArt-alpha/PixArt-XL-2-1024-MS): CreativeML OpenRAIL++-M, which has use restrictions.
- Color library images: generated with FLUX.2 [klein] 4B (Apache-2.0), see
  `main/colorizer/assets/library/library.json`.
- You are responsible for the manga you process.
