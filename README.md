# Manga Colorizer

Upload a ZIP/CBZ of grayscale manga pages and get back the same archive, colored. The output
keeps the exact file name (brackets, unicode and all) with ` (colored)` added before the
extension, so `[Group] Title v01.cbz` downloads as `[Group] Title v01 (colored).cbz`. It also
keeps every entry name, the page order and any non-image files such as `ComicInfo.xml`. Pages
that are already in color (like the cover) are kept byte for byte and guide the colors, so
characters keep their hair and outfit colors across pages.

It runs on a Hugging Face ZeroGPU Space (PRO quota, about 2.9 GPU-seconds per page, so roughly
600–700 pages a day) with Google Cloud Storage for uploads, results and job state. Nothing
costs money beyond the HF PRO subscription and the GCS free tier. The model is
[Cobra](https://github.com/zhuang2002/Cobra) (Apache-2.0); [QUALITY.md](QUALITY.md) records the
model choice and the quality and speed decisions.

## Using the app

1. Open the Space and enter the password. The device stays signed in for 30 days.
2. Drop one or more `.zip`/`.cbz` files. The panel shows the page count and an estimated GPU time.
3. Optionally adjust:
   - **Color boost:** Off, Subtle (the default) or Medium.
   - **Background variety:** colors from a generic scene library. Off by default: it adds stray
     cyan, green and yellow. Archives without colored pages always use the library.
   - **Carry colors from page to page:** experimental, off by default.
4. Press **Start colorizing**. You can close the tab; the job runs on the server.
5. When the card says **Done**, use **Download** (the upload's name plus ` (colored)`) or
   **Preview**. Preview shows each page next to its original with a slider.

Jobs survive closed tabs, other devices and Space restarts. Each batch of 16 pages is
checkpointed, so an interrupted job continues where it stopped. When the daily GPU quota runs
out, the job pauses and continues by itself after the reset. **Pause** stops a job after the
current batch and **Resume** continues it. A paused (or quota-waiting) job offers **Download so
far**: the same archive with the finished pages colored and the rest left as they were, so no
page is missing. Finishing the job replaces it with the full archive. Files are deleted from the
bucket after 30 days.

## How it works

```
browser ──upload──▶ Space (Gradio, CPU) ──raw archive──▶ GCS  colorization/raw/<job>/<name>
                       │  background worker: 16 pages per GPU call
                       │  └─ calls the Space's own /gpu_handoff with HF_TOKEN
                       │     (so ZeroGPU bills the owner's PRO quota, not the anonymous one)
                       ├─ checkpoints ─▶ GCS  colorization/jobs/<job>/chunks/<n>.zip
                       └─ result ──────▶ GCS  colorization/colored/<job>/<name>
browser ◀── signed download link (exact file name) ──────────┘
```

Per page the model colors a 704×928-class version guided by the colored references, a few
skin references (colored pages with natural bare skin, kept privately in the bucket under
`colorization/references/skin/`, so bare skin isn't painted in the colors of a cover's clothes)
and, when Background variety is on or the archive has no colored pages, a generic scene
library. Smaller crops of each colored page are offered too, so one character's colors (a navy
dress) aren't mixed with the rest of the cover (green train seats). The final page then takes line art, text and
screentone from the original at full resolution and only color from the model. Last, green, cyan
or blue on a character that none of the colored pages has (green pubic hair, a cyan chest) is
toned down toward the nearest color of those pages; backgrounds are left alone.

Before a page goes to the model, bare skin found on the grayscale page becomes a color hint
(CPU only, `main/colorizer/skin_hints.py`), so skin isn't painted white or in a cover's clothes
colors. On pages a tagger finds dark-skinned characters on, their skin (and their hands, found
by a hand detector) is hinted too, also where the skin detector mistakes it for clothes.

When all pages are done, a CPU pass (`main/colorizer/hair.py`) puts hair back to its
character's usual color where one page drifted (a black-haired woman with another character's
blond streaks): a character-identity model matches each head to the characters on the colored
pages, and the hair color most of that character's pages agree on is the reference. For a
character with black hair on the cover, the cover's black is the reference instead, since the
model tends to turn black hair brown or wine red on most pages.

## GPU quota

The status bar shows the real ZeroGPU quota left today, the same number as
huggingface.co/settings/billing (all your Spaces included), read with `HF_TOKEN` from the
Hub's billing usage stream (`main/quota.py`). The worker re-reads it before and after each job
and every minute while running, and pauses a job `GPU_QUOTA_RESERVE_MINUTES` before the quota
runs out (past zero ZeroGPU can bill prepaid credits), continuing after the daily reset. That
endpoint isn't a documented API: if it can't be read, the pill is hidden and the worker falls
back to a rolling 24 h budget of its own measured use.

The quota refills 24 h after the first GPU use following the last refill, so the reset time
would follow whenever the first job of a day starts. The app keeps it at 00:30 IST instead
(`main/quota_anchor.py`): when the quota is completely unused at that time, it makes a tiny GPU
call (a few seconds of quota) that starts the next 24 h clock, and it wakes right at each refill so
the reset drifts by only seconds a day. It never touches a quota that has been used. Moving the
reset there the first time needs the GPU unused from a refill until 00:30 (once); a reset that
drifted more than an hour late is left unused until the next 00:30, which moves it back.

## Space secrets

| Secret | What |
|---|---|
| `APP_PASSWORD` | Password for the app. Without it nobody can log in (fails closed). Changing it signs everyone out. |
| `HF_TOKEN` | Owner's token. Background jobs use it to call the Space's own GPU endpoint |
| `GCP_SERVICE_ACCOUNT_BASE64` | Base64 of the JSON key of a service account with `roles/storage.objectAdmin` on this bucket only |
| `GCP_BUCKET_NAME` | This project's own bucket; everything lives under `colorization/` |

The bucket is `us-east1`, Standard class (free-tier region), with a lifecycle rule that deletes
uploads, job files and colored archives (`colorization/raw/`, `jobs/`, `colored/`) 30 days after
upload, and soft delete turned off (soft-deleted bytes are billed). The skin references under
`colorization/references/skin/` are kept; add or replace image files there to change them.

Optional variables (defaults in `main/config.py`): `GPU_QUOTA_RESERVE_MINUTES` (3),
`DAILY_GPU_BUDGET_MINUTES` (36, fallback only), `QUOTA_ANCHOR_TIME` (`00:30`, `off` disables),
`QUOTA_ANCHOR_TZ` (`Asia/Kolkata`), `QUOTA_ANCHOR_TOLERANCE_MINUTES` (60),
`MAX_PAGES_PER_CALL` (16), `MAX_UPLOAD_MB` (1024), `STORAGE_PREFIX` (`colorization`),
`COLAB_FALLBACK` (`off`), `COLAB_GPU` (`T4`), `COLAB_IDLE_STOP_SECONDS` (`300`).

### Optional Google Colab fallback (`COLAB_FALLBACK`)

Off by default (exact ZeroGPU-only behavior). Set `COLAB_FALLBACK=on` and Space secret
`COLAB_OAUTH_TOKEN_JSON` to continue jobs on a Google Colab GPU whenever ZeroGPU hits its
reserve, returning to ZeroGPU automatically after the daily reset. Shares one Colab GPU across
Spaces via `/content/pool/` (never touches manual browser notebooks) and stops the VM after
`COLAB_IDLE_STOP_SECONDS` idle.

To disable immediately: set `COLAB_FALLBACK=off` and remove `COLAB_OAUTH_TOKEN_JSON`. To remove
the code permanently: delete `main/colab.py`, `tests/test_colab.py`, the `colab_*` fields in
`main/config.py`, the 4-line hookup in `main/app.py`, and `websocket-client` from
`requirements.txt` and `pyproject.toml`.

## Project layout

```
manga-colorization/
├── main/                       # Everything the Space runs
│   ├── app.py                  # Entry point: builds storage, jobs, quota, worker; hidden APIs
│   ├── ui/                     # Gradio frontend: layout, handlers, job cards, theme, CSS, page script
│   ├── gpu.py                  # Model, color library, caches, the @spaces.GPU function, handoff
│   ├── gpu_client.py           # How background jobs reach the GPU (self-call with HF_TOKEN)
│   ├── colab.py                # Optional Colab GPU fallback when ZeroGPU quota runs out (off by default)
│   ├── jobs.py                 # Job store + worker: checkpoints, resume, quota/budget guards
│   ├── storage.py              # GCS / local-folder storage, exact names, signed URLs
│   ├── auth.py                 # Password, signed sessions, internal API key, login rate limit
│   ├── archive.py              # Safe ZIP/CBZ reading, natural page order
│   ├── references.py           # Detect already-colored pages
│   ├── probe.py                # Hidden /colorize_pages API for benchmarks
│   ├── colorizer/              # Cobra backend, post-processing, color library
│   ├── vendor/diffusers/       # Cobra's diffusers fork (Apache-2.0)
│   └── scripts/                # deploy, benchmark, compare, ui_dev
├── tests/                      # pytest (CPU only, no model)
├── AGENTS.md                   # Guide for coding agents (CLAUDE.md imports it)
└── QUALITY.md                  # Quality and speed experiments: what was tried and why
```

## Development

Models never run on the local machine. Everything below is CPU-only.

```bash
uv sync                                   # local tooling (no torch)
cp .env.example .env                      # HF_SPACE_ID, APP_PASSWORD, GCP_* (see .env.example)
uv run pytest                             # unit tests with a fake GPU and folder storage
uv run python -m main.scripts.ui_dev      # the real UI with a fake colorizer, password "dev"
uv run python -m main.scripts.deploy_space   # upload main/ to the Space (adds the Space header)
uv run python -m main.scripts.benchmark --pages <dir> --refs <dir>   # spends GPU quota
```

## Licensing

- This project's own code: MIT (`LICENSE`). Third-party code and models keep their own
  licenses, listed below.
- Cobra code and weights: Apache-2.0. Vendored copies are in `main/vendor/` and
  `main/colorizer/cobra_utils.py`.
- Base model PixArt-α (PixArt-alpha/PixArt-XL-2-1024-MS): CreativeML OpenRAIL++-M, which has use restrictions.
- Character mask for the palette guard: anime-seg (skytnt/anime-seg), Apache-2.0.
- Skin hints (`main/colorizer/skin_hints.py`), all downloaded at run time, not redistributed:
  - booru_yolo `yolov8s_aa11` and `yolov8m_pp13` (deepghs/booru_yolo): no license file yet;
    used with the author's permission, on the condition that this project stays MIT.
  - AnimeSeg v3 (suzukimain/AnimeSeg, ONNX export VioletXF/manga-character-parts-coreml):
    no license stated; the author has been told it is used here.
  - Head detector `head_detect_v2.0_s` (deepghs/anime_head_detection): MIT.
  - WD SwinV2 tagger v3 (SmilingWolf/wd-swinv2-tagger-v3): Apache-2.0.
  - Hand detector `hand_detect_v1.0_s` (deepghs/anime_hand_detection): OpenRAIL.
  - Censor detector `censor_detect_v1.0_s` (deepghs/anime_censor_detection): MIT.
- Hair fix (`main/colorizer/hair.py`): the skin hints' head detector and AnimeSeg, plus CCIP
  `ccip-caformer_b36-24` (deepghs/ccip_onnx), OpenRAIL; downloaded at run time.
- Color library images: generated with FLUX.2 [klein] 4B (Apache-2.0), see
  `main/colorizer/assets/library/library.json`.
- You are responsible for the manga you process.
