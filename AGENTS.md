# AGENTS.md

Guide for coding agents working on this repository. `CLAUDE.md` only points here, so keep
everything in this one file. `README.md` is the user-facing doc (it is also the Space's README).

## What this is

A manga colorizer. Upload a ZIP/CBZ of grayscale pages and get back the same archive in color:
the same file name byte for byte (brackets, unicode) plus ` (colored)` before the extension
(`storage.colored_name`, applied only to the download name; object keys keep the upload's name),
the same entry names, page order and extra
files such as `ComicInfo.xml`. Pages already in color (usually the cover) stay unchanged and
serve as color references, so characters keep their colors across pages. The target is 200+
pages a day.

- **Model:** [Cobra](https://github.com/zhuang2002/Cobra) (Apache-2.0, built on PixArt-α),
  ported to torch 2.8 / Python 3.12. Its diffusers fork is vendored in `main/vendor/`.
- **Runtime:** one Hugging Face ZeroGPU Space, `kaushikpaul/manga-colorization`
  (https://kaushikpaul-manga-colorization.hf.space). It is a Gradio 5.49.1 app, public, and
  every page and API sits behind a password.
- **Storage:** the project's own GCS bucket, `manga-colorization` (GCP project
  `adept-fountain-349605`). All keys live under `colorization/`.

## Hard rules

1. **Never run models locally.** No inference, no model loading, no multi-GB weight downloads
   on the developer's laptop (15 GB RAM, no GPU). It has OOM-crashed before. Local work is
   CPU-only and light: PIL/numpy, zipping, tests, the fake-GPU UI, calling the Space. All model
   testing happens on the Space. If something local might use more than ~1–2 GB RAM, don't run
   it; ask first. To try another model (for example a CPU detector), use a private scratch Space
   (free CPU hardware) behind a random key passed as a Space secret, and delete it when done.
2. **Zero spend.** The only allowed costs are HF PRO (40 ZeroGPU min/day) and the GCS
   always-free tier (5 GB in a US region, about 5k class A ops a month).
   - Past the daily quota, ZeroGPU bills prepaid credits. Never let that happen.
   - Before spending GPU on a test, check the real quota (see GPU quota below) and say how much
     the test will use.
   - Use no paid hardware, paid storage, paid APIs or other clouds.
   - Give resources plain, readable names (no project-id suffixes).
3. **Open a PR and merge it to `master` as soon as each change is done, not one big PR at the
   end.** The owner prefers many small PRs to a few large ones.
   - A task with several parts (for example a list of fixes) becomes several PRs, each merged
     before the next starts, so `master` always has the latest finished work.
   - Use one PR per logical change, for example a bug fix, a feature, a docs update or a
     cleanup.
   - Workflow: `git checkout master && git pull`, then branch (`feat/…`, `fix/…`, `docs/…`,
     `chore/…`).
   - Commit, push, `gh pr create`, `gh pr merge --squash --delete-branch` (you have permission
     to merge your own PRs), then `git checkout master && git pull`.
   - Run `uv run pytest` and `uv run ruff check main tests` before each merge. If the change
     affects the Space, deploy after merging and check it on the live app.
   - Tell the user which PRs you merged (numbers and one line each).
4. **Secrets never leave their place.**
   - `APP_PASSWORD` and `GCP_SERVICE_ACCOUNT_BASE64` live only in `.env` (gitignored) and in
     the Space secrets. The Space's `HF_TOKEN` exists only as a Space secret. Local tools use
     the `hf auth login` token (`huggingface_hub.get_token()`).
   - Never put them in code, commits, logs, PR text, command lines (argv) or memory notes. Pass
     them through stdin or environment variables.
   - Never commit `.env`, `manga_testing/*` or `output/*`.
5. **Every endpoint checks auth on the server**, the hidden GPU and benchmark APIs included
   (`main/auth.py`). The Space is public: keep it fail-closed.
6. **File names are sacred.** Don't sanitize upload or entry names. Gradio strips characters
   from its cached path, so use `FileData.orig_name`. `main/storage.py:check_file_name` rejects
   only separators and control characters.
7. **Code layout:** application code goes under `main/`. Dev files (README, pyproject,
   `.env.example`, these docs) stay at the root. Don't create a `src/` layout.
8. **Colorization is autonomous.** The owner uploads many archives a day and won't curate each
   one, so don't build features that need input per archive (picking reference pages, recolor
   with picks). One-time global setup, such as the bucket's skin references, is fine.
9. **Quality changes: test first, ship only what helps.**
   - A change that doesn't affect GPU time per page may ship for a small gain. Judge the net
     result: when most bad pages get better, a few small regressions are acceptable (the owner's
     call, 2026-11-28). Say which pages got worse.
   - A change that costs GPU time ships only for a substantial gain.
   - Test on pages that actually look bad (scan colored archives for the worst pages), not on
     pages that are already good.

The GitHub repo is `Kaushik-Paul/Manga-Colorization` (private), default branch `master`. The
project's own code is MIT (`LICENSE`, since 2026-11-28; keeping it MIT is the booru_yolo author's
condition for using that detector). Anything vendored or downloaded keeps its own license; list
it under Licensing in `README.md`.

## Architecture

```
browser ──upload──▶ Space (Gradio, CPU) ──raw archive──▶ GCS  colorization/raw/<job>/<name>
                       │  background worker thread, 16 pages per GPU call
                       │  └─ calls the Space's own /gpu_handoff with HF_TOKEN
                       │     (so ZeroGPU bills the owner's PRO quota, not the anonymous one)
                       ├─ checkpoints ─▶ GCS  colorization/jobs/<job>/chunks/<n>.zip
                       └─ result ──────▶ GCS  colorization/colored/<job>/<name>
browser ◀── signed V4 download URL (exact file name via Content-Disposition) ──┘
```

| Module | Role |
|---|---|
| `main/app.py` | Entry point (the Space's `app_file`): builds storage, job store, quota and worker, registers the hidden GPU and benchmark APIs, hands everything to `main/ui` |
| `main/ui/` | Gradio frontend. `layout.py`: `build_ui`, components and event wiring. `handlers.py`: `Handlers` (login, uploads, job cards, preview, Library tab) and `Services`, the backend they get from `app.py`. `render.py`: HTML for job cards, status bar and library (pure, testable). `assets.py`: theme, CSS, page JS |
| `main/jobs.py` | `JobStore`, `Worker`, `JobOptions`: checkpoints, resume after restart, quota pauses, output encoding, packaging |
| `main/gpu.py` | Model loading, caches, the `@spaces.GPU` function, the handoff endpoint |
| `main/gpu_client.py` | How the worker reaches the GPU (self-call with `HF_TOKEN`) |
| `main/quota.py` | `HubQuota`: the real ZeroGPU quota from Hub billing, plus the reserve guard |
| `main/quota_anchor.py` | `QuotaAnchor`: tiny GPU call (`/gpu_anchor`) that keeps the daily reset at 00:30 IST |
| `main/storage.py` | `GCSStorage` / `LocalStorage` behind one protocol, the key `Layout`, signed URLs |
| `main/auth.py` | Password, signed browser sessions, internal API key, login rate limit |
| `main/archive.py` | Safe ZIP/CBZ reading (zip-bomb and path checks), natural page order |
| `main/references.py` | Detects pages that are already colored |
| `main/colorizer/` | `base.py` backend interface, `cobra.py`, `postprocess.py` (`_detail` merge, color presets), `library.py` + `assets/library/` (generic scene/character color library, generated once with FLUX.2 [klein] 4B; prompts, seeds and model revision in `library.json`), `segment.py` (anime-seg character mask), `skin_hints.py` (bare-skin color hints, tagged dark skin), `hair.py` (hair drift fix after a job) |
| `main/probe.py` | Hidden `/colorize_pages` API used by the benchmark |
| `main/config.py` | All settings from environment variables (defaults documented inline) |
| `main/scripts/` | `deploy_space`, `ui_dev`, `benchmark`, `compare_runs`, `prepare_test_set`, `postprocess_preview` |

### Pipeline per page

0. Skin hints (CPU, `colorizer/skin_hints.py`, `JobOptions.skin_hints`, on): booru_yolo finds
   bare and covered body parts on the grayscale page (full page plus two 60 % crops). AnimeSeg's
   skin mask inside bare boxes and outside covered ones, plus the lit 60 % of each face, becomes
   a Cobra color hint. It keeps the page's luminance; its chroma follows that luminance (a ramp
   from the series' colored pages, the bucket references' ramp where they show too little skin).
   Characters whose skin is drawn dark get the flat series chroma on the body and no face hint.
   Dark-skinned characters AnimeSeg calls clothes: on pages the WD14 tagger scores for dark skin,
   each head crop is tagged; a dark-skinned head whose face box is mostly one tone grows a body
   mask over that tone (line art stops it), hinted with the flat series chroma. On such pages,
   hands (anime_hand_detection) at a grown head's tone (±25) grow one too, since a hand resting on
   another character isn't connected to its head.
   No GPU; models load on first use; a failure means no hint.
1. Cobra colors a ~0.65 MP version of the page, guided by retrieved reference patches. The
   references are the archive's colored pages (top-k 2), the skin references (top-k 1, see
   below) and, if "Background variety" is on (off by default) or the archive has no colored
   pages, the generic scene library (top-k 1 with skin references, 2 without). Each pool picks
   its own patches per page quadrant, so one pool can't crowd out another. Patches per quadrant:
   3 by default, 4 with the library (a 4th patch adds only ~1 % diffusion time; the library's
   extra cost is mostly its indexing). The series pool also holds 3×3
   half-size crops of each colored page (`ColorizeParams.reference_tiles`, see below), so a page
   region can pick one character or garment instead of a whole cover.
2. Palette guard (CPU, `postprocess.guard_cool_colors`, `JobOptions.palette_guard`, on): green,
   cyan and blue on characters (anime-seg mask) far from every color of the archive's colored
   pages (16 k-means colors) are pulled toward the nearest one. Warm hues never move. Pages
   without such pixels skip the mask; with them it costs ~1.2 s CPU per page, no GPU.
3. `_detail` merge (CPU): line art, text and screentone come from the original at full
   resolution; only chroma and blurred shading come from the model.
4. The `subtle` color preset (mean chroma +45 %, luma −3 %) is the default; `medium` is the
   ceiling.
5. Hair fix (CPU, after all pages, `colorizer/hair.py`, `JobOptions.hair_fix`, on): heads
   (anime_head_detection) get CCIP identity features, smoothed over each head's 10 most similar
   heads on other pages and matched to the heads on the colored pages. Per character (≥ 15
   heads), the most common hair chroma per gray band is its profile; a character whose cover hair
   is black (≥ 70 % darker than luma 60, in a region no other cover head shares) takes the cover's
   chroma instead (at most 6). A head far from the profile, whose neighbors mostly match it (not
   needed for black cover hair when the head's own CCIP similarity to the cover head is ≥ 0.68), gets the profile's chroma on its hair at its own drawn tone (luma
   kept). Skipped: heads outside the character's hair tone range, hair drawn in the skin's tone.
   Changed pages are re-encoded before packaging; checkpoints keep the uncorrected pages.
6. Output encoding (`jobs.encode_page`). The owner wants output about the size of the input,
   without visible quality loss:
   - PNG pages become JPEG q95 4:2:0 under the same stem (`12.png` → `12.jpg`), stepping down to
     q89 while a page is larger than its source.
   - JPEG and WebP pages keep their format.
   - Untouched color pages are copied byte for byte.
   - Archive 273529 came out 19.5 MB from 21.2 MB in, with mean PSNR 43 dB against PNG.

## Infrastructure

- **Space secrets:** `APP_PASSWORD`, `HF_TOKEN` (the owner's fine-grained token),
  `GCP_SERVICE_ACCOUNT_BASE64` and `GCP_BUCKET_NAME`. Optional variables are listed in
  `README.md` and `main/config.py`.
- **GCS bucket:** `manga-colorization`.
  - us-east1, Standard class, uniform access, public access prevention.
  - Soft delete is off, because soft-deleted bytes are billed.
  - A lifecycle rule deletes objects under `colorization/raw/`, `jobs/` and `colored/` after 30
    days; the Library tab's countdown (`ui/render.py:RETENTION_DAYS`) relies on it. Other keys
    (`references/`, `usage.json`) are kept.
  - `colorization/references/skin/`: the skin references, colored pages with natural bare skin
    (`Worker._skin_references`, up to 8, read at each job's start). Seeded on 2026-11-28 with
    three of our own colored pages (Tamagou style); two K-Ten-style pages (`skin_04`, `skin_05`,
    from our colored Tomo Mama DeliHeal p29, p33) were added the same day. They come from the
    user's manga, so they stay in the private bucket, never in the repo or the Space files. Add or
    replace files there to change them, and test first: a page can shift other colors (see
    Quality decisions). Always A/B a new one on Shinkansen (job 432f8b) p22 and p24, where the
    rejected Tamagou pages turned the woman's black hair navy.
  - Service account `manga-colorization-storage@adept-fountain-349605.iam.gserviceaccount.com`
    has `roles/storage.objectAdmin` on this bucket only.
  - The Manga-Translator-OCR project's bucket (`manga-ocr-translation`) is **not** this
    project's. Don't use it. The free 5 GB is per billing account, so that bucket counts
    against it too.
  - An older service account from the OCR project, `s3-read-write-service@adept-fountain-349605`,
    probably has project-wide storage access, this bucket included. Removing it is the owner's
    call; don't touch it unasked.
- **GPU quota:** the real number comes from
  `GET https://huggingface.co/api/settings/billing/usage/live` (SSE, Bearer `HF_TOKEN`), which
  returns `zeroGpu: {base: 2400, current: <seconds LEFT>, resetsAt}`.
  - The quota resets daily at `resetsAt`; it is not a rolling window. Observed: after a reset
    the Hub sends the full quota with `resetsAt: null`, and the first GPU use starts the next
    24 h clock, so the reset time follows the first use of each day.
  - `main/quota_anchor.py` keeps the reset at `QUOTA_ANCHOR_TIME` (00:30 IST): when the quota is
    completely unused in the hour after that time, it calls `/gpu_anchor` (a `@spaces.GPU`
    one-op function through the owner's token, a few seconds of quota). It wakes at `resetsAt`
    and polls every 5 s until the refill shows, so the daily drift is seconds; a reset more than
    `QUOTA_ANCHOR_TOLERANCE_MINUTES` (60) late is left unused until the next anchor time, which
    moves it back. It never pings a used quota, so it can't reach the reserve or credits.
  - The endpoint is undocumented, so `main/quota.py` falls back to the rolling `jobs.Budget`.
  - The worker keeps a 3 min reserve (`GPU_QUOTA_RESERVE_MINUTES`).
  - The quota is shared with every other Space the owner runs, so the app's own usage estimate
    can be far off (it once showed 3.3 min used when billing showed 21.1). Check this endpoint
    before GPU tests.
- **Cost reference:**
  - Charged time per page (library on, measured as the Hub quota drop on 2026-11-27, same 16
    pages): 5.5 s at 1 page per call, 3.2–3.6 s at 4, 3.1–3.6 s at 8, 2.9 s at 16. Each call
    is charged ~1.5–2.7 s beyond the GPU function's own time, so the default is 16 pages per
    call (`MAX_PAGES_PER_CALL`).
  - A 54-page archive costs roughly 2.5–3 GPU-minutes.

## Development

```bash
uv sync                                    # local tooling only (no torch)
cp .env.example .env                       # then fill in the values (never print them)
uv run pytest                              # CPU-only tests with a fake GPU and folder storage
uv run ruff check main tests               # lint (line length 120)
uv run python -m main.scripts.ui_dev       # real UI, fake colorizer, local storage, password "dev"
uv run python -m main.scripts.deploy_space --dry-run       # list the upload set and the Space header, upload nothing
uv run python -m main.scripts.deploy_space --message "…"   # upload README, requirements, main/ to the Space
uv run python -m main.scripts.benchmark --pages <dir> --refs <dir>   # SPENDS GPU QUOTA
uv run python -m main.scripts.prepare_test_set manga_testing/*.zip   # -> manga_testing/prepared/
```

- **Tests** live in `tests/`: `test_jobs.py` (worker, resume, encoding, library),
  `test_storage.py`, `test_auth.py`, `test_quota.py`, `test_quota_anchor.py`, `test_ui.py` (page build, handlers), `test_ui_render.py`,
  `test_deploy_space.py`, `test_colorizer_base.py` (reference tiles, color hints), `test_postprocess.py` (palette guard),
  `test_skin_hints.py` (box decoding, gating, hint image, dark flood; no models), `test_hair.py`
  (identity, regions, profile, recolor; no models). Add or update tests with every behavior change.
- **Formatting:** `ruff format` isn't applied repo-wide. Don't reformat files you aren't
  changing.
- **Test data:** the user's archives are in `manga_testing/` (gitignored); keep them. Put
  scratch output in `output/` (gitignored) and clean it up when done.
- **UI work:**
  - Use `ui_dev` and check the page in a browser (Orca's browser, `orca-cli` skill) with
    screenshots.
  - To stop the dev server, use a bracketed pattern such as `pkill -f "[m]ain.scripts.ui_dev"`.
    A plain `pkill -f` pattern matches and kills your own shell.
- **Deploy and verify:**
  - Always deploy with `main.scripts.deploy_space`; never upload to the Space by hand or with
    `gradio deploy`. It uploads one commit (one rebuild) of `README.md`, `requirements.txt` and
    `main/**`, without caches or `.env`, and deletes Space files that are gone locally.
  - The Space's YAML header (title, emoji, `sdk_version`, `app_file`, …) lives in
    `SPACE_METADATA` in that script, not in `README.md`, so GitHub shows a clean README. The
    script puts the header on top of the README only in the copy it uploads, and refuses to
    deploy if `README.md` has a header of its own. Change Space settings there.
    `sdk_version` follows the local Gradio pin in `pyproject.toml`.
  - Merge first, then deploy from `master`.
  - Poll `HfApi().space_info(id).runtime.stage` until `RUNNING`.
  - Check the change on the live Space. A real end-to-end job spends GPU, so check the quota
    first.
- **Before redeploying or changing secrets:** make sure no job is `running`. A restart resumes
  jobs from their checkpoints, but wastes the call in flight.

## UI notes

- Live job and stats HTML render into hidden `gr.HTML` blocks (`#mc-jobs-src`,
  `#mc-stats-src`). Page JS in `ui/assets.py:HEAD` patches the visible views in place, keyed by
  `data-key`, every 250 ms.
- Don't render live content straight into a visible `gr.HTML`: Gradio replaces its innerHTML,
  which restarts animations and looks like a page reload.
- Buttons inside the HTML use `data-job-action="<action>:<id>"`, handled by `Handlers.job_action` (`main/ui/handlers.py`).
- Job status `cancelled` is shown as **Paused**: Pause keeps every checkpoint, Resume continues.
  Deleting is the only way to drop a job. "Download so far" (`Worker.package_partial`) writes to
  the final archive's key and sets `Job.partial_pages`; finishing the job overwrites it.
- The preview (`#mc-preview`) is a drawer fixed to the right edge, serving both tabs; below 900 px
  it is a full-screen sheet. Escape closes it. On wide screens its left edge drags to resize it
  (at least 600 px, leaving 340 px for the page; kept in localStorage, double-click resets).
- While the preview is open (`html.mc-split`, `ui/assets.py:HEAD`), the page scrolls in its own
  fixed box beside it, never the window. Reason: on huggingface.co the app is an iframe that HF's
  iframe-resizer makes as tall as the content, so HF's page scrolls, and a fixed drawer rode along
  and jumped back after every scroll (tracking the scroll from inside lags, whatever the method).
  In split mode the script asks iframe-resizer (`window.parentIFrame.size`) for 1 px, which HF
  stretches to fill the window, so HF's page has nothing to scroll; Gradio's own size reports are
  held back until it closes, and then HF's page is scrolled (`scrollToOffset`) back to the list.
  Test drawer changes in a cross-origin wrapper like HF's: iframe-resizer 4.3.1's parent script,
  a 50 px header, the iframe as a `flex-grow` child of a `min-height: 100dvh` column.
- Gradio prefixes custom CSS inside `@media` with `.gradio-container .contain`, so rules for
  elements outside it (`html`, `body`, the page box, `#mc-resize`) go in `HEAD`'s `<style>`.
- The Colorize tab's Archives panel lists active jobs plus jobs done, paused or failed in the last
  7 days (`ui/render.py:recent_jobs`); older ones are only in the Library tab.
- Library items open the preview with
  `libview:<id>`, which also works for paused, failed and orphaned archives: the colored pages
  are unpacked from the stored archive (`Handlers._ensure_local`). Active jobs' pages are left
  to the worker.
- The library listing is cached for 60 s to save GCS class A ops; storage usage is cached for
  10 min.

## Quality decisions (what was tried and why the defaults are what they are)

- **Model:** Cobra won over ColorFlow (academic-only license, slow), MangaNinja (single
  character, unclear license) and FLUX.2 klein (plan B; it may alter line art).
  Reference-free colorizers are out because they give no character consistency.
- **`_detail` output:** the user prefers it to raw Cobra output. Keep colors deeper than raw,
  but don't overdo them (`subtle` is the default).
- **Guided super-resolution:** skipped. It costs 33 % more GPU with no visible change after the
  `_detail` merge (PSNR 41–45 dB).
- **Color library ("Background variety"):**
  - It adds some variety, but also stray cyan, green and yellow on backgrounds and skin.
  - On archive 273529, turning it off removed most of that and is cheaper, so it is off by
    default since 2026-11-28 (the user's decision). Archives without colored pages still use it.
  - Library top-k 4 leaked scene colors into a character's hair, so it stays at 2.
- **Rejected or off:**
  - Two-pass backgrounds: about 5 % better for 2× the GPU. The user only accepts costlier
    approaches when results are substantially better.
  - Chaining (the previous pages as a reference pool): slightly steadier, but it caused a
    visible regression. It is an option, off by default.
- **Skin references (2026-11-28):** with a cover of clothed characters as the only colored page,
  bare skin came out white (from a white sweater) or green (from an apron), nipples included, and
  colors changed between the upper and lower body. Findings on 4 archives (19 pages):
  - Not caused by 16 pages per GPU call: each page is seeded and processed on its own, and the
    same archive at 4 and at 16 pages per call gave byte-identical pages.
  - Retrieval settings don't help: library off, or series top-k 4, changed almost nothing.
  - One colored manga page with natural skin, in its own pool at top-k 1, fixed most of it and
    kept the cover's colors (hair, clothes). In the series pool instead it displaced cover
    patches (hair went brown, a white sweater cream).
  - Generated skin images (FLUX.2 klein: swimwear, shirtless; also skin-dense crops and a
    manga-styled version) did nothing. CLIP similarity 0.55–0.66 vs 0.71–0.79 for a manga page;
    Cobra only takes colors from references drawn like the page.
- **Reference tiles (2026-11-28):** Cobra cuts each reference into 5 large patches (full + 3/4
  crops), so a quadrant always gets a mix of everything on the cover. Adding 3×3 half-size crops
  of each series reference to the same pool (same top-k, so the same diffusion time) fixed a
  dress that came out gray-green instead of the cover's navy (Shinkansen p22, p24) and changed
  nothing for the worse on 18 pages from 4 archives. Cost: ~0.1 s of CLIP indexing per tile, once
  per job (embeddings are cached). It did not fix hair drift (Gitei: dark hair with blond streaks
  taken from the blond man on the cover).
- **Weird colors on characters (2026-11-28), tested on 38 pages (24 picked as the worst of 4 new
  archives, plus the 14 earlier ones):**
  - Palette guard: shipped. Green pubic hair and a cyan chest (Osanazuma 0ca442 p13, p21) became
    neutral; the Shinkansen p22 dress moved toward the cover's navy; nothing got worse. Without
    the character mask it also changed backgrounds (cyan bed sheets turned lavender); pulling
    warm hues too gave nothing more. The skin references are left out of the palette: they
    bring blues and cyans that hide the outliers.
  - One color per line-art region (median chroma inside each enclosed area): not used. Wrong
    colors usually fill the whole area, so averaging keeps them, and it erased cheek blush.
  - Series top-k 3 (with tiles): not used. Same GPU time, but a trade: warmer skin on one page
    (c840bd p37), navy hair instead of black (Shinkansen p24), cooler skin (Hitodzuma p33).
  - Still open: see the next bullet.
- **Skin color, second round (2026-11-28, 15 pages from 7 archives; no GPU change for any of it):**
  - More skin references: two well-colored K-Ten pages fixed a yellow butt (Osanazuma c840bd
    p31 → peach) and warmed Tenchou p35 and Michitarita p34 slightly, with nothing worse; added.
    Two Tamagou pages (Hitodzuma p43, p55) turned the Shinkansen woman's black hair navy; not
    added. Skin top-k 2 was worse (cyan background, brown dress).
  - Skin detection: AnimeSeg v3 (Mask2Former, 12 classes incl. skin, face, clothes; ONNX export
    `VioletXF/manga-character-parts-coreml/body-skin.onnx`, 468 MB, ~11 s/page on 2 vCPU, weight
    license unstated) finds bare bodies well on grayscale pages, but also labels tight clothes
    (gray dress, tights, bra) and white shirts as skin, at every scale. On colored pages it
    separates clothes well, but then labels white (wrongly colored) skin as clothes.
  - Color hints (`base.hint_inputs`, probe `hint_files`; the worker passes none): Cobra follows
    hints strongly and they cost no GPU. Skin hints from the grayscale mask fixed white skin
    (Tenchou p27) but colored the mistaken clothes too (Shinkansen navy dress → brown, purple
    tights → gray). Limiting hints to untoned skin moves the mistakes to white shirts. Not used;
    worth retrying only with a detector that tells skin from clothes on grayscale pages.
  - Search for such a detector (2026-11-28): no shippable one. Tested on the same pages in a
    scratch CPU Space (~1–6 s/page), as boxes to gate the AnimeSeg mask:
    - `deepghs/booru_yolo` `yolov8s_aa11` (anime-trained; `bust`/`shld`/`belly`/`butt` =
      covered, `boob`/`sideb`/`nopan`/`ass` = bare) got every case right: bra, gray dress and
      men's shirts covered; Tenchou p27 torso, Michitarita p34 dark breasts, Osanazuma p31 butt
      bare. Tights (c840bd p20) stay ambiguous. Its weights have **no license** (and it is an
      Ultralytics YOLOv8, AGPL). The author agreed by email (2026-11-28) that we may use it as
      long as this project stays MIT, and will add a license to the repo. The owner decided to
      ship it (and AnimeSeg) before that and handles licensing; if an author objects, the owner
      stops using it.
    - Gated hints, tested on the GPU (2026-11-28, 10 pages that got a hint; Shinkansen and the
      bra page get none, so they can't change). Hint = skin mask inside bare boxes (score ≥ 0.3),
      outside covered boxes, eroded, colored with the cover's skin chroma. No GPU change.
      - Variant A, AnimeSeg skin as the mask: fixed three bad pages (Tenchou p27 white torso,
        Kaa-san 4200ca p5 white body, Osanazuma c840bd p20 legs purple → skin; those legs are
        bare, not tights) with nothing clearly worse. But AnimeSeg's weights have no license
        either (HF, GitHub and PyPI); the owner informed its author and decided to use it.
      - Variant B, our Apache-2.0 anime-seg character mask instead (plus luma > 70 to skip black
        hair): the same three fixes, but the rectangles leak onto clothes and props (c840bd p37
        blouse went pinkish, 0ca442 p13 cyan sheets lost) and Hitodzuma p33 skin went more
        olive. It finds no character on the dark Michitarita p34.
      - Neither changed the dark screentone skin (p34) or the olive K-Ten faces (faces are never
        hinted).
      - Shipped as variant A (2026-11-28, `colorizer/skin_hints.py`, PR #54). Checked on the
        live Space with the probe (`skin_hints=True`) on all 15 pages: same results as the test
        (p27 torso, p20 legs, p5 fixed; bra and Shinkansen pages unhinted; c840bd p31 also got a
        small hint, butt stays peach). CPU on the Space: ~1–1.5 s per page including the
        colored pages' chroma (the 2-vCPU lab took ~11 s per page), so no overlap with GPU calls
        was needed.
    - NudeNet (`deepghs/nudenet_onnx`, Apache-2.0, photo-trained) missed Tenchou p27, the butt
      and the dress. Not good enough.
    - Also looked at: See-through (shitagaki-lab; anime body-part parser, clothing classes but no
      skin class, color single-character illustrations, needs detectron2), MangaSeg (Manga109
      annotations, only `body`/`face`, CC BY-NC-SA), human parsers trained on photos, and
      ColorComic (CLIP per line-art region, `"bare skin"` vs `"clothing"` prompts, no reported
      accuracy).
  - CPU skin recolor after coloring (masks from the colored page): "yellow-olive" skin measures
    inside the hue/chroma range of good skin on other pages (Osanazuma p31 hue 155°, chroma 27 vs
    good Tenchou p31 159°, 24), so a color rule can't fix it without changing good pages; pulling
    toward the cover's skin tone washed skin out. Not used.
  - Still open: white bare skin in close-ups (aab768 p27), olive tint on some K-Ten faces
    (c840bd p20), very dark screentone skin (6bfe70 p34). See the next bullet.
- **Skin color, third round (2026-11-28, 17 pages from 7 archives, all on the GPU; no GPU change):**
  - Michitarita p34's dark-skinned woman already came out brown with the shipped hints, which is
    right for her; it was no longer the blue/gray bug.
  - Face hints with the cover's flat skin chroma: no fix. Osanazuma c840bd's cover skin is pale
    (Cb −8, Cr +9), so the p20 face stayed olive, and hints at the page's luminance on bright faces
    clip in RGB to near white, so most faces got paler (Shinkansen p22: Cr +17 → +5). Hinting the
    whole face also erased blush; leaving out its darkest 40 % keeps it.
  - Chroma by luminance (a ramp of median Cb, Cr per 15-level luma band of colored skin; shaded
    skin is warmer, e.g. bucket references Cr +35 at luma 145–160, +17 at 220) with the luma capped
    inside RGB: the p20 face turned peach (Cr +13 → +32), Tenchou aab768 p35's yellow-green face and
    Hitodzuma de8057 p33's olive body peach-pink, near-white faces warmer (aab768 p23, 4200ca p5),
    blush kept. Series ramp (bands from the colored pages with ≥ 2000 skin pixels, the bucket ramp
    elsewhere) and bucket-only ramp looked alike; the series ramp is shipped.
  - Its one regression: p34's tanned woman turned salmon. Excluding dark luma bands didn't help
    (her skin, luma 140–200, overlaps the olive p20 face, 168–244), and screentone texture doesn't
    tell them apart (her tone is flat). The median luma of a character's whole skin does: 155 for
    her, ≥ 177 on every other page. Below 165 her body keeps the flat chroma and her face no hint;
    p34 came out brown again, as before.
  - Side effects: the Shinkansen man's red face is a little paler (neutral); de8057 p33's breasts a
    little pinker. AnimeSeg now runs on every page (faces), not only on pages with a bare box: about
    1 s of Space CPU per page, no GPU.
- **Known model limit:** dark screentone skin is often colored blue or gray, because Cobra reads
  it as clothing. The library, chaining and skin references don't fix it. A single colored
  cover is a thin reference set; more colored reference pages would help most.
  - With the skin references and the library off, flat gray-toned skin mostly comes out skin-colored
    (Hitodzuma Mansion p33 went from gray-green to peach).
  - Brightening the page the model sees (gamma 0.7 and 0.5; the final page keeps the original's
    luminance) was mixed: slightly warmer skin, but warmer backgrounds and some blue panels
    turned gray. Not used.
  - Pooling covers across volumes of a series adds little when the covers show the same outfit
    (Tenchou 1 and 2); not built.
  - 2026-11-28, Netorase Apart 50e2b5 (a dark-skinned man who isn't on the cover; p7, 10, 11, 13,
    17, 30): the current pipeline already turned him brown on p7, p11, p17 (gray or blue in the old
    outputs). p10 (teal), p13 (gray), p30 (blue) stay wrong: AnimeSeg labels his body clothes,
    accessory or background, and booru_yolo has no male-body classes, so no hint reaches him.
    Brightening the page before AnimeSeg (×0.5 darkness, gamma 0.5) fixed p13's labels but lost skin
    elsewhere. A dark-skin skin reference (our brown Michitarita p34 output as `skin_06`) changed
    almost nothing. Neither is used.
  - 2026-11-29, CPU only (scratch CPU Space, no GPU), looking for a mask that reaches him:
    - NudeNet (`MALE_BREAST_EXPOSED`, `BELLY_EXPOSED`) finds his chest only on p13; booru_yolo puts
      `shld` boxes on him on p10 and p30, but that class also covers clothed shoulders. Nothing on
      p11.
    - Grow from dark heads (booru_yolo `head` boxes whose center, minus AnimeSeg hair, has median
      luma < 165) over connected pixels within ±30 of that luma, at full resolution so the line art
      stops it: covers his body on p10, p11, p13 and p30, with some leaks into same-gray walls. But
      on all 691 pages of the 11 archives it fires on 109 pages outside Netorase Apart, nearly all
      wrong (aprons, jackets, scarves, tights, night scenes, shaded faces). Limiting it to
      AnimeSeg non-background or the anime-seg character mask loses his body on p11 and p30 (both
      miss him on gray pages). Not used; a dark-skin fix needs a model that tells dark skin from
      clothes on grayscale pages.
  - Tagger-gated dark skin (2026-11-29, shipped in PR #63): the WD SwinV2 v3 tagger's
    `dark_skin`, `dark-skinned_male` and `dark-skinned_female` tags.
    - The whole page must score ≥ 0.2 first. Only then is each head tagged (anime_head_detection,
      ≥ 0.5) on a crop of head and body, `[cx−1.5s, cy−1.2s, cx+1.5s, cy+3.3s]`; a head is
      dark-skinned at ≥ 0.35.
    - On all 15 archives (all pages tagged on scratch CPU Spaces), only Netorase Apart fires. One
      Hitodzuma de8057 p4 head is tagged dark but fails the seed gate. Michitarita p34's tanned
      woman gets no new hint.
    - The flood grows from the head's inner 3/4 box over ±20 of its median tone, 4-connected,
      inside `cy−1.5s … cy+6s`, `cx ± 2.5s`. Lines darker than `min(80, tone−45)` block it (an
      absolute 80 cut dark bodies apart). AnimeSeg hair is not excluded: it labels his bald head
      hair.
    - Leaks into gray panel backgrounds (p15, p19, p23) came from the wrong heads. A woman with
      black hair next to him is also tagged dark (he is in her crop), and her box's mid-gray
      pixels seeded the flood. Requiring ≥ 40 % of the inner box at the seed's tone stops them:
      real dark faces measured 0.48–0.81, those heads ≤ 0.28. Cutting the flood with AnimeSeg
      non-background was no fix: AnimeSeg calls 95 % of the useful p10 mask background.
    - GPU A/B, then live after deploy (0.6 min for 6 pages): p13 gray → fully brown, p10's gray
      old men and p18's red face brown, p7/p11/p17 still brown, no background leaks. Still wrong:
      the teal body at the bottom of p10, p30 (no tagged head), and his blue hands on p15 and p18.
    - Hands (2026-12-05, PR #72; page numbers count from 1). Hand boxes (deepghs
      `anime_hand_detection` `hand_detect_v1.0_s`, OpenRAIL, score ≥ 0.35) grow like a head (inner
      3/4 of the box as the seed, one hand size around it as the limit), only on pages where a
      tagged head already grew a mask, and only at that head's seed tone ±25. On all 34 Netorase
      pages it adds masks on p10, p11, p13 (640 px), p18 and p32, all of them the dark men's hands
      and arms. Without the head gate it would also take the light old men's hands, drawn in a
      similar gray tone (p6–p9, seed tones 133–136). GPU A/B (2 pages, ~0.3 min): p10's teal
      body and blue hands, and p18's blue hand, turned brown; his unhinted legs on p18 went from
      blue to dark brown-gray; nothing got worse. Not fixed: p15 (its tagged heads fail the seed
      share, so there is no head tone to match) and p30.
    - New uploads (2026-11-30/12-02), where the tagger fires far more than on the old 15 archives
      (tanned "gal" heroines: 2eb818, 166a79; parts of 2df82f and b9f967): hands added masks on 2
      pages only, both 2eb818 (the tanned heroine's own skin and hands, plus a man's fingers on
      her), where the flat series chroma is her cover tan. The head floods of PR #63 already fire
      on 8 of 2eb818's 25 pages and 3 of 166a79's, and on 2eb818 they leak onto her cap and hair
      and a man's hair; the outputs still look right because her flat tan is close to those
      colors. Worth a gate if a tanned character's flood ever lands on clothes of a far-off color.
    - Identity propagation for p30 (CCIP of every head, matched to heads tagged dark elsewhere in
      the archive, mean of the 3 best ≥ 0.75): not used. It marked the light-skinned old men and
      walls, not the dark men; CCIP doesn't tell the archive's several bald men apart.
- **Hair drift (2026-11-28):** found by scanning all 691 pages of the 11 colored archives (AnimeSeg
  hair next to a face, two-tone or off-cover chroma; CPU scratch Spaces). Real cases: Gitei fb6c94
  (the woman's dark bob gets blond streaks on p9, 31, 34, 48, 65, 69; the blond man's hair turns
  blue on p23) and Tomo Mama 576b0e p44 (the mom's black hair dark red). The rest were false hits
  (mouths, sweaters, bald heads). The streaks sit on the drawn white highlights of black hair.
  Tested on 10 of these pages:
  - Current pipeline (tiles, skin references, hints): about the same as the old outputs.
  - Head crops of the cover (booru_yolo `head` boxes, ×2.2) as extra series references: no change.
  - Hair hints from the cover by matching gray brightness: not workable; the night-lit Gitei cover
    has both characters' hair at about the same luma (88 vs 96), while the pages draw hers near
    black and his near white. Only very dark hair matched. Not run on the GPU.
  - One chroma per hair region (CPU, 2-means on the output's chroma, majority wins): removed the
    blond streaks on p9, p23, p65, p69 (black hair with gray highlights, silver-looking on p69),
    no change on p48, and where the wrong color is the majority it spreads it (Tomo Mama p44 stays
    red; p7's red-haired woman got duller). Not shipped.
  - Dark-hair guard (2026-11-29, CPU on the old outputs of all 691 pages): only hair regions drawn
    mostly dark (≥ 50 % of gray < 90), and only near-white strands between dark ones (gray ≥ 160,
    inside a 1.2 %-of-width closing of the dark hair) get the dark part's median chroma. Without the
    strand limit it grayed glasses, shaded faces under bangs and a tie that AnimeSeg calls hair;
    with it, other archives are nearly unchanged (red, brown and blond hair kept) and the Gitei
    woman's blond streaks turn gray-black. But this artist inks the blond brother-in-law's hair the
    same way (dark with white highlights), so his hair went gray on p11, 27, 37, 69, 71 and 100,
    about one region for every two of hers fixed, and wide strands stay patchy yellow. The gray page
    can't tell the two apart; it needs to know which character it is. Not shipped.
  - Character identity (2026-11-29, shipped in PR #66 as `colorizer/hair.py`): CCIP features of
    each gray head, matched to the colored pages' heads, propagated over the 10 most similar heads
    on other pages (`X = 0.2·C + 0.8·mean(X[nn])`, 20 rounds). On 288 hand-labeled Gitei heads
    this told the woman from the brother-in-law where the gray page alone can't.
    - Profiles from the outputs, not from the cover: per character, the KDE mode (σ 6, √pixels
      weights) of each head's median Cb, Cr per gray band. Profiles from the night-lit Gitei cover
      turned his good blond (p7) ash.
    - Narrow regions must only apply the fix, never feed the profile: profiles from them lost his
      light strands and turned him ash on p7, 13, 17, 51.
    - Assignment needs a relative gate (within 0.1 of the character's 95th percentile): Tomo Mama
      DeliHeal has one cover head, so every head was hers and the red-haired woman went black.
    - Results on 5 archives:
      - Gitei: 97 heads, the woman mostly back to black and the man gray → blond. His blond kept on
        p11, 27, 37, 69, 71, 100. Wrong-character fixes on p6:1, 7:2, 10:6, 30:1, 97:1 (p6:1's blue
        went blondish), and p17's blond got duller.
      - Tomo Mama DeliHeal: all 25 fixes on the mom, p44 fixed.
      - Shinkansen: navy streaks black.
      - Tomo Mama Ijiri: neutral.
      - Osanazuma: no fixes.
    - Guards, each from a regression:
      - At least 15 heads per character: Ijiri's blond boys paled toward a 5-head cover character.
      - Hair tone within the character's median ± max(25, 1.5 IQR): a brown boy and a bald old man
        went gray.
      - Hair and skin gray within 20 means no fix: an Osanazuma p28 blushing face went gray.
      - Fix only hair within 50 of the head's own gray plus enclosed pixels ≥ 150 away: a touching
        brown-haired boy (Ijiri p22) and an eye mask (p23) went gray without it.
    - CPU: 11 s/page on a 2-vCPU scratch Space (AnimeSeg, heads, CCIP per head), run once at the
      end of a job; 1.7 s/page on the Space (live job on Tomo Mama DeliHeal, 2026-11-29: 114 heads,
      72 assigned, 31 fixed on 23 pages, 111 s, 3.0 GPU min for the job).
    - Live result: p44's bright red hair turned dark brown-black, and p7's red-haired woman kept her
      red. The fix follows each character's majority color, so it can't repair hair the model gets
      wrong on most pages (next bullet).
  - Black cover hair (2026-11-29): the Tomo Mama DeliHeal mom (black hair on the cover) came out
    brown or wine red on most pages of the current pipeline: over all 97 hair-bearing heads of a
    full re-run, 17 black, 31 brown, 49 red (the 2026-11-27 outputs: 62, 22, 13). Her majority
    profile was brown, so the fix even turned her black pages brown (p9).
    - Cause, probe A/Bs (deterministic: the old config reproduced the old pages exactly): no single
      change. On 8 pages that went black → red, the old config (scene library top-k 2, no tiles,
      skin references or hints; mean Cr +1.9) plus tiles gave +6.9, plus skin references +7.6,
      plus skin hints +4.6; the current config +18.4. Removing one of them from the current config,
      or adding the library back (top-k 1), left p55 brown; without any skin references p30, p44
      got redder. Reverting would also undo the skin fixes; not done.
    - Fix: the cover's hair color for black-haired cover characters, without the neighbor vote
      (the neighbors drift the same way; with it only 4 heads were fixed). On the full re-run: 60
      heads on 40 pages back to the cover's blue-black, all of them the mom (checked page by page);
      long strands far below the head keep some red. No other tested archive has such a cover head
      (Gitei's two cover heads share one hair region; the others' dark share ≤ 0.55, hers 0.85),
      so their fixes are unchanged (Gitei 97, Ijiri 18, Osanazuma 0, Shinkansen 14). The cap of 6
      keeps a blue sheen from turning hair navy.
    - Live (17-page DeliHeal job, 0.8 GPU min): 38 fixes on 16 pages, her hair black everywhere
      (mean Cr 16 → 1), but on so few pages every head was assigned to her, and a red-haired
      background girl (p8) turned mauve and a brown bob (p61) blue-black. Their own CCIP similarity
      to the cover head was 0.55–0.66, hers 0.71–0.88 (0.667 lowest on the full run), so only heads
      at ≥ 0.68 skip the neighbor vote (`BLACK_SIMILARITY`): subset 33 fixes, none of them wrong;
      full run 59.
  - Shadows of dark hair (2026-11-29): after the fix, her hair's edges stayed reddish. Most of it was
    hair darker than the region's tone window (head tone ± 50, so gray < 33 for her). Hair drawn
    darker than 110 now also takes every darker hair pixel; the profile's darkest band colors them.
    Reddish dark hair left on DeliHeal p21, 26, 48, 50: −45 to −76 %. Fixed hair pixels: DeliHeal
    +20 %, Gitei +5 % (no visible change, the blond man's dark ink stays neutral), the others
    unchanged. A longer reach below the head (4 instead of 1.5 head heights) added nothing. What
    stays: heads the detector misses (p48's face turned away) and hair AnimeSeg calls background.
  - Gitei's remaining wrong-character fixes (2026-11-29, 288 hand-labeled heads): 8 of 90 fixes.
    Five are the husband (not on the cover) taken for the woman; his hair is black like hers, so
    nothing visible changes. Of three woman heads taken for the brother-in-law only p6:1 changes
    visibly (blue bob slightly blond). Own cover similarity doesn't separate them (wrong ones at
    0.67–0.83); an identity-margin gate (< 0.06) removes those three but also five right fixes,
    one of them visible (p89:1 gray → blond). Not changed.
  - Second pass (2026-12-05, PR #71, reverted in PR #73): plan again on the fixed pages, so a head
    whose similar heads drifted the same way (and failed the vote) passes once they are fixed. Not
    kept: on a live Netorase job it fixed nothing new. A fixed head still measures off its profile
    (only hair at the head's own tone is recolored; `hair_region` measures all hair touching the
    box), so fixed neighbors don't count as support and pass 2 only re-finds pass-1 heads.
    Counting pass-1 heads as matching adds one head on Netorase (p20's wine-red hair, the wife).
    Not shipped: proving it safe needs uncorrected pages of more archives (GPU).
    - Measuring trap: `plan` on a finished archive's pages flags heads the fix already handled
      (6 of Netorase's 7), so it overstates what another pass would do. Replay the real
      `HairFixer.fix` on the uncorrected pages instead: a live job with `JobOptions(hair_fix=False)`
      (checkpoints are deleted after a job), with fake head detector, AnimeSeg and CCIP returning
      lab-precomputed outputs. On Netorase it reproduced the live log exactly (13 fixes, 11 pages).
- **Not pursued:** fewer diffusion steps (changes the output), `torch.compile`/AoT (its compile
  time comes out of the quota on every restart), and batching pages through the DiT.
- **Several jobs at once (parallel GPU calls):** not done. ZeroGPU charges every call its own
  run time, so parallel calls use the same quota or more. GPU time is already 60–85 % of a
  job's wall time, and the daily quota, not the clock, limits the page count. Two calls in
  flight would also make it easy to pass the reserve and spend credits.

## Open items

- Quota anchor (PR #56, deployed 2026-11-28): not yet seen working. GPU tests ran after the
  2026-11-29 13:33 IST refill, so 2026-11-30 is no chance; the next refill is due about
  2026-11-30 13:35 IST, and the first chance is 2026-12-01 00:30 IST if nothing uses the GPU in
  between. On 2026-11-29 the billing endpoint already showed `resetsAt` (refill + 24 h) soon after
  the refill, not `null`; whether some GPU use had started that clock is unknown. Afterwards, check the Space log for
  "Quota anchor: pinged …" (it logs the ping's quota cost) and that the billing endpoint's
  `resetsAt` is about 00:30 IST the next day. If not, the "first use starts the 24 h clock"
  assumption is wrong; fix the anchor or turn it off (`QUOTA_ANCHOR_TIME=off`) and record why.
- Hair drift: the hair fix (PR #66) handles most of it. Left: Gitei p6:1 (her bob slightly blond,
  see Hair drift), archives whose colored pages show few heads (no profile, no fix), and heads the
  detector misses.
- Black hair drifts warm in the current pipeline (tiles, skin references and hints each add some,
  see Hair drift). The hair fix repairs it only for characters with black hair on the cover;
  black-haired characters who aren't on a cover, or whose cover hair is shared or lit (Gitei),
  stay as Cobra colors them.
- Skin: the tagged dark-skin hints (PR #63) and hand floods (PR #72) fixed Netorase p13, p10 and
  p18. Left: p30 (the tagger finds no dark head) and his hands on p15 (no head on that page passes
  the seed share, so no tone to match).
- Survey of the 12 uploads of 2026-11-30/12-02 (1,328 pages, current pipeline; 2026-12-05, models
  on scratch CPU Spaces, page numbers from 1) for the issues above:
  - Black hair drift is rare and mostly mild there. Dark hair with Cr +10 to +25 still reads
    black. Visibly warm: b6bf97 p30 (the mom brownish); also Netorase p20 (wine red, the re-run).
  - A missed head keeps the drift: 694fab p25, a black-haired woman whose head is cut off at the
    panel edge, has dark reddish-brown hair.
  - Few assigned heads: b6bf97 (136 pages, 10 cover heads) assigns 26 of 416 heads, so the hair
    fix barely runs there; its hair looks fine anyway.
  - Tanned heroines drawn in a light gray tone (166a79, p3, p10, p15) come out light peach while
    the cover is tan. Her chroma already matches the cover (p3 face Cb −25, Cr +22; cover −16,
    +24); only brightness differs (page gray ~220, cover skin ~150), so a fix would have to darken
    the drawn skin. A hand-masked mock (luma ×0.68, the cover's chroma) matched the cover, but the
    owner decided not to pursue it (2026-12-05): the light tone comes from the source release.
    Don't build it.
- `ruff format` isn't clean in `main/app.py`, `main/colorizer/cobra.py` and
  `main/scripts/benchmark.py` (it predates 2026-11-26). Leave it unless asked; fix it in its own
  PR.
- The old OCR service account (see Infrastructure) waits on the owner's decision.

The full experiment history with numbers was in `FEASIBILITY.md` (and the original product plan
in `PLAN.md`). Both were removed once this summary replaced them; read them with
`git log --diff-filter=D -- FEASIBILITY.md PLAN.md` and `git show <sha>^:FEASIBILITY.md`.

The color library's generator (a one-off FLUX.2 [klein] Space, `main/scenegen/`, and
`main/scripts/generate_library.py`) was removed along with its Space once the library was
committed. To regenerate or extend the library, restore them from git history
(`git log --diff-filter=D -- main/scenegen`).
