# AGENTS.md

Guide for coding agents working on this repository. `CLAUDE.md` only points here. Keep this file
under 30 KB (Codex reads only the first 32 KB of project docs); the full quality history lives
in `QUALITY.md`. `README.md` is the user-facing doc (it is also the Space's README).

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
2. **Zero spend.** The only allowed costs are HF PRO (40 ZeroGPU min/day), the GCS
   always-free tier (5 GB in a US region, about 5k class A ops a month), and the owner's
   Google AI Ultra Colab units (optional fallback behind `COLAB_FALLBACK=off` default).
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
   `.env.example`, these docs, `QUALITY.md`) stay at the root. Don't create a `src/` layout.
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
10. **Clean up scratch files and test jobs before finishing.** Before ending any task or fix run,
    delete all scratch files from `output/` (keeping only `output/.gitkeep`) and remove any
    temporary test jobs from both the live Space (via `/job_action` with the 3-part
    `delete:<id>:<nonce>` command) and GCS (verify 0 leftover keys). Don't leave downloads,
    probes, or contact sheets behind for later sessions.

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
| `main/colab.py` | Optional Colab GPU fallback (`COLAB_FALLBACK=off` default, shared `/content/pool/`, isolated for easy removal) |
| `main/quota.py` | `HubQuota`: the real ZeroGPU quota from Hub billing, plus the reserve guard |
| `main/quota_anchor.py` | `QuotaAnchor`: tiny GPU call (`/gpu_anchor`) that keeps the daily reset at 00:30 IST |
| `main/storage.py` | `GCSStorage` / `LocalStorage` behind one protocol, the key `Layout`, signed URLs |
| `main/auth.py` | Password, signed browser sessions, internal API key, login rate limit |
| `main/archive.py` | Safe ZIP/CBZ reading (zip-bomb and path checks), natural page order |
| `main/references.py` | Detects pages that are already colored |
| `main/colorizer/` | `base.py` backend interface, `cobra.py`, `postprocess.py` (`_detail` merge, color presets), `library.py` + `assets/library/` (generic scene/character color library, generated once with FLUX.2 [klein] 4B; prompts, seeds and model revision in `library.json`), `segment.py` (anime-seg character mask), `skin_hints.py` (bare-skin color hints, tagged dark skin), `hair.py` (hair drift fix after a job), `clothes.py` (garments back to their cover colors, in the hair fix's pass) |
| `main/probe.py` | Hidden `/colorize_pages` API used by the benchmark; CPU-only `/skin_hint_inputs` and `/identity_inputs` (heads, CCIP features, AnimeSeg labels) for tuning CPU fixes offline |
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
   another character isn't connected to its head. Pubic hair (AnimeSeg calls it background):
   inside booru_yolo `nopan` boxes of light-skinned bodies, dense dark ink closed into patches
   (solid ink such as a sleeve left out) is hinted a near-neutral dark. Where booru_yolo finds no
   `nopan` box, anime_censor_detection `pussy` boxes (≥ 0.2) do the same, keeping only patches that
   touch the box, lie mostly outside it, are AnimeSeg background and sit on white skin (mosaics and
   bodies drawn in a gray tone turned blue or gray), and only on pages with another hint. A bare
   box AnimeSeg misses (< 10 % skin) grows a mask by a shading-following flood, clipped to the
   anime-seg character mask. No GPU; models load on first use; a failure means no hint.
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
   heads on other pages and matched to the colored pages' heads (merged at CCIP ≥ 0.75, one
   character; black if any is). Per character (≥ 15
   heads), the most common hair chroma per gray band is its profile; a character whose cover hair
   is black (≥ 70 % darker than luma 60, in a region no other cover head shares) takes the cover's
   chroma instead (at most 6). A head far from the profile, whose neighbors mostly match it (not
   needed for black cover hair when the head's own CCIP similarity to the cover head is ≥ 0.68), gets the profile's chroma on its hair at its own drawn tone (luma
   kept). Skipped: heads outside the character's hair tone range, hair drawn in the skin's tone.
   Changed pages are re-encoded before packaging; checkpoints keep the uncorrected pages.
   Clothes fix (same pass, `colorizer/clothes.py`, `JobOptions.clothes_fix`, on): each colored
   page's AnimeSeg clothes below a head are split by chroma into garments (a white tee and blue
   jeans are two); garments with color (chroma ≥ 10) are anchors, neutral ones only claim their
   tones. Cover heads at CCIP ≥ 0.75 are one character; page heads are assigned on the characters'
   mean features, minus heads outside the character's hair tone range; a character claiming over
   70 % of all heads is dropped (CCIP can't tell the cast apart). Below an assigned head,
   inside its panel, clothes pieces whose gray fits exactly one garment grow over same-tone clothes
   (and skin labels when the face is drawn in another tone) to line art; a region far from the
   garment's chroma gets it by gray band, luma kept. A cover garment's gray range moves to where
   the pages draw it when it differs (Shinkansen's navy). Skipped: garments drawn in the face's
   tone, regions under 0.08 of the head box, pieces only partly selected, regions in the
   garment's hue (a brighter blue for navy).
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
    `QUALITY.md`). Always A/B a new one on Shinkansen (job 432f8b) p22 and p24, where the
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
  (identity, regions, profile, recolor; no models), `test_clothes.py` (cover garments, page regions,
  the pass with stub models). Add or update tests with every behavior change.
- **Formatting:** `ruff format` isn't applied repo-wide. Don't reformat files you aren't
  changing.
- **Test data:** keep the user's archives in `manga_testing/` (gitignored). Put scratch output
  in `output/` (gitignored) and delete it when done (see Hard rule 10).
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

## Quality decisions

The full history (what was tried, on which pages, with numbers, and why each default is what it
is) is in `QUALITY.md`. **Read the relevant part before any quality change or experiment**, so a
rejected idea isn't retried, and record new findings there. In short:

- **Model:** Cobra, over ColorFlow (academic-only license, slow), MangaNinja (single character)
  and FLUX.2 klein (plan B; may alter line art). Reference-free colorizers keep no character
  consistency.
- **Shipped:** `_detail` merge with the `subtle` preset; reference tiles; skin references in their
  own pool (top-k 1); palette guard; booru_yolo-gated AnimeSeg skin hints with a luma chroma ramp;
  tagger-gated dark-skin head and hand floods; a neutral pubic-hair hint in `nopan` and censor-detector boxes; CCIP hair fix with black cover hair; cover-anchored
  clothes fix. The scene
  library is off by default (stray cyan, green, yellow), used only without colored pages.
- **Rejected (don't retry without a new idea):** guided super-resolution, two-pass backgrounds,
  chaining (an option, off), fewer diffusion steps, `torch.compile`/AoT, DiT batching, parallel GPU
  calls, series top-k 3, library top-k 4, skin top-k 2, generated skin references, one color per
  line-art region, CPU skin-recolor rules, brightening the model's input, per-region hair 2-means,
  the dark-hair guard without identity, a second hair-fix pass (PR #71, reverted in #73), CCIP
  propagation of dark skin, NudeNet, darkening tanned heroines drawn light (owner's call).
- **Known model limit:** Cobra often colors dark screentone skin blue or gray (reads it as
  clothing); more colored reference pages help most.
- **Test pages used throughout:** Shinkansen 432f8b p22/p24 (navy dress, black hair), Gitei fb6c94
  (hair drift), Tomo Mama DeliHeal 576b0e (black cover hair), Netorase Apart 50e2b5 (dark-skinned
  man), Osanazuma c840bd/0ca442 and Tenchou aab768 (skin).

## Future work

`FUTURE_FIXES.md` is the to-do list for later sessions: the next step, the GPU budget, untested
ideas and the quality watchlist.

- Priority order when fixing issues: fix **High** issues first; once none remain, recheck recent
  conversions visually for any unlogged High issues and fix those; move to **Medium** issues only
  when no High issues remain.
- Update `FUTURE_FIXES.md` **once at the end of each fix run** (not after each individual issue
  PR): add any new issues found during the run or recheck, remove issues that were fixed or
  rejected, re-rate severities, and keep "Next step" current.
- Record experiment results (numbers, pages, why) in `QUALITY.md` or here, not in `FUTURE_FIXES.md`.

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
  see `QUALITY.md` → Hair drift), archives whose colored pages show few heads (no profile, no
  fix), and heads the detector misses.
- Black hair drifts warm in the current pipeline (tiles, skin references and hints each add some,
  see `QUALITY.md` → Hair drift). The hair fix repairs it only for characters with black hair on
  the cover; black-haired characters who aren't on a cover, or whose cover hair is shared or lit
  (Gitei), stay as Cobra colors them.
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

The color library's generator (a one-off FLUX.2 [klein] Space, `main/scenegen/`, and
`main/scripts/generate_library.py`) was removed along with its Space once the library was
committed. To regenerate or extend the library, restore them from git history
(`git log --diff-filter=D -- main/scenegen`).
