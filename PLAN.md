# ColorFlow Manga Colorizer — Agent-Ready Implementation and Test Plan

**Version:** 1.0 (2026-11-22)  
**Status:** Specification only; not implemented or benchmarked  
**Update 2026-11-26:** the model choice is revised in [FEASIBILITY.md](FEASIBILITY.md) (Cobra, Apache-2.0, first; ColorFlow fallback only). Architecture and test suites below still apply.  
**Owner:** Local coding agents  
**Priority order:** (1) character consistency, (2) image fidelity, (3) resumability, (4) throughput, (5) UI polish  
**Target:** Private Hugging Face Gradio Space; ZIP/CBZ in, colored ZIP/CBZ out; **100–200 pages/day** under an explicitly controlled budget.

> **Instructions to implementation agents:** Do not start with a full UI. Work through the feasibility gates in order. Record real measurements, attach reproducible tests and sample outputs, and stop at a failed gate. No fabricated benchmarks, success claims, or silent changes of model.

## 1. Verified starting facts and limitations

1. Official model and code: https://github.com/TencentARC/ColorFlow ; pretrained weights: https://huggingface.co/TencentARC/ColorFlow ; research project: https://zhuang2002.github.io/ColorFlow/ . ColorFlow's method includes reference retrieval, in-context colorization and guided super-resolution.
2. The upstream Gradio demo is **single-image-oriented**, requiring input image, manually supplied reference images, input style and sampling settings. Its image retrieval ranks patches drawn from the supplied references; a manga-wide persistent character-ID registry and ZIP job engine are **not supplied out of the box**. See upstream `app.py` (`colorize_image`, retrieval, and UI event handler).
3. Upstream setup documents Python **3.8.5** and pinned **torch 2.0.0**. Current ZeroGPU documentation lists Python **3.10.13 / 3.12.12** and PyTorch **2.8+**. Treat porting as a technical research task, not a dependency bump with guaranteed success.
4. Current ZeroGPU documentation: 48 GB default `large` GPU; 96 GB `xlarge` counts **2×** against quota. Pro tier includes **40 GPU minutes per daily quota window** (reset is 24h after first GPU usage). Beyond this, prepaid credit may be consumed. Check the documentation again when implementing: https://huggingface.co/docs/hub/spaces-zerogpu .
5. The Hugging Face model repository currently lists **approximately 12.8 GB** of files, excluding any separately downloaded base models and temporary cache overhead. Restrict downloads to required variants, verify disk/RAM/VRAM totals and avoid simultaneous model loads where possible.
6. The official repository license is **Academic Software Licence**, restricted to **academic non-commercial** use; its terms are stricter than simply 'free for personal use'. Review the actual license: https://github.com/TencentARC/ColorFlow/blob/main/LICENSE . The model repository's summary metadata may differ from the embedded license; use the authoritative license files and seek permission if intended use is not permitted. Also check base-model, generated-artwork, and dataset licenses. **This is a release blocker, not a footnote.**
7. A public GitHub issue reports one inference lasting ~550 seconds on an RTX 4090. This is anecdotal and not representative of current ZeroGPU performance; it does establish that throughput needs serious investigation: https://github.com/TencentARC/ColorFlow/issues/8 .
8. Space disk is ephemeral. **Zero-spend rule (2026-11-26):** paid persistent storage and Storage Buckets are not allowed. Persist series references, manifests, checkpoints and finished archives in a **private HF dataset repo** (included in PRO private storage), written via `huggingface_hub` from the Space's CPU side.
9. Current ZeroGPU only supports a **Gradio SDK Space**; do not select a Docker Space for the ZeroGPU target. GPU functions need `@spaces.GPU`; the actual CUDA work executes inside the GPU boundary. ZeroGPU has per-call runtime constraints, queueing, version and process-isolation quirks. A 200-page job must be split into **bounded, resumable work units**; don't wrap 200 pages in one GPU call.

## 2. Product scope / user stories

### Must-have (MVP)
- Upload ZIP/CBZ containing 1–200 manga page images (`.png`, `.jpg`, `.jpeg`, `.webp`), with a documented input-size limit configured after load testing.
- Preserve natural page order (`1`, `2`, `10` rather than `1`, `10`, `2`), paths when safe, and the original page-to-output mapping.
- Maintain **persistent, series-scoped character reference libraries**, with versioned character IDs, approved examples, hair/eyes/skin/outfit palettes and an `unknown` state.
- Character/outfit matching uses references and abstains on low confidence. It must not silently assign an arbitrary reference to an unknown character.
- Produce preview samples and a correction/retry workflow before spending a full 100–200-page budget.
- Asynchronous job states, real progress, interrupt/retry/resume, bounded GPU units, checkpoints, download links and an error manifest.
- ZIP output contains one result per successful source page; never silently drop pages. Any incomplete job is clearly labeled and lists failures.
- Access control: private deployment, no public file listing or cross-user reference leakage. Avoid logging manga images, credentials or sensitive raw file names.
- Cost guard: configurable daily GPU budget and preflight estimation. **Hard rule: $0 spend beyond HF PRO.** Stop before the daily quota is exhausted; never consume prepaid credits.

### Should-have (after feasibility passes)
- Panel/crop-aware candidate retrieval; multiple approved references per character, outfit and lighting context.
- Human-in-the-loop review queue for uncertain identifications and inconsistent attribute colors.
- Side-by-side source/colorized/difference gallery with per-page rerun and profile updates.
- Export both `.zip` and optionally `.cbz`, with color profile and inference metadata.

### Out of scope for MVP
- Fully autonomous extraction of canonical character colors from grayscale originals.
- Promise of zero manual review, perfect identity recognition or canonical coloring without references.
- Public multi-user SaaS, manga scraping/downloading, cloud-based paid inference, training a new foundation model.

## 3. Mandatory feasibility gates (complete in order)

| Gate | Action / evidence | Pass criteria | If failed |
|---|---|---|---|
| **G0 — licensing** | Inventory code, weights, base models, dependencies, user's intended private usage. Record explicit permission/interpretation. | Owner can lawfully use the proposed stack in the intended scenario. | **STOP** distribution/deployment; seek permission or evaluate a legally usable alternative. |
| **G1 — official baseline** | Pin upstream commit and run official ColorFlow on a suitable dedicated local/test GPU, 3 grayscale samples + 2 references each. Capture output, wall time, VRAM, error logs, model weights. | Reproducible working inference, proper reference influence, no unexplained artifact loss. | Repair upstream baseline before feature work. |
| **G2 — ZeroGPU compatibility** | Minimal private Gradio Space, supported Python/PyTorch, lazy/early CUDA differences resolved, exactly one GPU-decorated test function, 1–3 images. | Stable builds, GPU acquisition, inference, repeat calls, no per-call abort / state corruption. | Keep a backend interface; use a legally licensed alternative compute path or model; do not claim ZeroGPU support. |
| **G3 — reference/identity** | 20–30 consecutive pages with approved colored character references; test retrieval, outfit variants and human evaluation. | Quality thresholds in §7 met; mis-matches get flagged rather than silently committed. | Improve retrieval/segmentation or require explicit reference selection. |
| **G4 — throughput/cost** | Warm/cold timings for 1/10/25/50 pages; calculate 100- and 200-page forecasts using recorded charged duration, load, queueing, retries. | Daily volume can complete under user's approved budget and acceptable clock time. | Reduce steps/resolution only if quality remains acceptable; otherwise disclose paid compute or lower capacity. |
| **G5 — end-to-end** | 100-page and 200-page archives, interrupt/restart, exact output checks, privacy and ZIP tests. | All P0 tests pass; published manifest, cost report and recovery instructions. | Do not label production ready. |

**Feasibility math:** To fit in 2,400 seconds of daily GPU quota, the *average quota-charged time including per-call overhead* must be **≤ 24 s/page at 100/day** or **≤ 12 s/page at 200/day**. These are required targets, **not observed model speeds**. With `xlarge`, account for the 2× quota multiplier. Track actual charged time instead of assuming it equals model inference wall-clock time. If a measured 200-page run needs 100 GPU minutes, that exceeds the 40-minute included quota by 60 minutes, equivalent to about **$6 of extra GPU credit** at the published $1/10-minute rate; do not spend credits automatically.

## 4. Proposed architecture

```text
Private Gradio UI (upload, series selection, profiles, preview, review, job status, downloads)
   │
   ▼
Archive ingestion → file validation → natural ordering → grayscale/image preprocessing
   │
   ▼
Series-scoped approved reference store ← manual corrections / versioned character profiles
   │
   ▼
Panel/character candidate extraction and reference retrieval
   │                              │
   ├──────── uncertainty? ────────┤──→ human review / abstain
   ▼                              ▼
ColorFlow adapter (configurable model + styles + inference steps)
   │
   ▼
Color consistency and image integrity QA → checkpoint each page / bounded GPU chunk
   │
   ▼
Manifest + ZIP/CBZ packager → private download, retriable failed pages

Private HF dataset repo: profiles, reference images, checkpoints, job manifests, finished artifacts
Temporary disk: staging uploads; deterministic cleanup after completion/expiry
```

### Module boundaries / suggested repo

```text
app.py                  # Gradio UI / routes / permissions; thin only
src/config.py           # limits, budgets, model options, paths
src/archive.py          # safe ZIP/CBZ parse and pack
src/preprocess.py       # normalizing pages, art/text preservation
src/models/base.py      # ColorizationBackend interface
src/models/colorflow.py # ColorFlow integration behind interface
src/identity.py         # series/character/outfit profiles, retrieval and abstention
src/qa.py               # color identity QA + text/line fidelity checks
src/jobs.py             # state machine, chunk/checkpoint/resume/cancel
src/storage.py          # atomic manifests, private HF dataset repo
src/metrics.py          # GPU runtime/quota, quality, tracing
scripts/benchmark.py    # record actual time/VRAM, warm/cold variants
tests/{unit,integration,quality,security,load}/
fixtures/{synthetic,golden}/
docs/{setup,runbook,license,benchmarks}.md
```

Keep the inference backend swappable: `prepare()`, `colorize(page, refs, config)`, `health()`, `metrics()`. This prevents frontend rework if ColorFlow cannot pass G2/G4.

### Reference and identity policy
- Profile key: `series_id`, `character_id`, `outfit_id`, `profile_version`, `reference_image_ids` and approved attribute colors; NEVER a global cross-series ID by default.
- Reference images are user-provided licensed/authorized art or manually approved colored samples. No fabricated 'canonical' colors from grayscale images.
- Maintain multiple examples for front/side/profile, facial expression, hairstyle and outfit. A changed outfit should **not** be force-colored to match an older outfit.
- Retrieve top candidates from approved series references, with **configurable threshold and top-1-vs-top-2 margin**. Return `unknown` or `needs_review` when uncertain.
- For multi-character pages, retrieve at **panel or character crop** level where feasible; global whole-page retrieval alone is insufficient. Be careful with overlapping crops and reuse full-page context in final inference.
- Initially store explicit character/outfit tags in the fixture set. Any fully automatic character recognition is an enhancement and must be independently evaluated.
- Review outcome options: `approve`, `reassign_character`, `new_character`, `select_outfit`, `fix_color`, `reject`. Update versioned reference memory only on explicit approval; never auto-learn from low-confidence output.
- Corrected palette constraints should apply only to confidence-validated character regions/masks, not globally to all pixels (which would corrupt backgrounds and lighting).
- Cache retrieval embeddings by content hash and model version. Invalidate caches when profile or embedding model changes.

### Job state machine and checkpoint semantics

`CREATED → VALIDATED → PREVIEW_READY → QUEUED → RUNNING → {NEEDS_REVIEW | PAUSED_QUOTA | FAILED | COMPLETED_WITH_ERRORS | COMPLETED | CANCELLED}`.

- Manifest saved atomically after every completed page or sufficiently small GPU chunk; include `input_sha256`, model revision, seed, parameters, profile version, per-page status, references, file output hash, timings, errors, retry count.
- Unique IDs per upload/job. A resumed job skips verified, completed pages and reruns only failed/missing pages; use content hashes to prevent duplicates.
- GPU entry granularity: **several pages per bounded chunk** only after measuring per-call caps; no single 200-page GPU call and no one-GPU-call-per-page loop if it wastes too much queue overhead. Keep CPU ZIP preparation and packaging **outside** GPU time.
- Do not mutate shared global `pipeline` state concurrently without locks/isolated workers; ZeroGPU fork boundaries require serializable args/returns and no CUDA tensors returned to CPU process.
- If quota is low: stop before reserving a call that exceeds the configured budget, checkpoint and mark `PAUSED_QUOTA`; do not trigger paid overage unless the user explicitly opted in.
- If run interrupted: partially generated artifacts remain private, verifiable and resumable; temporary uncheckpointed results may be regenerated.

### ZIP output contract

```text
manga_chapter_colored.zip
├── colored/
│   ├── 001.png
│   ├── 002.png
│   └── ...
├── previews/                    # optional; may be omitted for size
├── report.json                   # page mapping, model version, refs, states/errors
└── README.txt                    # includes incomplete-page warning if applicable
```

- Preserve original path/filename mapping in `report.json`, even if normalized filenames are created.
- Do not mark a source page `success` unless its output image exists, is decodable and has verified dimensions/manifest entry.
- ZIP is downloadable only by authorized session/user; disable public indexing or long-lived public links by default.

## 5. Test fixtures and annotation protocol

Create a small, legally usable gold dataset **before** model optimization:

| Fixture | Size | Purpose |
|---|---:|---|
| F1: Synthetic archive | 6 images | Ordering, formats, corruption, nested folders and ZIP edge cases |
| F2: Character continuity | 20–30 pages | 3–5 recurring characters, 2 outfit variants, profile/occlusion changes; human-labeled identities & attributes |
| F3: Challenging content | 20 pages | Dense panels, speech bubbles, dark screentones, double-page spreads, crowded scenes |
| F4: Long chapter | 100 pages | Resumability, memory use, progress and daily budget |
| F5: High-volume | 200 pages | Peak sustained throughput and result completeness |
| F6: Adversarial archives | 5–10 files | ZIP-slip, zip bomb, duplicate names, decompression limits, decompression/image bombs |

**Annotation schema:** for each identifiable appearance, record page, panel/crop, `character_id`, `outfit_id`, attribute(s) (`hair`, `eyes`, `skin`, `jacket`, etc.), expected palette, allowed lighting variations, and acceptable source reference(s). Annotators must mark `unknown` where evidence is insufficient. Keep an immutable evaluation set separate from profile references.

## 6. Test suites — executable cases and pass/fail outcomes

Each suite below contains **six high-value tests**. Agents should turn every case into an automated test where possible; human visual review is mandatory for perceptual quality.

### A. Ingestion & output integrity (A1–A6)

| ID | Stimulus | Expected result |
|---|---|---|
| A1 | ZIP with `1.jpg`, `2.png`, `10.webp` | Natural order is 1, 2, 10; correct output mapping |
| A2 | Nested folders and `.cbz` extension | Correct inclusion, folder names retained or safely normalized; no lost images |
| A3 | Corrupt/unsupported image among valid pages | Per-page descriptive error; valid pages still processed; report shows incomplete result |
| A4 | Duplicate names and mixed-case extensions | Deterministic collision policy, no silent overwrite |
| A5 | Input ZIP with 200 mixed-resolution pages | Each successful page returns decodable image; exact success/failure accounting equals 200 |
| A6 | ZIP creation after intermittent failure | Archive reopens, checksums match manifest, failed pages explicitly enumerated |

### B. Character identity and color continuity (B1–B6)

| ID | Stimulus | Expected result |
|---|---|---|
| B1 | Same character front/side/close-up across 10 pages | Stable approved hair/eye/skin attributes after shading tolerance; no identity swap |
| B2 | Two similar-looking characters on same page | Correct two distinct references or abstention, never forced merge |
| B3 | Same character changes costume | Skin/hair preserved; costume correctly switches `outfit_id` |
| B4 | Previously unseen character / ambiguous silhouette | `unknown`/`needs_review`; no confident incorrect color assignment |
| B5 | Update approved hair color in profile | Only later/reprocessed pages for that profile version change; previous artifacts reproducible |
| B6 | Repeat one page with fixed seed, model and profile | Deterministic-enough output within a documented tolerance; refs and config logged |

### C. Visual quality & content preservation (C1–C6)

| ID | Stimulus | Expected result |
|---|---|---|
| C1 | Dialogue-heavy page | Text and speech-bubble contours remain readable; no invented/deleted glyphs |
| C2 | Dark screentone scene | Shading/line art retained; no major blotches or background bleed |
| C3 | Detailed face and eye highlights | No facial identity distortion; eyes/skin within palette expectations |
| C4 | Multiple panels with distinct lighting | Consistent material colors without flattening intended shadows |
| C5 | Tall manga page / double-page spread | Aspect ratio maintained; no unintended crop or stretched composition |
| C6 | Unknown reference / low-quality result | Quality gate fails visibly; page flagged for user review instead of silently accepted |

### D. Jobs, resume, quota and concurrency (D1–D6)

| ID | Stimulus | Expected result |
|---|---|---|
| D1 | Kill process after 17/100 pages | Relaunch resumes without regenerating verified completed pages |
| D2 | Simulated GPU timeout mid-chunk | Bounded retries with backoff; checkpoint preserved; error reported |
| D3 | Remaining daily quota below next chunk's estimate | `PAUSED_QUOTA`, no additional charged call attempted |
| D4 | Cancel job while running | Graceful stop at safe boundary; downloaded partial output clearly marked incomplete |
| D5 | Two simultaneous jobs with different series | No reference cross-contamination, filename collision or corrupted global model state |
| D6 | Model/character profile version updated mid-job | Job pins initial version; no mixed-color outputs unless user explicitly starts a new job |

### E. Privacy, archive security & persistence (E1–E6)

| ID | Stimulus | Expected result |
|---|---|---|
| E1 | ZIP contains `../../secrets.txt` | Entry rejected; cannot escape staging directory (ZIP-slip prevented) |
| E2 | Malicious compression ratio / extreme pixel dimensions | Ingestion rejected via configured decompression, size and pixel limits |
| E3 | Unauthenticated attempt to access a finished archive | Access denied; output URL not public by default |
| E4 | Restart Space after saving character references | Profiles, images and job manifest reload from the private dataset repo |
| E5 | One user/series tries to access another's profiles | Isolated or denied; no cross-series mixing |
| E6 | Archive logs/cleanup after expiration | Secrets and raw content absent from logs; temporary files cleaned; persistent retention policy respected |

### F. ZeroGPU compatibility and performance (F1–F6)

| ID | Stimulus | Expected result |
|---|---|---|
| F1 | Build Space with documented supported PyTorch/Python | Clean install and boot on target ZeroGPU hardware, no unsupported imports |
| F2 | One-page GPU inference, then warm retry | No CUDA process-boundary error; output CPU-safe; wall/charged-time measurements captured |
| F3 | Sampling step and resolution matrix | Record runtime, reference consistency, fidelity, peak VRAM; make quality–speed curve |
| F4 | `large` vs `xlarge` if permitted | Compare throughput and **2× quota multiplier**; choose lower cost per accepted page |
| F5 | 10/25/50-page chunks across multiple GPU acquisitions | No illegal-duration errors; resumed processing after queue delays |
| F6 | 100-page and 200-page daily simulation | Empirical full accounting: GPU charged time, queue wait, retries, bytes, peak storage, quality pass rate, forecast/cost |

### G. User-facing review and operational behavior (G1–G6)

| ID | Stimulus | Expected result |
|---|---|---|
| G1 | Upload archive and select known series | Displays matched profiles, page count, order, estimated budget before start |
| G2 | Upload new series without refs | Setup wizard requests references; does **not** claim canonical character accuracy |
| G3 | Mark a page as wrong character | Manual reassign/retry; profile changes controlled and versioned |
| G4 | Page needs review amid batch | Review queue displays source/result/reference and supports continue/pause |
| G5 | Job completes with 3 errors out of 200 | UI reports 197 successes + 3 failures; output archive and retry-only action |
| G6 | Space restarts or user closes browser | Job/status/references restored from durable manifests; no false 'completed' banner |

## 7. Quantitative quality and performance acceptance

**Proposed acceptance thresholds (product targets, NOT verified ColorFlow capabilities):**

| Measure | Definition | MVP threshold |
|---|---|---|
| Known-character identity precision | Correct among character assignments made with high confidence | **≥ 98%** on F2/F3 annotated instances |
| Unknown-character false assignment | Wrong confident assignment for genuinely unknown characters | **≤ 1%** on adversarial annotated appearances |
| Character attribute continuity | Approved hair/skin/eye color remains consistent across repeated appearances (allow real lighting variations) | **≥ 95%** of annotated known-attribute appearances |
| Critical visible mistakes | Wrong character identity, wrong signature attribute, unreadable text or major shape corruption | **0 unreviewed critical issues** in 20-page release sample |
| Visual fidelity approval | Reviewer approves linework, text, panel borders and coloring | **≥ 90%** pages in F2/F3 without manual image retouching |
| Page accounting | Accepted + failed + skipped equals uploaded supported pages | **100%** |
| Resume correctness | Completed page hashes unchanged after restart | **100%** |
| Cost guard | Unapproved GPU credit spending | **$0** |
| Daily throughput | 100–200 accepted pages per day, measured across actual target HW | **G4 conditional**; must pass measured cost and quota limits |

Evaluation details:
- Use a blinded review of repeated character crops side by side. Record per-attribute pass/fail, not only an overall subjective score.
- Candidate metric: median color distance (e.g., perceptual ΔE on correctly segmented hair or coat masks) against an approved palette, **after allowing illumination and artistic shading**; do not compare raw whole-page histograms.
- A low-confidence result that is flagged for review is safer than an apparently confident wrong identity; report **precision, recall, abstention rate, and manual-review burden** separately.
- Require at least two distinct reviewers for a disputed gold-set failure; keep failure examples in `docs/benchmarks.md` with job/model/seed/ref version.
- Measure cold start and cached warm operation separately. Sampling-step reductions cannot be accepted without re-running character continuity and fidelity suites.

## 8. Agent work allocation and deliverables

**Agent 0 — Technical lead / gatekeeper**  
- Produce `docs/license.md`, pinned upstream commit, dependency map, risk register and decision log; manage G0–G5 signoffs.
- No deployment if the license is not compatible with the actual intended use.

**Agent 1 — ColorFlow feasibility & benchmarks**  
- Reproduce upstream inference; build supported-version compatibility matrix; run minimal ZeroGPU proof of concept; profile CPU RAM, VRAM, disk, GPU quota and per-page latency.
- Deliver `scripts/benchmark.py`, `docs/benchmarks.md`, reproducible 3-image comparison, and G1/G2/G4 evidence.
- Do not invent faster results or replace ColorFlow silently.

**Agent 2 — Character consistency engine**  
- Implement typed `SeriesProfile`, `CharacterProfile`, `OutfitProfile`, reference retrieval, confidence/abstention policy and per-page provenance.
- Build F2 annotation set; report top-1/top-3 identification and attributes across pages; provide corrections and versioning; handle same-character-different-outfit cases.
- Deliver tests B1–B6 and C1–C6.

**Agent 3 — Batch pipeline & persistence**  
- Build safe ZIP/CBZ ingestion, natural ordering, per-page output manifest, job state machine, atomic checkpoints and restart/resume, private dataset-repo storage.
- Deliver tests A1–A6, D1–D6 and E1/E2/E4/E6.

**Agent 4 — Hugging Face Gradio UI & privacy**  
- Build upload, series setup, budget preview, review queue, progress, cancel/retry, downloaded archive and private access control.
- Use only backend APIs; no model weights in UI state or unsafe public links.
- Deliver tests G1–G6 and E3/E5.

**Agent 5 — QA & performance integrator**  
- Implement reproducible fixtures and full suite automation; run 100/200-page experiments and visual reviews; validate quota, cost and memory leaks.
- Deliver final pass/fail matrix and an operational runbook with rollback, storage retention and troubleshooting.

**Suggested ordering:** Agent 0 → Agent 1 (stop/go) → Agent 2 + Agent 3 in parallel → Agent 4 → Agent 5. Re-run Agent 1 profiling whenever model steps, code, inference resolution or GPU selection change.

## 9. Definition of done

A production-ready result must include:

- [ ] G0–G5 documented as PASS with source links and test evidence.
- [ ] No unresolved license restriction for intended usage.
- [ ] Private Gradio Space builds and runs on the target supported runtime.
- [ ] Reference library persists; identities/outfits explicit; unknowns abstain.
- [ ] 100/200-page ZIP/CBZ workflow tested with no missing pages or silent overwrites.
- [ ] Zero unreviewed critical visual errors in the acceptance sample.
- [ ] Deterministic archive names, manifest hashes, versioned profiles and checkpoint/resume verified.
- [ ] Real charged GPU time, queue time, throughput and paid-credit projection documented.
- [ ] Budget guard prevents any prepaid-credit usage ($0 beyond PRO).
- [ ] Security, storage retention and private downloads tested.
- [ ] README includes run/setup commands, environment settings, HF Space configuration, dataset-repo storage setup and a troubleshooting/rollback guide.

**If any item is not satisfied:** Ship a clearly named `RESEARCH_PROTOTYPE` with explicit known limitations; do not label it `READY_FOR_200_PAGES_PER_DAY`.

## 10. Copy/paste master instruction for the lead agent

> You are the lead engineer for a private, reference-guided manga colorizer using TencentARC ColorFlow, ideally on a Hugging Face Pro ZeroGPU Gradio Space. The system must ingest ZIP/CBZ files of 100–200 manga pages per day, retain per-series approved character/outfit references, preserve text and line art, flag uncertain characters, checkpoint every small unit, resume after interruptions and return a complete ZIP with transparent page/error manifest. Prioritize consistency and image fidelity over throughput. Follow the attached *ColorFlow Manga Colorizer — Agent-Ready Implementation and Test Plan* exactly. **Do not begin full implementation until G0 licensing, G1 local inference, and G2 ZeroGPU compatibility have passed.** Perform real measurements for G4, obey a hard no-unapproved-paid-credit budget, and never claim 200 pages/day can fit the included quota without proving it. Split work by the agent roles in §8. Report PASS/FAIL/NOT_RUN, evidence, commands, output links and unresolved blockers for every gate and test suite. If ColorFlow is infeasible or use is not licensed, stop and present measured alternatives; do not silently substitute a different model.

## Primary references

- Official ColorFlow repository and docs — https://github.com/TencentARC/ColorFlow
- Official ColorFlow license — https://github.com/TencentARC/ColorFlow/blob/main/LICENSE
- ColorFlow model files — https://huggingface.co/TencentARC/ColorFlow/tree/main
- ColorFlow research project — https://zhuang2002.github.io/ColorFlow/
- HF ZeroGPU specifications and quotas — https://huggingface.co/docs/hub/spaces-zerogpu
- HF Spaces persistence — https://huggingface.co/docs/hub/spaces-storage
- Historical user performance report — https://github.com/TencentARC/ColorFlow/issues/8
