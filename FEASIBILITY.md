# Feasibility: model choice and test protocol

**Date:** 2026-11-26 · **Status:** Cobra runs on ZeroGPU at ~4 s/page (T1, T2, T4 pass on speed); human review of output quality and cross-page consistency pending. All inference runs on ZeroGPU, never locally.
This document supersedes the model choice in `PLAN.md` (which assumed ColorFlow). The rest of
`PLAN.md` (job engine, ZIP contract, test suites) still applies, with the backend swapped.

## 1. Hard constraints

| Constraint | Value | Source |
|---|---|---|
| ZeroGPU quota (PRO) | **40 min/day** included, resets 24 h after first use | [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu) |
| GPU | `large` = half RTX Pro 6000 Blackwell, 48 GB (1× quota); `xlarge` = 96 GB (2× quota) | same |
| Runtime | Gradio SDK only; Python 3.10.13 / 3.12.12; PyTorch 2.8–2.13 | same |
| Overage | prepaid credits at $1 / 10 min, **billed automatically** once quota is used up | same |
| Budget per page for 200 pages/day | **≤ 12 s** charged GPU time per page (incl. call overhead) | 2400 s / 200 |
| Budget per page for 100 pages/day | ≤ 24 s | 2400 s / 100 |

**Zero-spend rule:** nothing beyond the HF PRO subscription. Overage is billed automatically if the
account has credits, so keep the credit balance at $0 (calls then fail instead of billing), and the
app's budget guard must pause jobs before the quota runs out. Persistent data goes in a private
HF dataset repo, not paid Space storage or Storage Buckets.

## 2. Options considered

| Option | Code / weights license | Built for | Consistency mechanism | Status on ZeroGPU | Verdict |
|---|---|---|---|---|---|
| **Cobra** (SIGGRAPH 2025, same authors as ColorFlow) | **Apache-2.0** / Apache-2.0; base PixArt-α (OpenRAIL++) | Comic line art and screentoned pages ("shadow" mode) | Retrieves up to 200+ reference patches per page (CLIP similarity, KV-cached causal sparse DiT) | Official Space is in BUILD_ERROR; **we ported it** to torch 2.8 / py3.12 | **Test first** |
| ColorFlow (plan's original pick) | **Academic Software Licence** (non-commercial *academic* use) | Manga sequences | Retrieval, but ≤ 12 references, 3-stage SD pipeline | Official Space in BUILD_ERROR; torch 2.0 → 2.8 port needed; a user reported ~550 s/image on a 4090 | Fallback only. Its successor Cobra reports better color-ID consistency in its paper |
| MangaNinja (CVPR 2025) | Unclear: GitHub declares none; a third party reports CC BY-NC | Single-character line art with a matching reference | Patch matching + manual point hints | Community Spaces in RUNTIME_ERROR | Weak fit for multi-character pages |
| FLUX.2 [klein] 4B (multi-reference image editing) | **Apache-2.0** (4B only; 9B is non-commercial) | General image editing, not manga colorization | Pass character sheets as reference images plus a prompt | Should fit easily; diffusers support | **Plan B** if Cobra quality or speed fails. Risk: may alter line art or text (mitigated by the detail-restore post-process below) |
| Automatic colorizers without references (e.g. manga-colorization-v2) | varies | Fast, even on CPU | None | n/a | Rejected: no character consistency, which is requirement #1 |

Why Cobra first: it is the only candidate that (a) is licensed for your use without
interpretation questions, (b) was trained specifically for comic colorization with large
reference sets, which is exactly the "same character, same colors across 200 pages" problem,
and (c) has a small footprint. It needs about 7.6 GB of weights. PixArt's 19 GB T5 text
encoder is skipped because Cobra ships precomputed prompt embeddings.

Speed is **unknown** until measured. Cobra defaults to 10 sampling steps at about 0.6–0.7 MP
(15 aspect-ratio buckets from 800×800 to 576×1184), followed by a 1.5× guided super-resolution.

## 3. How character consistency works with Cobra (and what you need to provide)

Cobra does **not** identify characters. For each page it splits the page into 4 overlapping
quadrants, finds the most similar colored reference patches (CLIP), and conditions the
colorization on them. Consistency therefore depends on the **reference library** you give it:

1. **Series reference library (required):** colored images of the cast. Good sources are
   official color pages, covers, anime screenshots, or pages you colored yourself. Aim for
   3–10 images covering the main characters and their usual outfits.
2. **Chaining (optional, tested via `--chain`):** feed approved colored pages back as
   references for later pages in the chapter. This propagates the chapter's palette.
3. The character-ID registry and abstention logic in PLAN.md is deferred. It is only worth
   building if the gate-G3 test shows identity swaps that a better reference library can't fix.

## 4. Test protocol (spends quota; run in order and stop at a failure)

All runs go to a **private** Space (`main/scripts/deploy_space.py` refuses public ones).
Record quota on https://huggingface.co/settings/billing before and after each step.

| Step | What | Quota estimate | Pass criteria |
|---|---|---|---|
| T1 | Deploy; colorize Cobra's example pages on the Space (G2) | ~1–2 min | Space builds; GPU call succeeds twice in a row; peak VRAM recorded |
| T2 | 4–8 pages of **your** manga + 3–10 colored references, steps 10, top-k 3 | ~2–4 min | Colors follow the references; text and lines readable |
| T3 | Throughput matrix: steps {6, 10, 16} × chunk size {1, 4}, ~4 pages each | ~5–10 min | Measured s/page ≤ 12 (200/day) or ≤ 24 (100/day) at acceptable quality |
| T4 | 20–30 consecutive pages, with and without `--chain` (G3) | ~5–10 min | Same character keeps hair, eye and skin colors; no identity swaps |

Total: under about 25 min, i.e. within one day's quota.

**Decision after T3/T4:**
- Quality OK and ≤ 12 s/page → build the full app on Cobra (PLAN.md §4 architecture).
- Quality OK, 12–24 s/page → 100–200 pages/day by splitting across quota windows,
  lowering steps, or paying credits for the excess. You decide which.
- Quality not OK → run the same protocol with FLUX.2 [klein] 4B behind the same backend
  interface (`main/colorizer/base.py`).

## 5. Results

Throughput so far (≈ 4.3 GPU-minutes spent on all tests today): **~4 s of GPU per page** (batched 4 per call) → 200 pages ≈ 13–14 GPU-minutes,
about a third of the daily 40-minute quota, *if* charged time ≈ function time. Confirm against the
billing page before relying on it (T3).

| Step | Date | Result | Evidence |
|---|---|---|---|
| T1 | 2026-11-26 | **PASS** | Space `kaushikpaul/manga-colorization-probe` (private) builds with torch 2.8.0 / py3.12 / gradio 5.49.1. Cobra example page, cold + warm calls: 5.0 / 5.4 s GPU-function time, 1.3–1.7 s queue+acquire, 13.2 GB peak VRAM on `RTX PRO 6000 Blackwell MIG 2g.48gb`. Stage split: diffusion 2.8 s, guided SR 1.3 s, reference index 0.7 s, retrieval 0.2 s, line extraction 0.1 s. Visual: main character colors follow references; some slips (one cloak blue→green, ice effect turned fire-colored, background tone). |
| T2 | 2026-11-26 | **PASS (speed)**, quality review pending | 3 user archives × 4 pages, 1 GPU call each, only the colored cover as reference: 12/12 pages succeeded, 3.67–3.97 s GPU/page, peak VRAM 13.3 GB. Output 1008×1440 (raw) or full source res (`_detail`). Reference similarity 0.43–0.71 (vs 0.80–0.83 on the example): a single cover is a thin reference set. |
| T3 | | NOT_RUN | |
| T4 | 2026-11-26 | **PASS (speed + retrieval)**, visual consistency review pending | 20 consecutive pages (archive 659459, cover as the only seed reference), 5 calls × 4 pages, with and without `--chain`. 40/40 pages succeeded. No chain: 4.05 s GPU/page, mean reference similarity 0.61. Chain: 4.2 s GPU/page, mean similarity 0.73 overall and 0.77–0.80 from chunk 2 on (comparable to the upstream example's 0.80–0.83). Cost to fix later: re-indexing the growing reference set rose from 0.4 s to 2.1 s per call, so cache embeddings by content hash and cap the set. Outputs: `output/benchmarks/t4_659459_{nochain,chain}/`. |

## 6. Color depth and variety (2026-11-26)

User review of T2: the `_detail` output (source luma + model chroma) is preferred over raw,
but colors looked faded and every background took the cover's palette.

**Depth:** CPU post-process presets (`main/colorizer/postprocess.py`), no GPU cost. The user
picked `subtle` (mean chroma +45 %, luma −3 %); it is now the default.

**Variety:** Cobra copies colors from the most similar reference patches, so with only a cover
as reference everything inherits the cover's palette. We generated a generic color library
(40 people-free scenes + 16 generic characters, FLUX.2 [klein] 4B, 82 s GPU once) and added it
as a second retrieval pool. Four pages each from two multi-character archives:

| Variant | 273529 chroma / hues / entropy | 406030 chroma / hues / entropy | GPU s/page |
|---|---|---|---|
| A: cover only (top-k 3) | 10.6 / 6.50 / 2.37 | 12.8 / 5.00 / 2.28 | 4.2–4.4 |
| B: cover + scenes (library 2) | 11.5 / 6.00 / 2.46 | 12.1 / 5.25 / 2.30 | 5.5–5.7 |
| E: cover top-k 2 + library 4 | 12.4 / 6.00 / 2.28 | 11.3 / 6.00 / 2.36 | 6.2–6.3 |
| F: library only (no cover) | 15.2 / 7.25 / 2.73 | 8.5 / 5.25 / 2.08 | 5.7–6.0 |

Archive 335992 has no color pages; library-only + chaining colorized 8/8 pages (chroma 19.9).

Findings: the library helps modestly and inconsistently, because Cobra favors its closest
match (series similarity 0.72 vs library 0.55–0.58). The extra cost is almost entirely
re-indexing the library in every call (6.7 s per resolution), which caching removes.
Visual review pending: `output/benchmarks/compare_library_{273529,406030}/`.

**User verdict on the library variants:** `E` (cover top-k 2 + library 4, "lib_heavy") looked
best; it is now the default. Caching the library embeddings (#10) cut its cost from 6.2 to
**4.6 GPU s/page** (first call after a Space restart pays ~6.5 s once).

**Two-pass backgrounds (experimental, #11):** characters from the series-guided pass,
everything else from a library-only pass, joined with an anime-seg character mask (CPU, no
quota). Same 4 pages × 2 archives:

| | Single pass (lib_heavy) | Two-pass |
|---|---|---|
| GPU s/page | 4.6 | 8.4 (≈ 285 pages/day of quota) |
| 273529 chroma / hues / entropy | 13.3 / 5.50 / 2.23 | 13.8 / 5.50 / 2.25 |
| 406030 chroma / hues / entropy | 11.3 / 6.00 / 2.36 | 12.1 / 6.25 / 2.59 |

anime-seg classed 53–93 % of most test pages as character (close-up panels), so the second
pass recolors little. Off by default pending visual review:
`output/benchmarks/compare_two_pass_{273529,406030}/` (single | two-pass) and the
`_mask` files in `output/benchmarks/lib_*_H_two_pass/colored/`.

## 7. Performance (2026-11-26)

Per-page GPU time with the current defaults (cover top-k 2 + scene library 2, cached library
index) breaks down as roughly diffusion 2.8 s, guided super-resolution 1.3 s, retrieval 0.3 s,
line extraction 0.2 s, plus 0.4 s per call to embed the series references. Attention already
runs through PyTorch SDPA.

**Guided super-resolution is now skipped by default.** It only sharpens Cobra's raw output. The
product output (`_detail`) takes line art, text and screentone from the source page and only
chroma plus blurred shading from the model, so SR barely reaches it. Same 4 pages × 2 archives,
same seed (`output/benchmarks/perf_{406030,273529}_{sr,nosr}`, sheets in
`output/benchmarks/compare_sr_*`):

| | SR on | SR off |
|---|---|---|
| GPU s per 4-page call (273529, warm) | 17.2 | 11.5 (−33 %) |
| median page s (406030 / 273529) | 4.06 / 3.88 | 2.88 / 2.66 |
| `_detail` difference | — | PSNR 40.7–45.0 dB, mean ΔCb/ΔCr < 1 (of 255) |
| chroma / hue entropy (406030) | 11.12 / 2.29 | 11.06 / 2.34 |

No visible difference even at 2× zoom on the most-changed region
(`compare_sr_406030/010_zoom_worst.jpg`). Daily capacity rises from ~540 to ~800 pages of
GPU-function time (the quota counts somewhat more than that).

Not pursued: fewer diffusion steps (changes the output), `torch.compile`/AoT (compile time comes
out of the same quota on every Space restart; gain unproven on this fork), batching pages
through the DiT (already ~10k tokens per page, unlikely to help on a MIG slice).

**Chaining as a separate pool (2026-11-26, #18).** The previous call's finished pages go in
their own pool (1 patch per quadrant) next to the cover (2) and the scene library (2), so they
can't displace the cover. 12 consecutive pages of 406030 (009–020), same seed
(`output/benchmarks/chain2_406030_{nochain,chain}`, sheets in `compare_chain2_406030/`):

| | No chain | Chain |
|---|---|---|
| GPU s per 4-page call | 12.3 | 13.4 (+0.4 s/page) |
| consecutive-page hue-histogram distance (lower = steadier) | 0.74 | 0.68 |
| visible changes | — | page 018: a dark-skinned character's head turned red |

Slightly steadier on average, with a visible regression on one page, so it is **off by default**
(an option in the app). Both variants color that dark-skinned character blue in several
panels: Cobra reads dark screentone skin as blue clothing. Neither chaining nor the library fixes it.
Reference embeddings are now cached by content hash across calls (the cover is embedded once).
