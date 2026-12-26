# Future fixes

**Next step:** 2026-12-26 switched CCIP to `ccip-caformer_b36-24` (PR #142, Space `d89582d7`, 0 extra GPU/Colab cost) after benchmarking all 9 models against 2025–2026 releases, then live-retested full 50-page `b630de` (47 grayscale + 3 color, `238.9 s` worker, `131.2 s` GPU function, `138.4 s` Hub quota = `2.94 s/page`, temp job deleted, 0 GCS leftovers): fixed `p08` & `p27` middle-panel red hair → black and fixed `p44` top panel (second wife's brown bob, wrongly turned black by old CCIP on `c944b443`, now stays brown matching `p43`), with one regression — `p42` bottom-left (second wife's bob) stayed navy blue and `p30` stayed brown because `hair.py`'s similarity gates (`LOCAL_SIM=0.78`, `BLACK_NEIGHBOR_PAIR=0.75`, `BLACK_SIMILARITY=0.68`) were tuned on the looser `caformer-24-randaug-pruned` cosine scale (`0.178` vs `b36-24`'s `0.213` optimal distance). **0 High** issues remain. Next: recalibrate `hair.py` CCIP similarity thresholds offline via `/identity_inputs` (0 GPU) for `b36-24` (recovering `b630de` `p42` bottom-left & `p30` while keeping `p44` top, Gitei `p6:1`, and `aab768` clean), then audit the owner's next fresh uploads on Space `d89582d7`.
Read [AGENTS.md](AGENTS.md) for operating rules and [QUALITY.md](QUALITY.md) for past experiments.

**GPU budget:** 40 minutes/day shared across Spaces. Keep the 3-minute reserve. Check live
quota and state expected cost before GPU tests. Increase charged GPU seconds per grayscale
page only for substantial, repeatable quality gains across archives. Report regressions.

## Performance baseline · 2026-12-12

[PR #81](https://github.com/Kaushik-Paul/Manga-Colorization/pull/81) reused 47 AnimeSeg maps.
Same ZIP (`20261206-163822-d1d85f`), 45 grayscale pages, 3 color references, batches of 16/16/13.

| Metric | Dec 6 | Dec 12 |
|---|---:|---:|
| Worker start to finish | 483.49 s | 362.01 s |
| Per grayscale page | 10.74 s | 8.04 s |
| GPU function time | 134.5 s | 120.1 s |
| Hub quota charged | Unknown | 131.06 s (2.91 s/page) |

Worker time fell **25.1%**. Runs on different days cannot isolate the cache's contribution.
All 48 images and the extra file matched byte for byte, with identical names and order.
Repeat these checks for speed changes and compare actual Hub charges under the same settings.
This baseline predates the clothes fix ([PR #88](https://github.com/Kaushik-Paul/Manga-Colorization/pull/88)),
which adds CPU time to the pass after a job: hair and clothes together took 51.7 s for Shinkansen's 66 pages.
The censor detector (2026-12-19) adds about 0.6 s of skin-hint CPU per page. The bare-box flood
(2026-12-19) adds about 1 s (anime-seg) on pages with a bare box AnimeSeg missed (db9102: 3.2–4.4 s per page).
On 2026-12-19 the same ZIP took 443.6 s worker time, 135.4 s GPU function time and 147.6 s of Hub
quota (3.28 s/page). The extra worker time is the clothes fix plus the censor detector (not timed
apart); the GPU pass is unchanged.

## CPU experiments · untested

1. **Reuse head detections.** `SkinHinter.dark_bodies` and `HairFixer._fix` use the same detector
   and threshold. If timing warrants it, cache successful results per job, including empty
   detections. Match exact inputs, preserve box order and recompute on a miss or resume.
2. **Check double encoding.** The hair and clothes fixes re-encode changed JPEG/WebP pages.
   Inspect text and screentones outside the fixed regions. Only test temporary lossless intermediates if damage is
   visible. Measure disk use, CPU time and output size, and preserve resume behavior.

## Quality watchlist

Revisit if new uploads show visible defects. IDs are job suffixes. Pages start at 1. Rows are
sorted by severity:

- **High:** wrong colors on main characters on many pages or in most archives. Fix first.
- **Medium:** clearly visible, but limited to some pages or archives.
- **Low:** mild, rare or already acceptable. Act only if new uploads make it worse.

| Severity | Issue | Example | What to check |
|---|---|---|---|
| Medium | Uncolored white/gray or blue bare skin where both detectors miss | `a1d89b` (`f97957`) p23 bottom-right (blue naked man/legs), p24 (blue arm), p29, p32 (blue naked man/back), p34, p38 bottom panel (sky-blue breasts); `039c41` (`33a855`) p21 lower-right white butt, p33 teal right thigh; `39a28e` (`0b721a`) p28 pale blue butt/crotch; milder: `27a600` (`927112`) p10 background butt, `fb5af9` (`c266e1`) p56 top-left pale breast, p60 edge cyan penis | PRs #120–#121, #124–#125, #129 (`jacko`/`jackx` in `POSE_BARE`), and #130 (`nipple_f`-confirmed `bust` & 2× standalone `nipple_f`) fixed `23a198`/`355eed` p37/p40, `c266e1`/`fb5af9` p29/p49/p51/p56/p64, `1c89a4` p58/p74, `927112`/`27a600` p10/p11, `33a855`/`039c41` p41, `0b721a`/`39a28e` p12, and `3f419e`/`b630de` p28/p30/p44 live (`a50b88`/`db9102` p9 & p26 right verified clothed panties/blouse on `/skin_hint_inputs`). Remaining pages emit 0 bare/pose/`nipple_f` boxes and 0 % AnimeSeg skin on sketchy or extreme close-up crops (`a1d89b` p23/29/34/38 bottom, `039c41` p33, `39a28e` p28, `fb5af9` p60). Rejected offline: character-masking `reference_palette`; unbounded or panel-bounded `bare_flood` from censor boxes or relaxing `fallback_mask` outside boxes when `anime-seg` misses (leaks onto gray walls, hair, and speech bubbles on `a1d89b` p24/32/38 and `039c41` p21/33). |
| Medium | Dark hair turns red, orange or drifts across pages | `b630de` (`3f419e`) p42 bottom-left navy bob & p30 brown (post-PR #142 `b36-24` threshold drift); `11f033` (`422b47`) p68 bottom-left gray-blond (`tone=175`); `39a28e` (`0b721a`) p55 guy's hair purple (not on cover); milder: `b6bf97` p30, Netorase p20 | PRs #122, #128 (`_guard_chunk0`), #135 (band-0 `band_distance`), #136 (cross-page CCIP local consensus), #139 (confirmed-neighbor support), #140 (partial-streak sampling), and #142 (`ccip-caformer_b36-24`) fixed `355eed` (`23a198`) p21/p23/p30 top-left & nape sheen/p34/p41 and `b630de` p7/p8/p13/p26/p27/p35/p40/p44 top (second wife's brown bob no longer turned black) live, plus `11f033` p13, `88f4b9` p15/35/46/60, `0b721a` p11/42, and `7cefd9` p30 offline. On the `d89582d7` full 50p `b630de` retest, `p42` bottom-left stayed navy blue and `p30` stayed brown because `b36-24`'s sharper cosine space needs recalibrated `LOCAL_SIM` / `BLACK_NEIGHBOR_PAIR` / `BLACK_SIMILARITY` gates (tunable offline via `/identity_inputs`, 0 GPU). Detector/tone-limited: `11f033` p68 (`tone=175` outside `126–133`) and `39a28e` p55 (minor non-cover character). |
| Medium | Male / unboxed pubic hair in the wrong color | `0be05c` p18, p20 (red); `a1d89b` (`f97957`) p23, p24 top panel (blue), p32 (reddish); `355eed` (`23a198`) p6 middle-right (blue); `cf80c5` p23; milder dark reddish-brown: `7382f7` p81, `27a600` (`927112`) p13 | Probed on `/skin_hint_inputs`: `a1d89b` p32 emits only `penis` boxes (0 `pussy`, 0 `nopan`); `a1d89b` p24 gets a neutral hint but Cobra still tints it blue from cover jeans/rattle; `355eed` p6 middle-right emits 0 boxes on that panel; `0be05c` p18 labels the hair class 11 (p20 has no box on the bottom panel); `7382f7` p81 hair is a thin rim on a mosaic (`gaps=160 < 190`); `27a600` p13 dense black hair exceeds `PUBIC_MAX_INK` (reads dark brown, mild). Rejected visually (2026-12-25): outside-box `penis` `_ink_patches` rules hit shirt flies (`0be05c` p20), panel borders (`0be05c` p21), and SFX text (`a1d89b` p32). |
| Medium | Garment color drift | `84bfce` p12 red jeans, p14 orange tee; `432f8b` p22; `ca9729` p9/p10 brown jeans (headless/turned panels) | The clothes fix seeds only clothes touching the torso box below a head, and misses unassigned/headless panels. (`23a198` p29's neon-green sleeve was fixed by PR #117 palette cluster pruning.) Rejected: a white cover garment as an anchor (2026-12-13); seeding anywhere in the body area (2026-12-19: half garments, a towel turned pink). `84bfce` p12's jeans are also drawn below the cover's gray range. Keep `432f8b` p35's gray object and `410d49` p83's two-tone skirt from getting worse. |
| Low | Mild pink/yellow local glow on crotch/thighs | `588ae0` p135 (pink crotch glow + yellow thighs); `f97957` (`103090`) p23 (magenta pussy) | PR #124 (`filter_reference_pages`) dropped the purple/pink duotone inner flaps & TOC (`82684a` p2/p4/p207) and neon scanlator credits (`588ae0` p185), fixing `82684a` p162 and p189 live (`9a6c58`, 0 magenta bleed across all 16 pages). `588ae0` p135's local glow came from the cover's own yellow title/roses (not p185); downgraded from Medium to Low. |
| Low | Segmented white edge strips on full-bleed pages | `f97957` (`103090`) p9 left pink strip | `paper_margin_mask` (PR #114) cleaned 17/31 tinted borders on `f97957` (`p19, p23, p37, p41` → 0.0) and 100 % of tinted borders on `23a198` (`a86988`), skipping edge strips split below 50 % of one edge on full-bleed pages so full-bleed white limbs (`927112` p7, p9) stay safe. Act only if it bothers reading. |
| Low | Blonde hair turns silver | `437b02` p12, p19, p25, p31, p36 | PR #124 now filters out `437b02` p68 (lavender/silver storyboard preview page, `nat_skin=0.000`) from series references. Recheck if `437b02` is reconverted. |
| Low | Bare-box flood tints skin khaki or orange | `db9102` p30 (khaki), p23 (more orange) | The series ramp from a tan cover is yellowish (Cb −16, Cr +9 at gray 200). Still better than gray; act only if more archives read olive. |
| Low | Fixed black hair reads neutral gray | `3f419e` (wife's auburn-black cover hair) | The black-hair profile caps chroma at 6, so drifted red hair goes dark gray, not dark brown. Act only if it looks wrong next to the cover. |
| Low | Fluids colored yellow | `03ebf1` p24 (semen) | Gray-toned fluid takes the page's warm cast. Act only if it recurs. |
| Low | Missed heads | `576b0e` p48, `694fab` p25 | Turned or cropped heads. Check identity before recoloring. |
| Low | Reddish hair edges | `576b0e` p21, 26, 48, 50 | Strands labeled background. Avoid dark clothing. |
| Low | Wrong character | Gitei `fb6c94` p17 (p6:1 fixed by PR #142) | PR #142 (`ccip-caformer_b36-24`) cut wrong `W↔Y` assignments on Gitei's 288 labeled heads from 8 → 4 (precision 95.7 % → 97.5 %, fixing `p6:1`, `p7:2`, `p10:6`, `p30:1`; verified on live `/identity_inputs`) and cut husband `H` collisions 18/19 → 2/19. Preserve `p89:1` when recalibrating `b36-24` thresholds. |
| Low | One cover character claims most heads | `aab768`: clothes fix off for her | Recheck offline via `/identity_inputs` (0 GPU) with `ccip-caformer_b36-24` (9× fewer off-cover collisions on Gitei) to see if her head share now drops safely below 70 % without recoloring the man in glasses (`p14`, `p21`). |
| Low | Tan spills onto cap or hair | `2eb818` | Act only if the spill visibly changes colors. |
| Low | Too few assigned heads | `b6bf97`, 26 of 416 assigned | Looks fine. Keep the 15-head minimum. |
| Low | Pubic hair keeps a reddish tint | d1d85f `16d182` p11 (Cr +46 → +32 after the censor hint) | Reads dark reddish-brown, not red. Act only if more pages stay visibly red. |
| Low | A page's first hint shifts all its colors | `7e77e4` p48 (wall mauve → lavender, 27 % of pixels) | The `nopan` pubic hint can be a page's only hint; the censor hint skips such pages. Act only if more pages like p48 show up. |

For hair tests, replay `HairFixer.fix` on uncorrected pages. Gitei's 288 identity labels are in
`manga_testing/notes/gitei_head_labels.json`. Bucket jobs expire after 30 days.
