# Future fixes

**Next step:** 2026-12-25 second pass fixed and live-verified **Medium** reference-pollution and cool-guard bugs (PRs #124–#125, Space `16c09b3f`, 82 grayscale pages across `82684a` and full 66p 0-cover `c266e1`, 0 regressions): `82684a` `p162`/`p189` bubblegum-magenta bleed is gone, and `c266e1` `p49`/`p51`/`p56`/`p64` cyan skin/glow and dead-gray bare skin are fixed (chunks 1–4 cyan down > 60 %). No High issues remain. Next: audit the owner's next real uploads, or investigate remaining **Medium** items below — sketchy/sweat-textured bare skin (`f97957` p29/p32/p34/p38), unguarded chunk-0 cool tints on 0-cover archives (`c266e1` p16), garment color drift (`84bfce` p12/p14, `432f8b` p22), or dark-skin segmentation (`50e2b5` p15/p30).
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
| Medium | Uncolored white/gray or blue bare skin where both detectors miss | `f97957` (`103090`) p23 bottom-right (blue naked man/legs), p24 (blue arm), p29, p32 (blue naked man/back), p34, p38 bottom panel (sky-blue breasts); `7e2266` (`33a855`) p21 white butt, p33/p41 teal thigh; `a75e82` p9 butt, p26, p68 left panel; `588ae0` p168; `927112` p3, p10–p11; `1c89a4` p58, p74; milder on `c266e1`: p29 top-left pale butt, p56 top-left pale breast, p60 edge cyan penis | PR #120 (capping `pubic_hair_mask`/`censor_hair_mask`), PR #121 (censor-overlapping `POSE_BARE`), PR #124 (filtering B&W colored-bubble pages like `0b721a` p59–p60 out of series refs), and PR #125 (cyan-aware 0-cover bootstrap + `cool_min_share=0.05` + full cool-guard pull) fixed `23a198` p37/p40 and `c266e1` p49/p51/p56/p64 live (chunks 1–4 cyan dropped > 60 %). Remaining cause: sketchy/sweat-textured styles (`f97957`) where AnimeSeg v3 returns 0.0 % skin and `booru_yolo` labels bare breasts `bust` (`p29`, `p34`) or emits 0 bare boxes (`p38` bottom), while the cover genuinely has blue jeans + rattle. Recheck `0b721a` p12/p28 on next reconversion. |
| Medium | Dark hair turns red, orange or drifts across pages | `3f419e` / `d21e06` p28 (head `own=0.675`), p7; `23a198` p30 top-right profile head (purple-blue), old man yellow/white (not on cover); `422b47` p13, p63, p68 (teacher, not on a cover); `88f4b9` p60; `82684a` p95 (lavender close-up hair); `c266e1` p16 bottom-left blue hair (unguarded chunk 0); milder: `b6bf97` p30, Netorase p20 | PR #122 fixed both huge reddish-brown heads on `23a198` p34 live (`a86988`). Full 50-page `/identity_inputs` on `3f419e` confirmed PR #96 (`group_covers`) already fixes `p27` (`own=0.719–0.800`), `p35` middle-panel bob is the second wife, and `p28` (`own=0.675`) sits 0.005 below `BLACK_SIMILARITY=0.68` (lowering risks brown-bob false positives at `0.66`). `23a198` p30 turned-away profile misses the identity gate in the 42-page pool. Characters not on a cover have no anchor. Preserve brown hair on `7cefd9` p22, red on `576b0e` p7, the `3f419e` second wife's brown. |
| Medium | Male / unboxed pubic hair in the wrong color | `0be05c` p18, p20 (red); `f97957` p23, p24 top panel (blue), p32 (reddish); `23a198` p6 middle-right (blue); `cf80c5` p23; milder dark reddish-brown: `7382f7` p81, `927112` p13 | Probed on `/skin_hint_inputs`: `f97957` p32 emits only `penis` boxes (0 `pussy`, 0 `nopan`); `f97957` p24 gets a neutral hint but Cobra still tints it blue from cover jeans/rattle; `0be05c` p18 labels the hair class 11 (p20 has no box); `7382f7` p81 hair is a thin rim on a mosaic (`gaps=160 < 190`); `927112` p13 dense black hair exceeds `PUBIC_MAX_INK` (reads dark brown, mild). `penis` boxes with neutral pubic-hair rules grayed mosaic penises (`QUALITY.md`). |
| Medium | Garment color drift | `84bfce` p12 red jeans, p14 orange tee; `432f8b` p22 | The clothes fix seeds only clothes touching the torso box below a head, and misses unassigned heads. (`23a198` p29's neon-green sleeve was fixed by PR #117 palette cluster pruning.) Rejected: a white cover garment as an anchor (2026-12-13); seeding anywhere in the body area (2026-12-19: half garments, a towel turned pink). p12's jeans are also drawn below the cover's gray range. Keep `432f8b` p35's gray object and `410d49` p83's two-tone skirt from getting worse. |
| Medium | Blue skin on dark-skinned characters | Netorase `50e2b5` p15 hands, p30 body | p15: the head detector misses his head (both found heads are the woman's). p30: his head tags 0.217 (gate 0.35), and at a 0.2 gate its flood covers the gray wall. Needs a model that segments dark skin, not a lower gate. (`7382f7`'s dark-skinned uncle stayed warm brown throughout.) |
| Low | Mild pink/yellow local glow on crotch/thighs | `588ae0` p135 (pink crotch glow + yellow thighs); `f97957` (`103090`) p23 (magenta pussy) | PR #124 (`filter_reference_pages`) dropped the purple/pink duotone inner flaps & TOC (`82684a` p2/p4/p207) and neon scanlator credits (`588ae0` p185), fixing `82684a` p162 and p189 live (`9a6c58`, 0 magenta bleed across all 16 pages). `588ae0` p135's local glow came from the cover's own yellow title/roses (not p185); downgraded from Medium to Low. |
| Low | Segmented white edge strips on full-bleed pages | `f97957` (`103090`) p9 left pink strip | `paper_margin_mask` (PR #114) cleaned 17/31 tinted borders on `f97957` (`p19, p23, p37, p41` → 0.0) and 100 % of tinted borders on `23a198` (`a86988`), skipping edge strips split below 50 % of one edge on full-bleed pages so full-bleed white limbs (`927112` p7, p9) stay safe. Act only if it bothers reading. |
| Low | Blonde hair turns silver | `437b02` p12, p19, p25, p31, p36 | PR #124 now filters out `437b02` p68 (lavender/silver storyboard preview page, `nat_skin=0.000`) from series references. Recheck if `437b02` is reconverted. |
| Low | Bare-box flood tints skin khaki or orange | `db9102` p30 (khaki), p23 (more orange) | The series ramp from a tan cover is yellowish (Cb −16, Cr +9 at gray 200). Still better than gray; act only if more archives read olive. |
| Low | Fixed black hair reads neutral gray | `3f419e` (wife's auburn-black cover hair) | The black-hair profile caps chroma at 6, so drifted red hair goes dark gray, not dark brown. Act only if it looks wrong next to the cover. |
| Low | Fluids colored yellow | `03ebf1` p24 (semen) | Gray-toned fluid takes the page's warm cast. Act only if it recurs. |
| Low | Missed heads | `576b0e` p48, `694fab` p25 | Turned or cropped heads. Check identity before recoloring. |
| Low | Reddish hair edges | `576b0e` p21, 26, 48, 50 | Strands labeled background. Avoid dark clothing. |
| Low | Wrong character | Gitei `fb6c94` p6:1, p17 | Only p6:1 changes visibly. Test neighbor agreement on identity. Preserve the correct fix on p89:1. |
| Low | One cover character claims most heads | `aab768`: clothes fix off for her | CCIP can't tell this artist's cast apart. A second identity signal (glasses, hair length) could bring the fix back. |
| Low | Tan spills onto cap or hair | `2eb818` | Act only if the spill visibly changes colors. |
| Low | Too few assigned heads | `b6bf97`, 26 of 416 assigned | Looks fine. Keep the 15-head minimum. |
| Low | Pubic hair keeps a reddish tint | d1d85f `16d182` p11 (Cr +46 → +32 after the censor hint) | Reads dark reddish-brown, not red. Act only if more pages stay visibly red. |
| Low | A page's first hint shifts all its colors | `7e77e4` p48 (wall mauve → lavender, 27 % of pixels) | The `nopan` pubic hint can be a page's only hint; the censor hint skips such pages. Act only if more pages like p48 show up. |

For hair tests, replay `HairFixer.fix` on uncorrected pages. Gitei's 288 identity labels are in
`manga_testing/notes/gitei_head_labels.json`. Bucket jobs expire after 30 days.
