# Future fixes

**Next step:** Blue patches on light skin (Medium, diagnosed 2026-12-19, see its row): re-run 03ebf1 p23 and 1c89a4 p15 on the current pipeline (~4 pages, ~15 s GPU) to see what the bare-box flood already fixes, then try filling the flood's enclosed holes (areolas). All uploads up to 2026-12-17 are surveyed (the 5 of 12-13 on 2026-12-19); db9102 and 3f419e were rechecked live after the 2026-12-19 fixes.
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
2. **Prepare the next batch's skin hints during the current GPU call.** Hints took 91.6 s
   across three batches. Only later batches can overlap. Preserve the job's cache across threads,
   cancellation, checkpoints and quota checks. Measure peak RAM and keep one GPU call in flight.
3. **Check double encoding.** The hair and clothes fixes re-encode changed JPEG/WebP pages.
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
| Medium | Dark hair turns red or orange | `3f419e` p27, p35, p7 (two heads); `422b47` p13, p63, p68 (teacher, not on a cover); `88f4b9` p60; milder: `b6bf97` p30, Netorase p20 | Merged covers (2026-12-19) fixed most of 3f419e and 5e4802. 3f419e p27 is assigned but its own CCIP similarity is 0.674 (gate 0.68) and its neighbors drifted too; p35 and p7's heads are unassigned (0.58–0.67). Characters not on a cover have no anchor; 88f4b9 not replayed. Preserve brown hair on `7cefd9` p22, red on `576b0e` p7, the 3f419e second wife's brown. |
| Medium | Gray skin on light-drawn bodies | `db9102` p25, p81–p83 (lavender), p58, p63, p91 (near-white), p11, p39 (faces); `0b721a` p12, p28; `1c89a4` p58, p74 (khaki) | db9102 mostly fixed live by the bare-box flood (2026-12-19). Left there: pages with no bare box, and glossy bodies lighter than the flood's 250 limit. 0b721a: AnimeSeg sees no skin and booru_yolo no bare box; its gray is mostly the source's dense gray art. 1c89a4: no `boob` box for huge breasts, and its pale cover gives near-neutral chroma (Cb −6, Cr +5). |
| Medium | Blue patches on light skin | `03ebf1` p23 (blue nipples, gray-blue areolas), `1c89a4` p15 (areolas), `8a4ac1` p35 (blue buttocks), p72 (cyan buttocks, legs) | Diagnosed 2026-12-19 (`/skin_hint_inputs`, no GPU): when these were colored (12-13, 12-16) no blue area had a skin hint, since AnimeSeg labels all of them background. Since the bare-box flood (12-19): p15's breasts and areolas are hinted (Cr +26 at gray 100–140), likely fixed; p23's breasts are hinted but the flood stops at the areola outline, so the nipples stay unhinted; p72 has hints only on the lower breasts (no `ass` box for the buttocks); p35 gets none (only a `butt` 0.32 box, a covered class). Palette guard: 8a4ac1 has no colored pages, so the guard is off and the library is a reference pool; on 03ebf1 and 1c89a4 the blue lies within 8 of a cool cover color (03ebf1 (6, −8), 1c89a4 (3, −8)), so the guard leaves it. Ideas: fill enclosed holes in the flood mask; a guard palette from the skin references when there are no colored pages. |
| Medium | Male pubic hair in the wrong color | `0be05c` p18, p20 (red) | The censor detector finds the penis on p18, but AnimeSeg labels the hair class 11, not background; p20 has no box. `penis` boxes grayed mosaic penises (`QUALITY.md` → Pubic hair without a `nopan` box). d1d85f p45 stays teal (live check 2026-12-19). |
| Medium | Green or cyan genitals and mosaics | `3f419e` p42, `65825e` p24, `db9102` p10 (green); `0b721a` p12, `33a855` p17, p21, p33, p41 (cyan mosaics) | `penis` boxes with the pubic-hair rules grayed mosaic penises (rejected 2026-12-19), but gray may beat green; test on these pages. |
| Medium | Garment color drift | `84bfce` p12 red jeans, p14 orange tee; `432f8b` p22 | The clothes fix seeds only clothes touching the torso box below a head, and misses unassigned heads. Rejected: a white cover garment as an anchor (2026-12-13); seeding anywhere in the body area (2026-12-19: half garments, a towel turned pink). p12's jeans are also drawn below the cover's gray range. Keep `432f8b` p35's gray object and `410d49` p83's two-tone skirt from getting worse. |
| Medium | Blue skin | Netorase `50e2b5` p15 hands, p30 body | p15: the head detector misses his head (both found heads are the woman's). p30: his head tags 0.217 (gate 0.35), and at a 0.2 gate its flood covers the gray wall. Needs a model that segments dark skin, not a lower gate. |
| Low | Blonde hair turns silver | `437b02` p12, p19, p25, p31, p36 | The cover is blond. Check whether the hair fix assigns her heads. |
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
