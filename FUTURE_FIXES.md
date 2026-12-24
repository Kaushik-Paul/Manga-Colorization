# Future fixes

**Next step:** Blue patches on light skin (`f97957` p9, p24, p29, p32, p37, p38 — bright sky-blue breasts/legs even with a colored cover): run `/skin_hint_inputs` (CPU only) to see why those bare breasts got no skin hint. Also recheck `d7cc1c` live after PR #111 (monochrome-ref filter) and `33a855`/`65825e` after PR #110 (genital skin hints). All uploads up to 2026-12-20 are surveyed (the 8 of 12-20 on 2026-12-24).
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
| Medium | Blue patches on light skin | `f97957` p9, p24, p29, p32, p37, p38 (sky-blue breasts, legs, fluids); no-cover: `8a4ac1` p35, p72, `cf80c5` p15, p22, p34, p36, p63, p84 | `03ebf1` p23 and `1c89a4` p15 were confirmed fixed by the bare-box flood (GPU A/B 2026-12-24; hole-filling over-saturated p23 nipples and was rejected; skin-ref palette guard was rejected offline because `skin_01`–`skin_03` contain blue/cyan). `f97957`'s cover has blue jeans and a blue baby rattle, so the palette guard allows `(22, −12)`/`(16, −10)` everywhere; check `/skin_hint_inputs` on `f97957` p24/p38 to see why bare breasts got no skin hint. |
| Medium | Dark hair turns red or orange | `3f419e` p27, p35, p7 (two heads); `422b47` p13, p63, p68 (teacher, not on a cover); `88f4b9` p60; milder: `b6bf97` p30, Netorase p20, `23a198` p34 | Merged covers (2026-12-19) fixed most of 3f419e and 5e4802. 3f419e p27 is assigned but its own CCIP similarity is 0.674 (gate 0.68) and its neighbors drifted too; p35 and p7's heads are unassigned (0.58–0.67). `88f4b9` has duplicate cover poses (`p1`/`p67`), likely helped by PR #101 (not replayed). Characters not on a cover have no anchor. Preserve brown hair on `7cefd9` p22, red on `576b0e` p7, the 3f419e second wife's brown. |
| Medium | Gray skin on light-drawn bodies | `db9102` p25, p81–p83 (lavender), p58, p63, p91 (near-white), p11, p39 (faces); `0b721a` p12, p28; `1c89a4` p58, p74 (khaki); `927112` p3, p10–p11 | db9102 mostly fixed live by the bare-box flood (2026-12-19). Checked `/skin_hint_inputs` (2026-12-24): `db9102` p58/p63 have no bare box (`head`/`bust`/`belly` only) and p91 had AnimeSeg skin ≥ 10 %, so raising `FALLBACK_TONES` above 250 does not help them. 0b721a: AnimeSeg sees no skin and booru_yolo no bare box. 1c89a4: no `boob` box for huge breasts, pale cover gives near-neutral chroma (Cb −6, Cr +5). |
| Medium | Male pubic hair in the wrong color | `0be05c` p18, p20 (red); also reddish pubic hair on `7382f7` p81, `927112` p13, `f97957` p32, `cf80c5` p23 | The censor detector finds the penis on 0be05c p18, but AnimeSeg labels the hair class 11, not background; p20 has no box. `penis` boxes with neutral pubic-hair rules grayed mosaic penises (`QUALITY.md` → Pubic hair without a `nopan` box). (`d1d85f` p45's teal crotch was fixed by `censor_skin_mask`, PR #110.) Check why `7382f7` p81 / `927112` p13 / `f97957` p32 missed the pubic-hair hint. |
| Medium | Garment color drift | `84bfce` p12 red jeans, p14 orange tee; `432f8b` p22; `23a198` p29 (green sleeve) | The clothes fix seeds only clothes touching the torso box below a head, and misses unassigned heads. Rejected: a white cover garment as an anchor (2026-12-13); seeding anywhere in the body area (2026-12-19: half garments, a towel turned pink). p12's jeans are also drawn below the cover's gray range. Keep `432f8b` p35's gray object and `410d49` p83's two-tone skirt from getting worse. |
| Medium | Blue skin | Netorase `50e2b5` p15 hands, p30 body | p15: the head detector misses his head (both found heads are the woman's). p30: his head tags 0.217 (gate 0.35), and at a 0.2 gate its flood covers the gray wall. Needs a model that segments dark skin, not a lower gate. (`7382f7`'s dark-skinned uncle stayed warm brown throughout.) |
| Low | Pink/magenta cover bleed onto bodies | `82684a` p162 (milder p78, p189; gray-blue face/crotch p93, p139) | Bright pink sheets/bra on the cover bleed magenta onto unhinted skin. Rare in 82684a (208p mostly clean); act only if it recurs across archives. |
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
