# Future fixes

**Next step:** Fix the 4 High-priority defects found in the 2026-12-24 full visual audit:
1) Tinted white page margins & gutters (54–97 % of pages across 10/11 archives — CPU-only fix in `postprocess.py`, zero GPU).
2) Uncolored white/gray bare skin & blue skin (`a75e82`, `588ae0`, `f97957`, `33a855` — run `/skin_hint_inputs` CPU-only to see how much AnimeSeg skin `gate_mask` drops and how `bare_flood` misses light-drawn bodies).
3) No-cover archive color chaos (`cf80c5` 160p — coverless CCIP hair clustering and/or bootstrapping early clean pages as series references).
Live verification of `33a855` after PR #110 (`7e2266`, 131 s quota) confirmed 9/9 cyan/green/gray mosaics fixed cleanly. All uploads up to 2026-12-20 are audited.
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
| High | Uncolored white/gray skin on bare bodies | `a75e82` p9, p26, p43, p68, p76, p85 (6/10 sampled pages, post-`bare_flood`); `d7cc1c` p34, p84, p117; `588ae0` p18, p51, p168; `cf80c5` p15, p30, p73, p117, p131; `7382f7` p69; `f97957` p26, p34, p37; `927112` p3, p10–p11; `82684a` p39, p114, p133; `d21e06` p19, p41; `7e2266` (`33a855`) p21; `16d182` p10, p39; `0b721a` p12, p28; `1c89a4` p58, p74 | Seen across 10/11 recent archives on butts, legs, backs, male bodies and huge breasts. `gate_mask` drops all AnimeSeg `SEG_SKIN` outside `boob`/`sideb`/`nopan`/`ass` boxes, and `bare_flood` skips boxes with ≥ 10 % AnimeSeg skin and excludes white-drawn skin above gray 250 (`FALLBACK_TONES`). Run `/skin_hint_inputs` (CPU only) on `a75e82`, `588ae0`, `f97957`, `33a855` to measure dropped AnimeSeg skin vs missed boxes, and test connected-component skin growth from bare boxes (excluding `COVERED` boxes). |
| High | Tinted white page margins and panel gutters | `82684a` 96.6 % of pages (salmon-pink `RGB(255,210,207)`, median border chroma 16.0); `23a198` 83.3 % (13.8); `d21e06` 81.6 % (14.7); `927112` 81.0 % (12.5); `f97957` 77.5 %; `16d182` 74.5 %; `588ae0` 70.1 %; `cf80c5` 66.7 %; `d7cc1c` 56.8 %; `a75e82` 54.3 %; `7e2266` p9–p41 | `restore_original_detail` keeps Cobra's chroma and low-frequency shading on pure-white margins and gutters, and `_enhance` amplifies it. Fix on CPU in `postprocess.py`: keep border-connected pure-white paper (`src_l >= ~245`) neutral white (and check speech bubbles carefully without touching white-drawn skin inside panels). Zero GPU cost. |
| High | Blue, cyan or purple skin and hair on covered archives | `f97957` p9, p23, p24, p26, p29, p30, p32, p34, p37, p38 (24/40 pages > 1 % blue: sky-blue breasts, legs, fluids); `7382f7` p59, p79; `82684a` p95 (lavender-blue hair), p114 (cyan hair), p170; `d21e06` p32, p41; `7e2266` p33, p41 | Any blue garment/prop on the cover puts blue into `guard_cool_colors`, so unhinted skin/hair freely turns sky-blue or cyan. Run `/skin_hint_inputs` on `f97957` p24/p38 (CPU only) to see why bare breasts got no hint; also check why `hair_fix` missed `82684a` p95 and whether a skin-specific cool guard is safe. (`03ebf1` p23 and `1c89a4` p15 were confirmed fixed by `bare_flood`.) |
| High | No-cover archives have total page-to-page color chaos | `cf80c5` (160p, 0 covers: hair flips black → blue → brown → red → dark brown → black, green hair on p160, 104/159 pages > 1 % blue); `c266e1` (66p); `8a4ac1` p35, p72 | With 0 colored pages, `palette_guard`, `hair_fix` and `clothes_fix` are off and the generic `scenes` library runs on every page. Test (a) bootstrapping clean early colored pages as series references for later chunks (0 extra GPU), and (b) coverless CCIP clustering in `hair_fix` so recurring characters keep their majority hair color (CPU only). |
| Medium | Dark hair turns red, orange or drifts across pages | `3f419e` / `d21e06` p27, p28, p35, p7; `422b47` p13, p63, p68 (teacher, not on a cover); `88f4b9` p60; `23a198` (blue cover hair flips black/blue/brown; old man yellow/white/blond); milder: `b6bf97` p30, Netorase p20 | Merged covers (PR #101) fixed most of `3f419e`/`d21e06` and `5e4802`. `3f419e` p27 is assigned but own CCIP similarity is 0.674 (gate 0.68) and neighbors drifted too; p35 and p7's heads are unassigned (0.58–0.67). `88f4b9` has duplicate covers (`p1`/`p67`), likely helped by PR #101 (not replayed). Characters not on a cover have no anchor. Preserve brown hair on `7cefd9` p22, red on `576b0e` p7, the `3f419e` second wife's brown. |
| Medium | Male pubic hair in the wrong color | `0be05c` p18, p20 (red); also reddish pubic hair on `7382f7` p81, `927112` p13, `f97957` p32, `cf80c5` p23 | The censor detector finds the penis on 0be05c p18, but AnimeSeg labels the hair class 11, not background; p20 has no box. `penis` boxes with neutral pubic-hair rules grayed mosaic penises (`QUALITY.md` → Pubic hair without a `nopan` box). (`d1d85f` p45 and `33a855` p13/17/21/26/30/31/33/38/41 cyan/green/gray mosaics were fixed live by `censor_skin_mask`, PR #110 / `7e2266`.) Check why `7382f7` p81 / `927112` p13 / `f97957` p32 missed the pubic-hair hint. |
| Medium | Garment color drift | `84bfce` p12 red jeans, p14 orange tee; `432f8b` p22; `23a198` p29 (green sleeve) | The clothes fix seeds only clothes touching the torso box below a head, and misses unassigned heads. Rejected: a white cover garment as an anchor (2026-12-13); seeding anywhere in the body area (2026-12-19: half garments, a towel turned pink). p12's jeans are also drawn below the cover's gray range. Keep `432f8b` p35's gray object and `410d49` p83's two-tone skirt from getting worse. |
| Medium | Blue skin on dark-skinned characters | Netorase `50e2b5` p15 hands, p30 body | p15: the head detector misses his head (both found heads are the woman's). p30: his head tags 0.217 (gate 0.35), and at a 0.2 gate its flood covers the gray wall. Needs a model that segments dark skin, not a lower gate. (`7382f7`'s dark-skinned uncle stayed warm brown throughout.) |
| Medium | Pink/magenta cover bleed onto whole panels | `82684a` p162, p189 (milder p78); `588ae0` p135 (magenta crotch glow + yellow legs) | Saturated pink sheets/bra on the cover occasionally flood an entire panel's skin and clothes magenta. Check whether broader skin hints (High #1) stop it on bodies. |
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
