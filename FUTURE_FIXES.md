# Future fixes

**Next step:** Time duplicate head detection on the Space CPU. No urgent quality issues (survey 2026-12-13: d0fabf clean; pubic hair color open, no detector).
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
| Medium | Pubic hair in the wrong color | `d1d85f` p11, 12, 14, 38, 45; `0be05c` p18, 20 | Wrong on ~7 of 18 d1d85f crotch pages. No detector finds the hair: AnimeSeg calls it background, and `nopan` boxes miss p18 and p20. See `QUALITY.md` → Survey 2026-12-13. Needs a new detector. |
| Medium | Garment color drift | `84bfce` p12 red jeans, p14 orange tee; `432f8b` p22 | The clothes fix misses heads beside their clothes and unassigned heads. Keep `432f8b` p35's gray object and `410d49` p83's two-tone skirt from getting worse. |
| Medium | Blue skin | Netorase `50e2b5` p15 hands, p30 body | p15 fails the tone gate. No head tagged for dark skin on p30. Guard against spills onto walls. |
| Low | Black hair turns warm | `b6bf97` p30, Netorase p20 | Rare and mostly mild. Missing black cover anchor. Preserve brown hair on `7cefd9` p22 and red on `576b0e` p7. |
| Low | Missed heads | `576b0e` p48, `694fab` p25 | Turned or cropped heads. Check identity before recoloring. |
| Low | Reddish hair edges | `576b0e` p21, 26, 48, 50 | Strands labeled background. Avoid dark clothing. |
| Low | Wrong character | Gitei `fb6c94` p6:1, p17 | Only p6:1 changes visibly. Test neighbor agreement on identity. Preserve the correct fix on p89:1. |
| Low | One cover character claims most heads | `aab768`: clothes fix off for her | CCIP can't tell this artist's cast apart. A second identity signal (glasses, hair length) could bring the fix back. |
| Low | Tan spills onto cap or hair | `2eb818` | Act only if the spill visibly changes colors. |
| Low | Too few assigned heads | `b6bf97`, 26 of 416 assigned | Looks fine. Keep the 15-head minimum. |

For hair tests, replay `HairFixer.fix` on uncorrected pages. Gitei's 288 identity labels are in
`manga_testing/notes/gitei_head_labels.json`. Bucket jobs expire after 30 days.
