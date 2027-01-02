# Quality decisions

What was tried for output quality and speed, with the pages and numbers, and why the defaults are
what they are. `AGENTS.md` has the short version and the rules; this file has the full history.
Read the part you need before a quality change or experiment, and add new findings here, not to
`AGENTS.md` (some agent harnesses stop reading it past 32 KB).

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
- **Clothes fix (2026-12-12; page numbers from 1):** `colorizer/clothes.py`, in the hair fix's
  CPU pass, no GPU. Tuned offline on `/identity_inputs` (PR #86) data for seven archives, replaying
  the production module on the stored colored pages. CPU: ~5–17 s per archive (35–85 pages).
  - Fixed: 410d49 p9, 10, 14, 15, 17, 22, 82, 83, 84 (tan, gray, blue halter dress → the cover's
    pink); 84bfce p5, 24, 75 (gray, teal jeans → blue); Shinkansen 432f8b p5, 7, 8, 12, 20, 23, 24,
    28, 30, 35, 40, 43 (green, olive, khaki, red-brown, gray dress → the cover's slate navy).
  - Unchanged by design: 7e77e4 (cover shows underwear only), 59dad8 (black cover top: neutral, no
    anchor), 50e2b5 (no page region far from the cover's blue), aab768 (see below).
  - Worse: 432f8b p35, a gray object AnimeSeg labels clothes below her head turns slate. 410d49
    p83, the left figure keeps a gray skirt under the fixed top (two-tone, small).
  - Missed: 84bfce p12 (red jeans; the pose puts the head beside them, not above), p14 (orange
    tee); 432f8b p22 (no head assigned).
  - What each guard fixed while tuning:
    - Cover heads at CCIP ≥ 0.75 form one character, assigned on mean features: page heads went
      to the wrong cover head of the same woman.
    - Chroma clusters, not luma peaks, split an outfit; k-means++ (best of 3), because
      farthest-point seeding didn't split 84bfce's tee and jeans. `CLUSTER_GAP` 10, not 15: at 15
      aab768's green apron (chroma 14 from neutral) merged with the white sweater into one
      "garment" spanning luma 70–255 that claimed any gray clothes.
    - Each line-cut piece votes by median gray for exactly one garment; ambiguous pieces and
      neutral garments' tones are left alone (a tee's shadow had turned blue).
    - Whole pieces or none (a pair of pants half recolored); body area cut at panel gutters (a
      cushion in the next panel); head boxes excluded (necks turned gray); a hair-tone gate
      (another character's clothes).
    - Calibration: 432f8b's cover draws the navy dress at luma 43–81, the pages at 130–160, so
      nothing matched. The garment's range moves to the area-weighted median gray of pieces Cobra
      already colored like it (≥ 3 pieces). Duplicate garments from several covers of one
      character are merged first, or every piece was ambiguous.
    - Same hue (within 30°, ≥ half the chroma) is no drift: 432f8b p13, 27, 41 had a brighter blue
      dress that turned duller slate on part of it only (two-tone).
    - A character claiming > 70 % of all page heads is dropped. In aab768 (one cover woman) CCIP
      put the man in glasses at 0.69–0.81 against her 0.75–0.88, so his gray jacket (p14) and red
      hoodie (p21) turned apron green. Other archives' characters claim 40–56 %. No similarity
      threshold works: good fixes elsewhere sit at 0.66–0.85.
  - Live check (2026-12-12, Space job 112f47, Shinkansen re-uploaded, 66 pages, 3.0 GPU min):
    the log showed "clothes fixed on 8 pages", and the hair and clothes pass took 51.7 s CPU. Against
    the 2026-11-27 run, p28's red-brown dress and p30's brown top are now the cover's slate navy,
    and p23 and p43 match it. p35's gray object came out navy-tinted as replayed. p22 stays green
    (no head assigned).
  - Rejected while tuning: a line cut of the seed instead of `panel_cut` (broke the tee–jeans
    link); skipping a region when same-colored clothes continue across its outline (dropped 11 good
    fixes and still let p27 through).
- **Skin hints on tight clothes (2026-12-12; page numbers from 1):** a survey of the four newest
  uploads (7e77e4, 410d49, 84bfce, 59dad8) found the main visible defect is garment color drift
  between pages. 410d49's pink cover dress comes out tan on p9 and p17, and gray elsewhere.
  84bfce's cover jeans come out gray, red, brown or blue.
  - Probe A/B, hints on vs off (11 pages, ~1 GPU min): the hints cause the tan dress (410d49 p9,
    p17) and the red jeans on 84bfce p12. Without hints those are gray or gray-blue, never the
    cover's pink. The other jeans colors are the same either way, so that drift is Cobra's.
  - Cause: AnimeSeg labels the dress straps over the breasts as skin, inside a bare `boob` box.
    The dress is drawn at gray ~170, her skin at ~245, and her lit face at ~248.
  - Tone gate (drop warm body-hint pixels darker than the page's median lit face − 30): not
    shipped. It removed the dress from the hint (p17 kept 41 %, p9 74 %), but p17's dress stayed
    tan: the face and arm hints alone still spread to it. p9 improved only a little. It also cut
    real skin: de8057 p33's woman in a darker-lit panel (−25 %), Netorase p7's shaded torso
    (−39 %). Page-wide tone can't tell clothes from lighting.
  - Tool: `/skin_hint_inputs` (PR #84, CPU only) returns each page's AnimeSeg labels, boxes and
    tagged dark bodies. `skin_hints.hint_mask` rebuilds the worker's hint from them exactly, so hint
    gates can be tuned offline. Hints built that way go to the probe as `hint_files`.
  - AnimeSeg separates clothes well (class 10). A garment fix like the hair fix (CCIP identity per
    head, clothes chroma profile per gray band, cover anchor) looks feasible. Outfit changes between
    scenes are the main risk.
- **Survey of three unchecked uploads (2026-12-13; page numbers from 1):** d1d85f (48 pages),
  0be05c (51) and d0fabf (214), viewed as contact sheets. d0fabf looks clean. In the other two the
  main defect is **pubic hair in the wrong color** on black-haired women: red (d1d85f p11, p14;
  0be05c p18, p20), purple (d1d85f p12), green (d1d85f p13, p24), magenta (p38), cyan or teal
  on mosaics (p42, p45). In about 7 of the 18 d1d85f pages with a crotch box, the hair is wrong.
  Elsewhere it comes out dark gray, which is fine. Also seen: d1d85f p24 has a blue face. AnimeSeg calls
  99.8 % of that page background (a figure lying down), and the palette guard keeps the color
  because the cover's tank top is cyan and green. No CPU fix found (offline, from `/skin_hint_inputs` labels):
  - AnimeSeg labels pubic hair as background, and booru_yolo has no class for it. Its `nopan` box
    found the crotch on 18 d1d85f pages, but none on 0be05c p18, p20, p24 or d1d85f p24, which
    include the worst cases.
  - A texture mask of dense dark strokes (black-hat, density, short components) inside `nopan`
    caught thigh outlines, SFX text and balloons, and missed small patches of hair.
  - Desaturating dark ink (gray < 90–140) inside `nopan` boxes fixed d1d85f p11's red hair only.
    Most wrong colors sit on mid-gray hair or mosaics. A tone limit relative to the box's skin
    (75th percentile − 60) still left p14, p38 and p45, and it grayed things that belong there
    (an orange penis on p28, a sleeve on p6).
  - Shipped instead (PR #93): a Cobra hint, near-neutral (Cb −2, Cr +4) at the page's
    blurred luma, on the hair. Mask: inside `nopan` boxes (score ≥ 0.3) whose 75th-percentile gray
    is ≥ 180 (a body drawn dark or tanned is skipped), ink (gray < 140) closed and opened with a
    disc of 1/85 of the page width, patches ≥ (2 disc)² and at most 60 % ink. Thin outlines vanish
    on Cobra's 1/8 hint grid anyway. GPU A/B against the stored outputs (17 pages, 3 archives,
    ~1.3 GPU min, no GPU change per page):
    - Better: d1d85f p12 purple, p14 orange (mosaic included), p38 magenta, p42 cyan/orange mosaic,
      all dark gray now; p13 less olive.
    - The first mask also took p6's maroon sleeve (it turned dark gray). Hair patches measured
      0.17–0.47 ink, the sleeve, a black balloon and dark clothes 0.79–0.99, hence the 60 % cap. With
      it p6 stayed maroon.
    - Worse: 7e77e4 p48, whose hair was already fine. The page had no hint before, and adding one
      moved 26.7 % of its pixels by > 8 chroma: the wall went from mauve to lavender, the man's skin
      paler. A control run without the new hint matched the stored page (0.9 %). Pages that already
      had a skin hint moved like the run-to-run noise (p51 3.2 % against 3.9 %); p38 and p42, unhinted
      before, moved 3–5 %, mostly the hair.
    - Unchanged: d1d85f p6, 8, 11, 22, 28, 45 (p45's cyan stays); 7e77e4 p7, 51, 54, 58; 410d49 p29.
      2eb818 (tanned heroine) has no `nopan` box.
    - Still wrong: pages with no `nopan` box (0be05c p18, p20, p24; d1d85f p24).
- **Medium watchlist issues, second look (2026-12-13; page numbers from 1):**
  - Garment drift, 84bfce p14 (the cover's white tee comes out orange): neutral cover garments
    are no anchor. Variant tested offline: the production `HairFixer` was replayed on the stored
    pages with `/identity_inputs` data (stub detector, AnimeSeg and CCIP), letting a neutral garment
    recolor a region of clothes labels only (no skin growth) when the region's chroma is >= 20. Not
    shipped: p14 stayed orange (the tee is drawn in the face's gray, so the skin-tone guard skips it),
    and p74's olive top turned half gray. The orange tee measures Cb −29, Cr +22 (chroma 37, luma
    202), inside the skin hint's range (Cb −16 to −18, Cr +24 to +33), so color alone can't tell
    them apart. p12 (head beside the jeans) and 432f8b p22 (no head assigned) need better pose or
    identity signals; not tried.
  - Blue skin, Netorase 50e2b5: measured each detected head's seed share (`tone_flood`). On p15
    both heads are at 0.07 and 0.15 (the gate is 0.4), so the dark man's head isn't among them and
    nothing gives his hands a tone. On p30 his head is found (tone 92, share 0.58), but the tagger
    doesn't score it dark. Growing from dark heads without the tagger was rejected on 2026-11-29
    (wrong on 109 pages). No new idea; no GPU spent.
- **Pubic hair without a `nopan` box (2026-12-19; page numbers from 1):** deepghs
  `anime_censor_detection` `censor_detect_v1.0_s` (MIT; `nipple_f`, `penis`, `pussy`), run on a
  scratch CPU Space over d1d85f, 0be05c, 7e77e4 and 33a855 with booru_yolo and AnimeSeg. Its `pussy`
  box finds the crotch on pages booru_yolo misses (d1d85f p24 at 0.236, p43, p45; 0be05c p28–p40).
  The hair lies next to the box, so `_ink_patches` (the `nopan` patch rules) runs in the box grown by
  1.5 × its long side (at least 5 % of the page width).
  - Patches alone also took a jeans crotch (d1d85f p4), fingers (p18), SFX balloons (p19) and a
    sneaker (p39). Kept only if the patch touches the box, is ≥ 50 % AnimeSeg background (jeans and
    fingers had other labels) and has a median gray ≤ 220 (balloon text and outlines: 233–251).
  - GPU A/B against the stored pages (9 pages, ~0.6 GPU min): better d1d85f p24 and p43 (green →
    dark gray), 0be05c p29 (red) and p32 (teal). Worse d1d85f p19 (a red mosaic turned blue), 0be05c
    p28 (the blush paler) and p47 (35 % of the page moved, skin grayer): their patches sat on mosaics
    or toned shading. The median of a patch's non-ink pixels separates them: hair on light skin
    192–241, mosaics and toned shading 163–185. Added: that median ≥ 190, and ≤ 80 % of the patch
    inside the boxes (patches fully inside were the genitals or their mosaic).
  - Second run (3 pages, ~0.2 GPU min): p28 keeps its blush, p29 and p32 still dark gray; p19 and p47
    get no mask. Unchanged: d1d85f p41, p45 (p45's cyan partly stays).
  - 7e77e4 (70 pages): one mask, p46, on SFX text over a man's gray hand; GPU: the fingers turned
    slightly cooler, the rest of the page matched. 33a855 (45 pages, bodies drawn in a light gray
    tone): masks on p26 (hair and mosaic), p31 (a skin crease) and p33 (a line by a mosaic, on a page
    with no hint). GPU (2 pages, ~0.2 GPU min): p26's peach skin around the hair turned blue-gray
    (14 % of the page moved), p31's skin paler. Worse.
  - The skin right around a patch separates them: the median non-ink gray in a ring of two kernels
    is 227–254 on every tested good page and 187–205 on all four bad ones. Added: that median ≥ 220.
    Also, censor patches never give a page its first hint (it shifts the whole page, 7e77e4 p48).
    With both, the 11 good pages keep exactly the masks tested on the GPU, and 7e77e4 and 33a855 get
    none.
  - Not caught: male pubic hair (0be05c p18, p20, red). On p18 the box finds the penis, but AnimeSeg
    labels the hair class 11, not background; on p20 there is no box. `penis` boxes with the same
    rules grayed mosaic penises (0be05c p20, p21, p28); not used.
  - CPU: 0.6 s per page on 2 vCPUs (three views, same as booru_yolo). The full page alone (0.2 s)
    lost a third of p43's mask. No GPU change per page.
  - Live check after the deploy (job `20261219-092200-16d182`, d1d85f re-uploaded, 45 pages): every
    page with a crotch box against the Dec 6 run. Dark gray now: p12 (was purple), p13 (olive), p24
    (green), p42 (cyan and orange mosaic), p43 (green and cyan); p38's magenta mosaic is faint pink;
    p14 (orange) mostly dark brown. Left: p11 still dark reddish-brown (Cr +46 → +32), p45 still
    teal. The other 19 boxed pages look as before. Cost: 147.6 s of Hub quota (3.28 s/page, Dec 12
    2.91), GPU function 135.4 s; the GPU pass is unchanged, so likely day-to-day variance.
- **Blue skin, third look (2026-12-19):** tagged each head on Netorase 50e2b5 p10, 13, 15, 30.
  - p15: the head detector doesn't find his head at all. The two heads it finds are the woman's;
    the tagger scores them 0.85 and 0.78 (he is in her crop), and the seed share rightly rejects them.
  - p30: the page scores 0.58, his head 0.217 (gate 0.35). On the old archives' tagged pages, a gate
    of 0.2 would add only that head. But its flood (tone 92) covers the gray wall behind him (6 % of
    the page) and still misses the other two dark men, whose heads aren't detected. Not used.
- **Garment drift, third look (2026-12-19; page numbers from 1):** the production `HairFixer` was
  replayed on the stored pages with `/identity_inputs` data (stub models; clothes only, since the
  stored pages already have the hair fix). The base replay reproduces the recorded fixes exactly
  (432f8b 12 pages, 410d49 9, 84bfce 3).
  - Cause of 84bfce p12: the jeans don't touch the torso box under her head (her arm splits them
    from the tee), so they are never seeded. They are also drawn at gray 78, just below the cover
    garment's range (90–165, padded to 80).
  - Variant: seed from every clothes piece in the head's own body area, not only pieces touching
    the torso box (cover garments unchanged). New fixes: 84bfce p10 and p31 (red, gray → the cover's
    blue jeans; right). Worse: 84bfce p16 and 432f8b p6 (only one leg, or the lower half of the
    dress, recolored), 410d49 p13 and p63 (a towel and a patch under a hand turned the dress's pink).
    Unclear: 432f8b p49. p12 stays red (the tone range). Not shipped.
  - Seeding the cover garments the same way too widened the jeans' range to 82–170 and fixed p12,
    but that is luck in the range, not a rule.
- **Survey of 19 uploads of 2026-12-15 to 12-17 (2026-12-19; 1,551 pages; page numbers from 1):** the
  colored archives viewed as contact sheets (40 pages each), suspect pages at full size. Clean or
  nearly: c52032, 159855, b4b72f, 9a1604, 719a5f, 0cb348, 2d96c1, 22b3e2. Findings, worst first:
  - **Gray skin:** db9102 (two-page spreads, tan cover) leaves the heroine's whole body gray on about
    20 of 93 pages (p30, p44; also p14, p29, p32, p45, p59, p60, p70, p71, p81–p84), while the man's
    arm on the same page is pink. 0b721a (dense gray-tone art) comes out nearly gray, skin included,
    on about 10 of 82 pages (p3, p9, p11–p13, p24, p28, p29, p52, p54). 1c89a4 (flat art, one pale
    color page) has khaki or olive-gray bodies (p55, p58, p65, p69, p74, p79, p91) and blue areolas
    on p15. Not yet checked whether the skin hints ran on these pages.
  - **Dark hair turns red or orange, in Arakure's archives:** 3f419e's wife (dark brown hair on the
    cover) is red or orange on p7, p26, p27 and p35; 5e4802's girlfriend red-brown on p24 and red on
    p37; 88f4b9's teacher red in one panel of p60; 422b47's teacher (not on a cover) orange on p13,
    red on p63, gray-blond on p68. The cover hair is dark brown, not black, so the black-cover rule
    probably doesn't apply; not yet replayed.
  - **Green or cyan genitals and mosaics:** green penis on 3f419e p42, 65825e p24 and db9102 p10
    (mosaic); cyan on 0b721a p12; cyan or teal mosaics on 33a855 p17, p21, p33 and p41 (p33 also
    turns her black tights teal-green).
  - Milder: 437b02's blonde wife silver-white on p12, p19, p25, p31 and p36; b4b72f's jeans brown on
    p13 and p25, blue elsewhere; 5e4802 p20 skin almost white. c266e1 has no colored pages, so the
    heroine's hair varies (brown, black, red on p25, olive on p38) and a boy is blue-haired, as
    expected without anchors.
- **Gray skin where AnimeSeg sees none (2026-12-19; page numbers from 1):** `/skin_hint_inputs` on
  the gray pages of the Dec 15–17 survey. Three causes:
  - db9102 (glossy skin in a gray tone, 1280×720 spreads): AnimeSeg labels 0–2 % skin inside
    booru_yolo's bare boxes (0.75–0.93) and often no face, so no hint at all (p30, p44, p29, p59,
    p60, p70, p84). Not resolution: half-page crops and 2× upscales gave the same.
  - 0b721a p12, p28: AnimeSeg finds no skin and booru_yolo no bare box (head and `bust` only).
    The colored faces are light peach; the page reads gray mostly from its own dense gray art.
  - 1c89a4 p58: AnimeSeg labels 13 % skin, but booru_yolo gives no `boob` box for the huge breasts,
    so the gate drops it. Its one pale cover also gives a near-neutral chroma (Cb −6, Cr +5).
  - Shipped for the first cause (`skin_hints.bare_flood`): a bare box with < 10 % AnimeSeg skin grows
    a mask from its inner tone. A fixed ±20 tone range covered only 19–27 % of p44's glossy boxes;
    cv2's floating-range flood (step 2 on the blurred page) follows the shading, stopped by line
    art, AnimeSeg's non-skin labels and the anime-seg character mask (without it, p44's flood ran
    through a weak shoulder outline onto the gray strip between panels). Chroma: the series ramp.
  - GPU A/B (8 db9102 pages, hints rebuilt offline, ~55 s): gray-lavender bodies → tan or peach on
    p44, p29, p14, p45, p70, p71 and p32; p30 gray → khaki tan. Nothing worse. The shipped code
    reproduces the tested masks exactly.
  - Elsewhere it rarely fires: 2 of 16 sampled pages on 1c89a4 (p131's bare butt, a speck on p50),
    1 of 16 on 33a855 (no visible pixels); p20 of db9102 (AnimeSeg works there) grows nothing. CPU:
    anime-seg runs only on pages with such a box.
  - Live recheck (whole archive recolored after the deploy, job `a75e82`): tan bodies on p14, p29,
    p30, p32, p44, p45, p47, p60, p61, p70, p71, p84, partly p64 and p76. Still gray or lavender on
    about 10 pages: no bare box (p25, p81–p83), near-white glossy bodies the flood leaves out (gray
    > 250: p58, p63, p91), faces only (p11, p39). p30 reads khaki and p23 more orange than before
    (the series ramp is yellowish: Cb −16, Cr +9 at gray 200). Skin hints took 3.2–4.4 s per page
    there, against 2.0–2.6 s on pages without a missed box (anime-seg). The merged covers (p1 and the
    credits page p93) also turned on the hair fix there: 93 heads fixed on 55 pages, hair stays black.
- **Arakure red hair: duplicate covers (2026-12-19; page numbers from 1):** `/identity_inputs` on all
  pages of 3f419e, 5e4802, 65825e and 437b02, `HairFixer`'s plan replayed offline on the colored
  archives. 3f419e's cover hair *is* black by the rule (Cb −2, Cr +5, 74 % darker than luma 60), but
  p1 and p50 are the same cover (with and without text), so every head was equally like both and
  failed the 0.02 margin: 0 of 190 heads assigned, no fix. Shipped: cover heads at CCIP ≥ 0.75 are
  one character (`clothes.group_covers`, as the clothes fix already did), with their mean feature;
  black if any member is (mean of the black ones), the own-similarity check against the closest
  member.
  - 3f419e: 63 heads assigned, 45 fixed on 23 pages; the wife's red or orange hair goes dark (p7,
    p8, p26 and more), the short-haired brown woman stays brown. Not fixed: p27 (assigned, but its
    own CCIP similarity to the cover is 0.674, under the 0.68 gate, and its neighbors drifted red
    too), p35 and two heads on p7 (unassigned, 0.58–0.67). 22 unassigned heads still have hair Cr ≥ 20;
    some may be the second wife's brown.
  - 5e4802: 205 heads assigned (was 158), 33 fixed on 16 pages (was 7 on 5); the glasses
    girlfriend's red hair on p24 and p37 goes dark, the brown bob girl unchanged.
  - 65825e (one heroine on six covers, dark brown, near black on p2): 45 fixes on 29 pages (was 18
    on 17); dark brown gets a little darker, one red-drifted head goes dark. No visible regression.
  - 437b02: 13 fixes (was 11), the same pages plus p31, p52, p67, all barely visible. The blonde's
    silver heads stay silver (Low row).
  - Left: 422b47's teacher (not on a cover, no anchor), 88f4b9 p60 (not replayed).
  - Live recheck (3f419e recolored after the deploy, job `d21e06`): the log shows 43 heads fixed on
    23 pages; p7, p8 and p26 go dark, p27 and p35 stay red, as the replay predicted. The fixed hair is
    a neutral dark gray (black chroma is capped at 6), darker and cooler than the cover's auburn-black.
- **Survey of the 5 uploads of 2026-12-13 (2026-12-19; 378 pages; page numbers from 1):** contact
  sheets, suspect pages at full size. 865b77 (pink skin, like its cover), e9df2f and d57b73 (Tamagou)
  are clean. Found:
  - Toned shading on light skin turns blue: 03ebf1 p23 blue nipples and gray-blue areolas (also
    1c89a4 p15's areolas), 8a4ac1 p35 bright blue buttocks (spank marks drawn in a dark tone), p72
    cyan buttocks and legs.
  - 03ebf1 p24: semen colored yellow; the archive has a warm yellow cast throughout (its cover is warm).
- **Blue patches on light skin, recheck and hole-fill A/B (2026-12-24; 4 pages, 31.2 s Hub quota):**
  re-ran 03ebf1 p23 and 1c89a4 p15 on the current pipeline (`/colorize_pages`, bare-box flood from
  2026-12-19) vs filling barrier-enclosed holes in `bare_flood` (ring ≥ 70 % grown skin; covered
  3,261 / 3,387 of 03ebf1 p23's old blue nipple pixels).
  - Current pipeline already fixes both: 03ebf1 p23 nipples go from (Cb +14..+21, Cr −22; 3,387
    blue px) to (−10..−9, +13..+16; 0 blue px) — hinting the surrounding breasts guides Cobra to
    color the enclosed areolas naturally without hinting them directly. 1c89a4 p15 areolas go from
    (+4, −14; 8,392 blue px) to (−10, +19; 0 blue px).
  - Filling enclosed holes in `bare_flood`: rejected. On 03ebf1 p23 the skin ramp at gray 170
    pushed the nipples to (−19, +38), over-saturated compared with the current pipeline; on 1c89a4
    p15 0.00 % of pixels moved > 8 chroma.
  - Palette guard from skin references on no-cover archives (8a4ac1, offline CPU check): rejected.
    `skin_01`–`skin_03` contain 5–7 % blue/cyan clothes/background pixels, so
    `reference_palette(skin)` keeps entries at (14.9, −43.3), (15.7, −29.7) and (15.3, −15.0) and
    leaves 8a4ac1 p72 cyan (median (6, −19) → (9, −15)). A warm-only palette without colored pages
    would desaturate genuine blue clothes and hair. Blue patches remain only on no-cover archives
    where booru_yolo misses bare skin (8a4ac1 p35, p72).
- **Green or cyan genitals and mosaics (`censor_skin_mask`, 2026-12-24; 15 pages, 7 archives,
  145.8 s Hub quota):** `anime_censor_detection` already ran on every page (`SkinHinter.censor_boxes`)
  and threw away `penis` boxes. Keeping both `pussy` and `penis` boxes (PR #109, 0 extra CPU) hit
  every green/cyan genital and mosaic page (scores 0.23–0.80). AnimeSeg labels penises class 11
  (66–83 % on 3f419e p41/p42, 33 % on db9102 p10), and anime-seg gives close-up mosaics
  `character_mask` 0.01–0.03, which is why the palette guard missed them.
  - Shipped: `skin_hints.censor_skin_mask` hints an inscribed ellipse (radii 0.45 of box width and
    height) inside each `pussy`/`penis` box (score ≥ 0.2) with the series' skin ramp, excluding
    AnimeSeg hair/face-parts/clothes (`CENSOR_SKIN_SKIP`, keeping class 11), solid dark ink/bars
    (`blur < 60`), `pubic` hair (computed first so `censor_hair_mask`'s first-hint guard stays
    unchanged) and `flat` dark skin. Zero extra CPU or GPU per page.
  - GPU A/B against the current pipeline (15 pages across 7 archives):
    - Fixed (10 pages): 3f419e p42 (green penis → peach), 65825e p24 (13,769 green px → 0,
      (−18, −9) → (−24, +18)), 0b721a p12 (cyan penis mosaic (8, −26) → (−1, −2) warm peach),
      33a855 p17 (cyan mosaic 58 % → 0 %), p21 (teal mosaic → peach), p33 (cyan mosaic 66 % → 0 %,
      cyan leg warmed), p41 (cyan mosaic 72 % → 0 %), d1d85f p45 (teal crotch/mosaic → peach),
      plus bonus fixes on 0be05c p28 (gray-blue man's body → peach) and p21 (gray mosaic penis →
      peach).
    - Unchanged / clean (5 pages): db9102 p10 (already warm on current pipeline), 3f419e p41,
      0be05c p20 (0.22 % > 8 chroma), d1d85f p24 (pubic hair stays dark gray), d1d85f p42 (0.81 %
      > 8 chroma, pubic hair stays dark gray).
    - Regressions: none.
- **Monochrome-tinted inner covers as references (`references.is_monochrome_tint`, 2026-12-24;
  3-page GPU A/B on d7cc1c, 13.3 s GPU function):** found while surveying the 2026-12-20 uploads.
  d7cc1c had 7 pages passing `color_fraction >= 0.02`, 4 of which were single-ink tankobon inner
  covers on white paper (p2 and p182 indigo, p180 and p181 orange-red). Passing them to Cobra, the
  palette guard, skin ramp and hair fix turned dark hair bright indigo-blue and huge bare breasts
  pure white/lavender across dozens of pages (p21, p41, p57, p62, p82, p84, p93, p111, p143, p146,
  p163, p171).
  - Shipped: `references.is_monochrome_tint` flags pages with ≥ 30 % white paper (`v > 0.90`,
    `s < 0.15`), < 0.1 % neutral black (`v < 0.25`, `s < 0.25`), tinted dark ink (median saturation
    ≥ 0.30 on the darkest 5 %) and ≥ 85 % of colored pixels within ±20° of one hue. Flags all 4
    duotone pages on d7cc1c and 0 of 30+ real color references across tested archives (including
    d7cc1c p178, which has only peach skin + black line art). Monochrome pages stay untouched in
    the output archive but are excluded from Cobra, palette guard, skin color and hair/clothes
    references.
  - GPU A/B on d7cc1c p62, p82, p93 (3 full-color refs vs stored 7-ref output; also verified live
    `censor_skin_mask` from PR #110): p62 blue pixels 10.4 % → 0.0 % (indigo hair → dark
    auburn-black, warm skin 42 % → 89 %); p93 blue pixels 10.5 % → 0.0 % (white-blue breasts and
    blue penis → warm peach, warm skin 10 % → 86 %); p82 blue 3.3 % → 0.1 % (indigo hair → dark,
    warm skin 26 % → 80 %, mild yellow cast on lower breasts from p183's yellow background).
- **Survey of the 8 uploads of 2026-12-20 (2026-12-24; 951 pages; page numbers from 1):**
  automated cool/green/dark-red/gray scan across all 951 pages, plus cover, sample and suspect
  contact sheets inspected visually.
  - Clean or nearly: `588ae0` (185p, Takasugi Kou — clean throughout), `7382f7` (108p, Chinpan-bu —
    dark-skinned uncle stays warm brown and heroine's hair stays black; reddish pubic hair on p81),
    `23a198` (43p — blue hair stays consistent; green sleeve on p29, one-panel brown hair drift on
    p34), `927112` (22p — mostly clean; pale/grayish breasts on p3 and shoulders on p10–p11,
    reddish pubic hair on p13, warm orange cast on p16).
  - Found and fixed immediately: `d7cc1c` (184p, 4 monochrome-tinted inner covers poisoned references;
    fixed in PR #111).
  - New/recurring defects for `FUTURE_FIXES.md`:
    - **Blue/cyan patches on light skin (`f97957`, `cf80c5`):** `f97957` (41p, cover has blue jeans
      and a blue baby rattle so the palette guard allows `(22, −12)`/`(16, −10)` everywhere) turns
      bare breasts, legs and fluids bright sky-blue on p9, p24, p29, p32, p37, p38. `cf80c5`
      (160p, 0 colored pages) has blue/cyan skin and gray-blue bodies on p15, p22, p34, p63, p84
      and green-blue thigh shading on p36 (like `8a4ac1`).
    - **Pink/magenta cover bleed onto bodies (`82684a`):** 208p, mostly clean, but bright pink
      cover sheets/bra bleed pink onto her entire body on p162 (milder p78, p189), plus gray-blue
      face/crotch on p93, p139.
    - **Reddish pubic hair (`7382f7` p81, `927112` p13, `f97957` p32, `cf80c5` p23):** still shows
      up where `nopan`/`pussy` misses or sits on toned skin.
- **Live recheck of `33a855` after PR #110 (2026-12-24, Space job `20261224-140847-7e2266`, 42
  grayscale pages, 123.2 s GPU function, 131.0 s Hub quota / 3.12 s/page):** side-by-side visual
  check against the Dec 17 run (`33a855`) across 12 pages (`p1, 5, 9, 13, 17, 21, 26, 30, 31, 33,
  38, 41`). Every cyan, green and gray genital/mosaic patch fixed cleanly (`p13` cyan → peach,
  `p17` cyan → peach, `p21` both green mosaics → peach, `p26` green → peach, `p30`/`p31`/`p38`
  gray penises → peach, `p33` blue-cyan → peach and upper thigh warmed, `p41` blue-cyan → peach);
  zero regressions. Still visible on `7e2266`: uncolored white butt on `p21`, teal-cyan tights/leg
  on `p33` and thigh on `p41`, and pinkish page margins on `p9–p41`.
- **Visual audit of evenly-sampled pages across 11 recent archives (2026-12-24; 8 of Dec 20 plus
  `d21e06`, `a75e82`, `16d182`; 12 evenly spaced pages per archive):** automated outlier scans
  understated systemic defects that are obvious to a human reader on regular pages:
  - **Uncolored white/gray bare skin (10/11 archives):** huge butts, breasts, backs, legs and male
    bodies stay paper-white or gray — even post-`bare_flood` (`a75e82` p9, p26, p43, p68, p76, p85:
    6/10 sampled grayscale pages; `d7cc1c` p34, p84, p117; `588ae0` p18, p51, p168; `cf80c5` p15,
    p30, p73, p117, p131; `7382f7` p69; `f97957` p26, p34, p37; `927112` p11; `82684a` p39, p114,
    p133; `d21e06` p19, p41; `16d182` p10, p39; `7e2266` p21). `gate_mask` drops all AnimeSeg skin
    outside `boob`/`sideb`/`nopan`/`ass` boxes, and `bare_flood` skips boxes with ≥ 10 % AnimeSeg
    skin and cuts off white-drawn skin above gray 250 (`FALLBACK_TONES`).
  - **Tinted white page margins and gutters (10/11 archives, 54–97 % of pages):** `82684a` 96.6 %
    (median border chroma 16.0 — salmon-pink `RGB(255,210,207)` on nearly every page), `23a198`
    83.3 % (13.8), `d21e06` 81.6 % (14.7), `927112` 81.0 % (12.5), `f97957` 77.5 % (7.2), `16d182`
    74.5 % (8.5), `588ae0` 70.1 % (6.4), `cf80c5` 66.7 % (8.1), `d7cc1c` 56.8 % (5.8), `a75e82`
    54.3 % (5.2). `restore_original_detail` keeps Cobra's chroma and shading on pure-white paper
    margins and `_enhance` boosts it.
    - **Fixed (`postprocess.paper_margin_mask`, 2026-12-24, CPU only, ~4 ms/page, 0 GPU):**
      border-connected pure-white paper (`src_l >= 245`, 3×3 barrier closing 1–2 px gaps in panel
      outlines) is kept only when the component spans ≥ 50 % of an edge, touches ≥ 3 edges, or
      spans ≥ 15 % of two opposite edges. Tested visually across 52+ pages and stress-tested across
      all 403 grayscale pages of 6 archives (`82684a`, `d21e06`, `23a198`, `927112`, `f97957`,
      `33a855`): removes salmon-pink/peach/cyan borders and gutters cleanly (including afterword
      pages `82684a` p197 and `d21e06` p47–p48) while leaving full-bleed white legs touching one
      corner (`927112` p7, p9) completely untouched.
  - **Blue/cyan/purple skin and hair even with colored covers:** `f97957` (24/40 pages > 1 % blue;
    p9, p23, p24, p26, p29, p30, p32, p34, p37, p38), `7382f7` (p59 cyan breast, p79 cobalt
    crotch), `82684a` (p95 lavender-blue hair, p114 cyan hair, p170 blue crotch), `d21e06` (p32,
    p41), `7e2266` (p33, p41). Any blue garment/prop on the cover puts blue into `guard_cool_colors`.
  - **Root cause found for `bare_flood` misses (`fallback_mask` inside bare boxes, 2026-12-24;
    10-page GPU A/B on `a75e82` p43/p68 and `f97957` p24/p37/p38, 32.8 s Hub quota, 0 extra GPU):**
    `/skin_hint_inputs` showed `booru_yolo` already boxed the bare breasts/butts (`0.50–0.94`),
    and `bare_flood` grew them cleanly (2.2–13.1 % of page), but `anime-seg` (trained on color
    illustrations) returned `0.00` on those grayscale panels and wiped out 100 % of `bare_flood`;
    `blur <= 250` also cut holes in glossy white breasts (`a75e82` p68, `inner_med=251`).
    - **Shipped:** keep `bare_flood` inside each missed bare box (up to gray 255, with
      `paper_margin_mask` blocking white page margins), while keeping the existing
      `character >= 0.5 & blur <= 250` fence outside the box.
    - **GPU A/B results (live Space, also verified PR #114 clean white margins on `f97957`):**
      `f97957` p24 sky-blue breasts → warm peach; `f97957` p37 huge gray-blue breasts & butt →
      warm peach; `f97957` p38 top-right butt warmed (bottom panel huge breasts still sky-blue:
      `booru_yolo` had no `boob` box there and AnimeSeg 0 %); `a75e82` p43/p68 smoother tan/warm
      (PR #110's `censor_skin_mask` already fixed p43's bottom-right butt). Zero regressions.
    - **Remaining cause seen on `/skin_hint_inputs`:** `gate_mask` still drops 71–84 % of clean
      AnimeSeg `SEG_SKIN` outside bare boxes (`d21e06` p41: 21.7 % segmented, 3.5 % kept, leaving
      the man's legs blue-white; `a75e82` p43: 21.8 % segmented, 6.4 % kept).
  - **No-cover archive chaos (`cf80c5` 160p, `c266e1` 66p, `8a4ac1`):** with 0 colored pages,
    `palette_guard`, `hair_fix` and `clothes_fix` are off and the generic library runs every page;
    `cf80c5` flips the heroine's hair black → blue → brown → red-brown → dark brown → black, gives
    a man green hair (p160), and turns skin white or electric blue across 104/159 pages.
- **High fixes round 2 (2026-12-24, PRs #116–#118; 0 extra GPU per page):**
  - **Connected AnimeSeg skin gate (PR #116, `skin_hints.gate_mask`; 8-page GPU A/B, 44.3 s Hub
    quota):** keeps connected components of `(SEG_SKIN & ~covered)` touching any `BARE` box or
    high-confidence censor box (`score >= 0.5`, padded 0.4× across thin outlines). On 16 CPU-probed
    pages, all 4 clothed control pages (`23a198` p12, `33a855` p13, `d21e06` p10/p14) had 0.0 %
    change. GPU A/B: `d21e06` p41 man's blue-white body & legs → warm peach; `a75e82` p43 pure-gray
    legs & mismatched orange belly → uniform warm tan; `588ae0` p51 gray hip strip → smooth peach;
    `588ae0` p18 warmer bare arm; 0 regressions.
  - **Palette guard tiny-cluster pruning + blue/indigo hues (PR #117, `postprocess.py`; CPU only):**
    `reference_palette` drops k-means clusters below 2 % share (tiny title letters and logos:
    `82684a` 1.52 % cyan, `7382f7` 0.89 %/0.97 % blue title, `23a198` green title glow) and
    `_cool_outliers` now also catches blue/cobalt/indigo (`Cb > 6` with `Cr < 6`) in addition to
    green/cyan (`Cr < -2`). Offline check across 7 archives: fixed `82684a` p114 mint-green/cyan
    hair & p170 cyan crotch, muted `82684a` p95 & `7382f7` p59/p79 blue/cyan, fixed `23a198` p29
    neon-green sleeve; kept `23a198` dark-blue hair, `d21e06` blue kimono, and warm/pink untouched.
  - **0-cover Chunk-0 bootstrap refs, palette guard & hair fix (PR #118, `references.py`, `hair.py`,
    `jobs.py`; 10-page GPU A/B on `cf80c5`, 54.0 s Hub quota):** scores Chunk-0 pages (preferring
    warm skin + clear color, rejecting near-white and blue-streaked pages like `cf80c5` p15/p2/p3;
    picks `p11, p16, p12, p1`) and reuses up to 4 cleanest pages as series references +
    `palette_guard` for Chunks 1..N (deterministic on resume, turns off random `scenes` library),
    plus runs `HairFixer` at job end with `clothes=False, black_override=False`. GPU A/B on
    `cf80c5` (`p30, p59, p73, p117, p160`): PR #110/115/116 already eliminated p30 & p73's blue
    bodies, and Chunk-0 bootstrapping cut p160 blue 1.46 % → 0.05 % (cyan guy & splash → warm skin,
    muted green hair); 0 regressions.
  - **Live end-to-end verification on `f97957` (`20261224-153120-103090`, 40 grayscale pages,
    110.7 s GPU function, 118.5 s Hub quota / 2.96 s/page):** side-by-side check against Dec 20
    `f97957` across 10 key pages (`p9, 19, 23, 24, 29, 32, 34, 37, 38, 41`): sky-blue/gray-blue
    breasts & butt fixed on `p9` (blue 0.41 % → 0.05 %), `p24` (2.38 % → 0.05 %), `p32`
    (3.52 % → 1.35 %), `p37` (gray-blue breasts/butt → warm peach); tinted margins dropped 31/40 →
    14/40 (`p19, p23, p37, p41` border chroma → 0.0; remaining 14 are mostly full-bleed pages or
    short segmented edge strips like `p9`'s left edge); 0 regressions. Still blue on `f97957`:
    `p29`, `p34`, `p38` bottom panel (both `booru_yolo` and AnimeSeg miss those close-up panels,
    and the cover genuinely has blue jeans + blue rattle), plus `p23` top-left magenta pussy.
- **2026-12-25 live audit (148 pages across 3 archives) & PRs #120–#122 (0 extra GPU/CPU per page):**
  - Full-page visual audit of post-PR #114–#118 live outputs: `103090` (`f97957`, 40p 1 cover) plus
    two fresh live reconversions — `c266e1` (66p, 0 covers, 196.5 s GPU; first full end-to-end test
    of PR #118) and `23a198` (42p, 1 cover, 110.8 s GPU; 322.7 s Hub quota total, 2.99 s/page).
  - **0-cover end-to-end verification (`c266e1`, 66p, 5 chunks):** PR #118 completely eliminated the
    old run's rainbow hair chaos (`p25` red, `p30`/`p43` cyan, `p37`/`p38`/`p45` green → steady warm
    brown across all 66 pages) and fixed white bare skin (`p29`, `p31`).
  - **Self-inflicted High defect found via `/skin_hint_inputs` (fixed in PR #120):** `_ink_patches`
    closed screentone dots on bare skin or connected lace bras into massive 3.6–5.8 % neutral-gray
    blobs (`23a198` p37: 5.77 % grayed her entire bra, chest & genitals; `c266e1` p64: 5.30 % grayed
    her screentone thigh & the man's leg; `c266e1` p56: 4.09 % grayed her bottom-panel butt), while
    real pubic hair across all 8 ground-truth pages (`16d182` p12/14/24/38/42/43, `f97957` p24,
    `23a198` p40) measured only 0.04–0.64 %. Capping patch area at `PUBIC_MAX_AREA = 0.015` (1.5 %
    of page) and `censor_hair_mask` grow margin at `CENSOR_MAX_GROW = 0.12` of page width preserved
    100 % of real pubic hair while eliminating all three gray-skin/bra failures in GPU A/B (32.3 s
    Hub quota across 6 pages).
  - **Spread-leg pose boxes overlapping censor boxes (fixed in PR #121):** `booru_yolo` emits
    `split`/`sprd`/`vsplt`/`vsprd` on explicit spread-thigh panels where AnimeSeg misses skin;
    promoting them into `bare_boxes()` only when they overlap a `pussy`/`penis` censor box
    (`score >= 0.3`) keeps clothed pages 100 % unchanged and fixed `23a198` p40 (electric sky-blue
    right thigh → warm peach), warmed `23a198` p37 bottom thighs, and fixed `f97957` p23 top-right
    blue-gray thigh blotch in GPU A/B.
  - **Solid-black hair tone ceiling & dark-gray fix window (fixed in PR #122):** on `23a198`,
    solid-black hair (`tone = 0–6`) clamped `tone_range` IQR to ~3 (`hi = 26`), rejecting glossy
    screentone close-ups (`p30` at gray 59, `p34` at gray 79), and `fix_region`'s `±50` window only
    spanned `[0, 53]`, dropping dark-gray shaded strands (`54–100`) on `p34` head 1. Lifting
    `tone_range`'s ceiling to `DARK_SHADED_TONE = 85` when median `< 40` and giving dark hair
    (`tone < 110`) `gray <= max(tone, 2 * REGION_TONE)` (`<= 100`, strictly below brown neighbors at
    110 and eye masks at 125) turned both reddish-brown heads on `23a198` p34 glossy black.
  - **Live end-to-end verification on `23a198` (job `a86988`, 42 grayscale pages, 159.6 s GPU,
    179.8 s Hub quota, Space `253037e7`):** verified all 43 pages — `p37` (entire bottom half dead
    gray → seamless warm peach & matching bra), `p40` (electric sky-blue right thigh → uniform warm
    peach), `p34` (both huge reddish-brown heads → glossy black), 0 regressions. Remaining minor
    issues on `23a198`: `p6` blue pubic hair, `p30` profile head still purple-blue (identity gate on
    42-page pool), old man's hair alternating yellow/white (not on cover).
  - **Diagnostic notes recorded for later Medium work:**
    - On `f97957`, AnimeSeg v3 returns 98–100 % background (`0.0 %` skin on `p24/29/32/34/38`,
      `1.0 %` on `p23`), and `booru_yolo` labels sweat-covered bare breasts `bust` (`p29`, `p34`) or
      misses them (`p38` bottom panel), while the cover genuinely has blue jeans + light-blue rattle.
    - `23a198` dark-brown black-bar penises (`p14/26/27/32/40`) are actually drawn in dark gray
      screentone (`non-ink median 150–180`), not just black-bar blur.
    - `f97957` p32 missed the pubic-hair hint because `anime_censor_detection` only emitted `penis`
      boxes (0 `pussy`, 0 `nopan`).
- **2026-12-25 Medium bug fixes & live retest — PRs #124–#125 (0 extra GPU/CPU per page):**
  - **Non-art / duotone / banner reference filter (PR #124, `main/references.py`, `main/jobs.py`):**
    Audited 44 color pages across 15 real archives and found 8 garbage color pages polluting series
    references (and crowding out real covers in `pick_references(..., limit=4)` — e.g. `82684a`
    picked 3 purple/pink duotone pages + 1 real cover!):
    - `82684a` `p2, p4, p207` (purple-to-hot-pink duotone inner flaps & TOC, `nat_skin=0.000`)
    - `588ae0` `p185` (white-paper neon pink + lime-yellow scanlator credits banner, `nat_skin=0.000`)
    - `437b02` `p68` (lavender/silver storyboard preview page, `nat_skin=0.000`)
    - `0b721a` `p59, p60` (B&W manga pages with neon red/purple/blue speech bubbles, `nat_skin=0.003–0.018`)
    - `3f419e` `p49` (empty blue-window back cover, `nat_skin=0.011`)
    Every real full-color cover (30/30, excluding lone night-lit `Gitei` at `0.009`) measured
    `natural_skin_fraction >= 0.151` (`0.151–0.776` vs `<= 0.018` for all 8 garbage pages, an 8×
    gap). `filter_reference_pages` always drops `is_monochrome_tint` and `is_graphic_banner`
    (white-paper neon banners even when lone), and drops pages below `NATURAL_SKIN_THRESHOLD = 0.05`
    whenever at least one real cover passes (preserving lone night-lit covers like `Gitei`).
    Filtered pages still copy byte-for-byte into the output archive.
  - **Cool-guard pull & 0-cover bootstrap cyan filtering (PR #125, `main/references.py`,
    `main/colorizer/postprocess.py`, `main/jobs.py`):**
    - `bootstrap_score` previously only penalized dark blue (`Cb > 10, Cr < -4`), missing soft cyan
      streaks (`Cr < -6`) on `c266e1` chunk 0. Updated to penalize all cool streaks
      (`Cr < -6` or `Cb > 8 & Cr < 4` with chroma `> 10`).
    - On 0-cover archives, unguarded chunk 0 introduced a 2.04 % stray cyan cluster into
      `reference_palette(bootstrapped)`, disabling `guard_cool_colors` for chunks 1..N; passing
      `cool_min_share = BOOTSTRAP_COOL_MIN_SHARE (0.05)` for 0-cover bootstrap drops stray cyan
      while real covers keep `0.02` (preserving real 2.8 % blue jeans on `82684a` / `406030`).
    - `_cool_outliers` previously stopped `_GUARD_NEAR = 8` units short on the cyan side, where
      `_enhance(vibrance=0.35)` re-amplified cyan right back up. Pulling full outliers (`dist >= 20`)
      cleanly to `nearest` while keeping `dist <= 8` untouched (`t = 0`) eliminated the bounce-back.
  - **Live end-to-end verification on Space `16c09b3f` (82 grayscale pages, 271.0 s Hub quota total,
    3.30 s/page; plus 50.7 s earlier GPU A/B):**
    - `82684a` (all 6 original color pages + 16 grayscale pages including `p78, p95, p162, p189`,
      46.1 s GPU): all 6 original color pages preserved byte-for-byte; `p162` & `p189` bubblegum-magenta
      bleed & pink margins completely fixed → natural warm peach skin & crisp white margins across all
      16 pages, 0 regressions. (`p95` close-up hair still lavender-tinted; cover hair has lavender
      highlights and 16 pages is below `HairFixer`'s 15-head threshold.)
    - `c266e1` (full 66p 0-cover archive, 201.7 s GPU): verified all 66 pages — `p49` electric cyan
      hip/calf → soft neutral-warm (`cyan 2.78 % → 0.16 %`), `p51` glowing cyan penis → clean warm
      ivory (`7.03 % → 0.00 %`), `p56` dead-gray bottom butt & cyan thigh → warm peach butt & neutral
      thigh, `p64` dead-gray body/legs → warm peach; stray cyan across chunks 1–4 dropped > 60 %
      (`p17, p27, p39, p41, p42, p44, p51, p61` all → `0.00 %`), 0 regressions. Remaining mild spots:
      `p16` bottom-left dark hair blue tint (unguarded chunk 0), `p29` top-left pale pink-gray butt,
      `p56` top-left pale breast, `p60` edge cyan penis.
  - **Diagnostic checks recorded for remaining Medium items:**
    - `3f419e` full 50-page `/identity_inputs` confirmed PR #96 (`group_covers`) already fixes `p27`
      (`own=0.719–0.800`); `p28` (`head 121`, `own=0.675`) sits 0.005 below `BLACK_SIMILARITY=0.68`
      (lowering risks brown-bob false positives at `0.66`); `p35` middle-panel bob is the second wife.
    - `7382f7` `p81` & `927112` `p13` probed on `/skin_hint_inputs`: `7382f7` `p81` hair is a thin
      rim around a mosaic (`gaps=160 < 190`); `927112` `p13` has dense solid-black hair exceeding
      `PUBIC_MAX_INK` (reads dark reddish-brown, mild).
- **2026-12-25 third Medium fix run & live retest — PRs #128–#130 (0 extra GPU/CPU per page):**
  - **Retroactive chunk-0 palette guard on 0-cover archives (PR #128, `main/jobs.py`):**
    On 0-cover archives, chunk 0 (pages 1–16) ran before the bootstrap palette existed, leaving
    chunk-0 cyan/blue hair and clothing unguarded (e.g. `c266e1` `p16` bright blue hair, `p15`
    cyan shorts, `p04/05/09/10` blue/cyan streaks). `Worker._guard_chunk0` now applies
    `guard_cool_colors` to chunk-0 pages once the bootstrap palette is built (covers 1-chunk,
    multi-chunk, and resumed jobs, before `HairFixer`), re-encoding only changed pages.
  - **Bent-over poses (`jacko`/`jackx`) in censor-gated `POSE_BARE` (PR #129,
    `main/colorizer/skin_hints.py`):**
    Added `jacko` and `jackx` to `POSE_BARE` (bare only when overlapping a `pussy`/`penis` box
    `>= 0.3`, so 0 effect on clothed pages) and kept `nipple_f` detections from
    `anime_censor_detection` (already running per page). Offline probe showed `+12.4 %` clean bare
    butt flood on `33a855` `p41`, `+1.8 %` on `33a855` `p21`, and `18.6 %` hint on `1c89a4` `p74`.
  - **`nipple_f` bare-breast confirmation & expansion (PR #130, `main/colorizer/skin_hints.py`):**
    Promotes `bust` boxes overlapping `nipple_f >= 0.35` to bare and expands standalone `nipple_f`
    boxes (`>= 0.35`, not overlapping any bare/promoted chest box) by `2×` their side so
    `gate_mask` and `bare_flood`'s inner 60 % sample the surrounding breast skin.
    - Clothed controls (`432f8b` p22, `84bfce` p14, `c266e1` p1/p4/p5): `0` `nipple_f` hits, `0.0 %`
      change. Real bare-breast hits scored `0.48–0.76` (`1c89a4` p58 `+11.8 %`, `927112` p10
      `+7.7 %`, `927112` p11 `+10.7 %`).
    - 6-page GPU A/B (`31.4 s` Hub quota): `1c89a4` p58 olive-green breasts & areolas → natural
      warm peach & rose-pink; `927112` p10 & p11 pale washed breasts → rich, even warm peach; 0
      regressions.
  - **Live end-to-end verification on Space `31899ea8` (4 archives, 53 grayscale pages, `271.8 s`
    Hub quota):**
    - `c266e1` chunk 0 (16p 0-cover, `73.3 s` GPU): `p16` bright blue hair & blue shirt → clean
      natural dark hair (`cyan 0.91 % → 0.00 %`, `blue 1.78 % → 0.00 %`); `p15` cyan shorts/bed →
      warm taupe; `p04` blue `10.30 % → 0.78 %`, `p05` cyan `14.40 % → 3.42 %`, `p09` cyan
      `24.52 % → 6.83 %`, `p10` cyan `7.40 % → 0.33 %`; 0 regressions across all 16 pages.
    - `927112` full archive (21 grayscale + 1 cover, `104.7 s` GPU): `p10` and `p11` bare breasts
      clean warm peach end-to-end; all 21 pages clean peach skin & black hair (`p02` white shirt
      crisp white; `p03` sheer white top pale cream; `p10` background butt still white; `p13` pubic
      hair mild dark reddish-brown); 0 regressions.
    - `33a855` slice (3 covers + 8 gray pages `p5, 13, 21, 26, 31, 33, 38, 41`, `34.4 s` GPU):
      `p41` bright teal butt/thighs → natural warm peach (minor sage edge at bottom-right); `p21`
      upper thigh warmed, lower-right butt still white; `p33` right thigh still teal (no bare/pose
      box); clothed controls `p5, p13` & `p26, 31, 38` 0 regressions.
    - `0b721a` slice (all 4 original color pages + 8 gray pages `p3, 10, 12, 20, 28, 35, 45, 55`,
      `37.5 s` GPU; PR #124 recheck): `p12` completely fixed (clean peach skin & brown hair); `p28`
      still has a pale blue butt/crotch patch (only `bust 0.56`, `skin = 0.0 %`); `p55` guy's hair
      (not on cover) took the catgirl's cover purple (mild).
  - **Rejected offline checks (0 GPU):**
    - Character-masking `reference_palette` (`33a855` `p1/2/45`, `84bfce` `p1`, `432f8b` `p1`,
      `f97957` `p1`): `anime-seg` includes `33a855`'s blue sofa inside the foreground mask, so the
      blue sofa cluster `(16.5, −15.3)` stays in the palette, and `anime-seg` returns only `0.3–1.1 %`
      character mask on close-up `33a855` `p33`/`p41` anyway.
    - Unbounded `bare_flood` from high-confidence `penis`/`pussy` boxes: leaked onto white
      backgrounds on `33a855` p21 top-left and `f97957` p32 bottom-left. Not shipped.
    - `nipple_f` on sketchy `f97957` (`p29`, `p34`, `p38` bottom panel): `censor_detect_v1.0_s`
      emits no `nipple_f` boxes on those sketchy shaded breasts.
- **2026-12-25 fourth Medium fix run & live retest — PRs #134–#136 (0 extra GPU/CPU on normal
  pages):**
  - **Job-level dark-skin tone propagation & character-clipped borderline heads (PR #134,
    `main/colorizer/skin_hints.py`, `main/jobs.py`, `main/probe.py`):**
    Tracks confirmed dark-skinned head tones (`dark_tones`) across pages of a job. Once a job has
    confirmed dark tones (`>= DARK_HEAD_SCORE = 0.35`), dark-tagged pages with no detected dark
    head run `hand_flood` against `dark_tones` (clipped outside each hand box to
    `character >= 0.5`), and borderline heads (`0.20 <= score < 0.35`) matching `dark_tones`
    (within `HAND_TONE = 25`) grow `head_flood` clipped outside the head box to `character >= 0.5`
    (removing 100 % of the `50e2b5` p30 gray-wall leak: `3.12 %` wall dropped, `3.01 %` body
    kept). Zero effect on archives without a confirmed dark-skinned character.
    - Live verification on Space `c944b443` (`50e2b5` `p10/p13/p15/p30`, `16.9 s` Hub quota):
      `/skin_hint_inputs` jumped `p15` dark mask `0.00 % → 1.85 %` and `p30` `0.00 % → 3.00 %`
      while `p10/p13/p18` stayed identical (`6.82 % / 9.44 % / 2.70 %`); colored `p15` smurf-blue
      body & all 4 blue hands → rich warm dark brown; `p30` all 3 dark-skinned men → rich warm
      dark brown with the gray wall and window untouched; 0 regressions. **Resolves Medium #5.**
  - **Band-0 drift detection in `hair.matches` (PR #135, `main/colorizer/hair.py`):**
    `matches()` previously skipped band 0 (`gray < 60`), missing solid-black hair whose dark mass
    turned bright red or blue while thin highlight bands stayed near (`88f4b9` p15/p46/p60,
    `23a198` p23). Added `band_distance()` checking band 0 separately when it holds `>= 30 %` of
    the hair (`BAND0_SHARE = 0.3`), returning `max(d0, d_hi)` so neutral black outlines never
    dilute drift on lighter hair.
  - **Cross-page CCIP local consensus for unassigned & off-range heads (PR #136,
    `main/colorizer/hair.py`):**
    Heads that are unassigned (`character == -1`, e.g. recurring characters not on any cover or
    turned/upside-down heads) or outside their cover character's `tone_range` (excluding small
    `< MIN_HEADS` cover characters) check their top `15` cross-page CCIP neighbors (`sim >= 0.78`,
    matching `tone_range`), requiring `>= 5` neighbors, `>= 50 %` agreement with their KDE
    consensus profile, clear drift (`band_distance >= 16.0`), and skipping already-neutral
    solid-black hair (`chroma <= 8.0`).
    - Offline verification across 354 pages of 6 archives (`23a198`, `422b47`, `0b721a`, `88f4b9`,
      `3f419e`, `7cefd9`): **26/26 visually verified improvements, 0 regressions** — fixed
      `23a198` p21 (old man orange → soft silver-blonde)/p23/p30 top-left purple-blue/p41 red guy,
      `422b47` p13 (teacher orange → warm brown), `88f4b9` p15/p35/p46/p60 (upside-down wine-red →
      black), `0b721a` p11/p42 (gray → warm brown), `3f419e` second wife's drifted red/blue/gray
      panels (`p8/13/18/26/34/35/39/40/42/45` → warm brown), and `7cefd9` p30 (maroon boy → black;
      brown-haired boy on `p22` untouched).
  - **Live end-to-end Worker verification on Space `c944b443` (89 grayscale pages across 2 full
    archives, both temporary jobs deleted immediately after):**
    - `23a198` (42 gray + 1 cover, `120.5 s` GPU): `p21` old man hair, `p23` blue hair, `p30`
      top-left purple-blue head, `p34` brown hair, `p37`/`p40` bare thighs, and `p41` maroon guy
      hair all fixed live; 0 regressions.
    - `3f419e` (47 gray + 2 covers, `138.5 s` GPU): wife's red hair (`p7/p8/p26/p44`) → dark
      black, second wife's drifted red/blue/gray hair (`p13/p35/p40/p42`) → natural brown, dead-
      gray naked bodies (`p28/p30/p44`) and neon-green penis (`p42`) → warm peach, pink page
      margins → crisp white; 0 regressions. Remaining: `p27` middle panel (`own=0.674 < 0.68`).
  - **Rejected offline check (0 GPU):**
    - Outside-box `penis` `_ink_patches` for male pubic hair (`0be05c` p18/20/21/28, `f97957`
      p23/24/32/38): visual inspection showed false hits on shirt flies (`0be05c` p20), panel
      borders (`0be05c` p21), and SFX text (`f97957` p32). Not shipped.
- **2026-12-26 17-archive fresh-conversion audit (`c944b443`, 1,390 pages) & fifth fix run — PRs
  #138–#140 (0 extra GPU/CPU per page):**
  - Audited all 17 fresh conversions run on Space `c944b443` (`a9a0ea`, `ca9729`, `23725f`,
    `0a4d38`, `a1d89b`, `a50b88`, `39a28e`, `11f033`, `0b64cd`, `fb5af9`, `8652bc`, `1dede9`,
    `039c41`, `b630de`, `355eed`, `27a600`, `95fb8f`), confirming PRs #134–#136 live (`95fb8f`
    p15/p18/p30 dark-skinned men clean brown; `fb5af9` p16/29/49/51/56/64 clean; `8652bc` p162
    zero magenta bleed; `a9a0ea` & `ca9729` brand-new uploads very clean) and uncovering one
    **High** bug (`23725f` p2 grayscale reference-tile poisoning) plus one skipped-page **Medium**
    bug (`39a28e` p59–p60) and two fixable **Medium** hair bugs (`b630de` p8/p27/p30 & `355eed`
    p30 nape sheen).
  - **Partial-color reference filter & spot-color B&W story pages (PR #138, `main/references.py`,
    `main/jobs.py`):**
    - Across all 23 audited archives (17 fresh + 6 local), all 38 real full-color covers measured
      `grayscale_midtone_fraction <= 0.42` (`0.00–0.42`), while partial-color / spot-color B&W
      manga pages measured `0.76–0.80` (`23725f` p2 `0.80`, `39a28e` p59 `0.76`, p60 `0.79`).
    - `23725f` p2 (B&W page with one colored heroine cutout, `cf=0.065, ns=0.107, gray_mid=0.80`)
      passed `filter_reference_pages` and injected 8/9 grayscale `reference_tiles` (`cf=0.000` on
      3 tiles), making Cobra output grayscale on `p3/5/7/9/12/14/17/30/41`. `filter_reference_pages`
      now drops `is_partial_color` (`gray_mid >= 0.60` with `mid_share >= 0.20`) while keeping
      artist-colored cutouts untouched in the output archive.
    - `39a28e` p59 & p60 (`gray_mid=0.76–0.79, ns=0.003–0.017`) are B&W story pages whose only
      color is neon speech bubbles; `is_color_page` now returns `False` for `is_spot_color_manga`
      (`is_partial_color` and `natural_skin_fraction < 0.03`) so they are colorized instead of
      copied B&W. Monochrome inner covers (`gray_mid <= 0.08`), duotone flaps (`<= 0.02`), and
      white-paper credits banners (`mid_share < 0.20`) stay untouched.
  - **Confirmed-neighbor identity support for borderline black-cover hair (PR #139,
    `main/colorizer/hair.py`):**
    When a black-haired cover character drifts red on most pages, borderline heads (`own =
    0.645–0.675`, e.g. `b630de` p8:4, p8:6, p18:1, p27:0, p30:0) missed `BLACK_SIMILARITY=0.68`
    and failed color `support` because their neighbors also drifted. Added confirmed-neighbor
    identity support (`own >= 0.62`, `>= 5` neighbors with `>= 50 %` confirmed `character == c`,
    `own >= 0.68`, in `tone_range`, and cross-page CCIP `>= 0.75`). Offline across all 354 heads
    of `b630de` + `355eed`: 5/5 drifted wife heads fixed (`p8:4, p8:6, p18:1, p27:0, p30:0`), 0
    false positives (second wife's brown bob untouched).
  - **Partial-streak hair drift detection (PR #140, `main/colorizer/hair.py`):**
    `band_chroma` medians hide bright streaks covering `< 50 %` of a gray band (`355eed` p30:3
    top-right purple-blue nape sheen: `band_distance=9.8 <= 10`, yet `38.3 %` of hair pixels sit
    `>= 22` away from the black profile; all 353 other heads across `b630de` + `355eed` measure
    `<= 11.3 %`). Added deterministic `<=256`-pixel `hair_samples` and `has_partial_streak`
    (`STREAK_DIST=22.0`, `STREAK_SHARE=0.20`). Offline across 354 heads: 1/1 hit (`355eed` p30:3),
    0 false positives.
  - **Live end-to-end Worker verification on Space `747752c4` (4 slices, 50 grayscale pages,
    `174.6 s` Hub quota total, all 4 temp jobs deleted via `/job_action`, 0 GCS leftovers):**
    - `23725f` slice (`p1, 2, 3, 5, 7, 9, 12, 14, 17, 30, 48, 49`, `25.9 s` GPU): `p2` kept
      byte-for-byte; `p7, p12, p14` (previously dead grayscale) and `p17, p30` now richly colored
      matching the cover's burgundy hair & pink cardigan; 0 regressions.
    - `39a28e` slice (`p1, 59, 60, 81`, `8.5 s` GPU): `to_color=2`, both `p59` & `p60` fully
      colored matching cover purple-brown hair & crimson eyes; 0 regressions.
    - `b630de` slice (21 gray + 3 color, `59.7 s` GPU): `p8` middle-right & bottom-right and `p27`
      middle panel bright ginger-red hair → clean dark cover black live (`p30:0` at `own=0.645`
      needs the full 47p neighbor pool where it gets 8/10 confirmed neighbors vs fewer in the 21p
      slice); second wife's brown bob on `p8` preserved.
    - `355eed` slice (19 gray + 1 cover, `54.1 s` GPU): `p30` top-right electric purple-blue nape
      sheen → clean glossy black live; `p23, p34, p41` 0 regressions.
  - **Offline visual/probe checks recorded (0 GPU):**
    - `/skin_hint_inputs` on 14 failing pages confirmed `a50b88` (`db9102`) p9 (white panties) &
      p26 right panel (white buttoned blouse) and `0b64cd` p57 bottom-right (skirt) are clothed,
      not missed bare skin; `8652bc` (`82684a`) p95/p96 lavender hair is light-tone flashback art
      consistent across both pages.
    - Rejected offline: relaxing `fallback_mask` outside bare boxes when `anime-seg` misses
      (`char < 0.15`) and panel-bounded `bare_flood` from censor boxes leaked onto gray walls,
      hair, and speech bubbles (`a1d89b` p24/p32/p38, `039c41` p21/p33). Not shipped.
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
- **Model audit & CPU model benchmarks (2026-12-26, private scratch CPU Space, 0 GPU quota):**
  checked all 9 models against 2025–2026 Hugging Face Hub and arXiv releases, targeting similar
  heaviness on both ZeroGPU and Colab T4 (15.6 GB VRAM).
  - **Primary GPU colorizer — keep Cobra:** no newer Cobra weights since Apr 2025 (2026 commits
    are README-only). Newer alternatives don't fit the budget: FLUX.2-klein-9B RefControl LoRA
    (needs undistilled 9B Base + 8B Qwen3, ~50 steps, non-commercial, OOMs T4 and 5–10× slower),
    ColorizeDiffusionXL (18 GB checkpoint, CC-BY-NC-SA, single-ref sketch), MangaDiT (12B
    FLUX.1-dev, A100 80 GB, no standalone HF weights), Sana Manga Coloring v2 (reference-free),
    FLUX.2-klein-4B (no mature reference-manga LoRA).
  - **CCIP (`ccip-caformer_b36-24/model_feat.onnx`) — shipped (PR #142, Space `d89582d7`):** same
    `deepghs/ccip_onnx` repo and OpenRAIL license (366 MB vs 143 MB, 0 extra GPU/Colab cost). On
    Gitei's 288 hand-labeled heads (338 detected heads): wrong `W↔Y` assignments fell **8 → 4**
    (precision **95.7 % → 97.5 %**, fixing `p6:1`, `p7:2`, `p10:6`, `p30:1`), and off-cover
    husband `H` collisions onto woman `W` fell **18/19 → 2/19** (9× drop). Trade-off: 2.2× slower
    per head on CPU (1764 vs 789 ms/head on 2 vCPU) and more conservative `W/Y` recall (158/267
    vs 180/267 assigned).
    - Live end-to-end Worker retest on Space `d89582d7` (full 50p `b630de`, 47 grayscale + 3
      color, temp job `20261226-082019-cb90eb` deleted via `/job_action`, 0 GCS leftovers):
      `238.9 s` total worker time, `131.2 s` GPU function (`2.79 s/page`), `138.4 s` Hub quota
      (`2.94 s/page`). **Better:** `p27` middle panel ginger-red → dark black, `p08` middle-right
      & bottom-right red → dark black, and `p44` top panel (second wife's brown bob, wrongly
      turned black by old CCIP on `c944b443`) now stays warm brown matching `p43`; `p35` & `p40`
      brown bob preserved. **Worse / missed:** `p42` bottom-left (second wife's brown bob) stayed
      navy blue (previously fixed on `c944b443` via PR #136's `LOCAL_SIM=0.78`), `p30` upside-down
      wife head stayed warm brown, and `p44` bottom back-of-head turned dark. Cause: `b36-24`'s
      sharper cosine space (`deepghs/ccip_onnx` optimal distance threshold `0.213` vs `0.178`,
      ~0.035–0.05 lower raw cosine similarities) makes `hair.py`'s `LOCAL_SIM=0.78` /
      `BLACK_NEIGHBOR_PAIR=0.75` / `BLACK_SIMILARITY=0.68` gates slightly too tight; tracked in
      `FUTURE_FIXES.md` for 0-GPU offline recalibration via `/identity_inputs`.
    - **Recalibrated (`hair.py` PR #144) & Medium #1 bare-skin promotion (`skin_hints.py` PR #145),
      live-verified on Space `6d925e01` (`154.9 s` Hub quota total, 0 regressions):**
      - PR #144 (`TOP_SLACK=0.12`, adaptive `BLACK_SIMILARITY_FLOOR=0.48` via `p95_own - TOP_SLACK`,
        and `band_distance < LOCAL_NEAR` for local neighbor agreement): full 50p `b630de` live
        Worker run (temp job `20261226-091700-d63802` deleted via `/job_action`, 0 GCS leftovers;
        `247.5 s` worker, `130.2 s` GPU function, `138.6 s` Hub quota) fixed `p08` (`p8:4` &
        `p8:6`), `p27` middle panel, `p42` bottom-left (navy blue → warm brown), and preserved
        `p44` top warm-brown bob; 0 regressions. Offline `432f8b` clothes replay under `b36-24`
        also increased fixed pages from 12 → 15 (`[5, 7, 8, 11, 12, 20, 23, 24, 28, 30, 35, 40,
        43, 48, 61]`).
      - PR #145 (promote `bust`/`belly`/`butt` overlapping `pussy`/`penis >= 0.2` when AnimeSeg
        labels `< 5 %` `clothes`): live `/colorize_pages` (`skin_hints=True`, 3 pages, `16.3 s` Hub
        quota) fixed `039c41` (`33a855`) `p33` (electric-teal bare right thigh → seamless warm
        peach), `39a28e` (`0b721a`) `p28` (pale-blue bare butt → warm peach), and warmed `a1d89b`
        (`f97957`) `p24` belly/hips; 0 regressions (`432f8b` clothed-sex controls `p22/23/24/28`:
        0 hits).
- **2026-12-27 High #1–#3 fix run & live retest — PRs #150–#155 (Space `48b1e98d`, 0 extra GPU/page):**
  Following the 17-archive Dec 26–27 audit (PR #149), 0-GPU `/skin_hint_inputs` & `/identity_inputs`
  probes identified 6 root-cause code bugs across all 3 High issues:
  - **PR #150 (`postprocess.py`, `jobs.py`, `probe.py` — protect hinted bare skin from `paper_margin_mask`):**
    Open-panel white-drawn bodies connected to the page margin were erased back to pure paper-white
    by `paper_margin_mask` (`cdcbd9` p83: erased 83.8 % of hinted skin / 69.3 % of AnimeSeg skin;
    p98: 14.5 % / 19.4 %). Passing each page's RGBA `skin_hint` (`protect_hint`) into
    `restore_original_detail` protects hinted skin while keeping margins and gutters crisp white.
  - **PR #151 (`skin_hints.py` — warm-skin ramp guard):**
    Night-lit or cool/lavender-lit covers injected non-warm chroma into `skin_color` and
    `reference_ramp` (`cdcbd9` night cover: `flat=(6.0, 1.0)` and ramp bands 3–6 `(5..6, 0..4)`;
    `604df0` band 2 `(-4, 4)`; `09f31d` bands 0–6 `(-2..-3, 15..19)`). Added
    `is_natural_skin_chroma` (`Cb <= -5.0` and `Cr >= 8.0`) so non-warm cover bands fall back to
    `POOL_RAMP` / `POOL_CHROMA`.
  - **PR #152 (`postprocess.py`, `jobs.py`, `probe.py` — mid-confidence cool guard + hinted-skin guard):**
    Mapped `guard_cool_colors` character mask via `smoothstep(0.15, 0.50)` so mid-confidence
    character pixels (`0.55`, e.g. `4e07d1` p148) get full pull instead of bouncing back after
    `_enhance`; added `guard_hinted_skin` to pull cool/blue/cyan/green patches inside warm
    bare-skin hints back to the hint's chroma even when the cover has blue/purple clothing
    (`c1cd1d` p56 sky-blue chest patch: 98 % inside hint; 0.000 % false positives on clean pages).
  - **PR #153 (`clothes.py` — shifted garment profile reset + below-head `SEG_HAIR` recovery):**
    (1) `calibrate()` now resets `g.profile` to `g.chroma` when a garment's page gray shifts
    outside its cover luma range (Shinkansen's navy dress at cover luma 43–81 shifted to gray
    127–167 and read stale highlight band `(10, -1)`, painting fixed dresses gray instead of navy
    `(14, -10)`); (2) `page_fixes` promotes below-head `SEG_HAIR` pixels matching a distinct-tone
    anchor garment (`>= 50` gray from `hair_tone`, `>= 30` from `face_tone`) to `SEG_CLOTHES`
    (`604df0` p22 olive-brown dress had 28.9k px labeled `SEG_HAIR` at gray 154 vs black hair at
    12; `p35` gray object and `p50` beige bra untouched).
  - **PR #154 (`clothes.py`, `hair.py` — same-page cover merges, per-character assign, bimodal blond `fix_region`):**
    (1) `group_covers(features, ref_pages)` never merges two cover heads on the same reference page
    (on `cdcbd9` Gitei's night-lit cover, overlapping Yuji+Woman crops scored `0.8724 >= 0.75` and
    collapsed both leads into `[0, 0]`, giving Yuji `0` heads); (2) `assign()` computes each
    character's 95th-percentile threshold over heads closest to that character instead of all heads
    (on Gitei's 288 labeled heads: Yuji `0 → 48 Y` at `94.1 %` precision, `W↔Y` errors halved
    `10 → 5`, `H` collisions `4/19`); (3) `fix_region()` includes both modes for bimodal
    black-inked light hair (`>= 25 % < 60` and `>= 25 % >= 180`), fixing median-in-middle drops
    (`cdcbd9` p68:0 bright strands `90 → 37,798 px`; p23:2 `98 → 8,738 px`).
  - **PR #155 (`hair.py` — grayscale CCIP centroid for turned black-cover heads):**
    Turned/upside-down heads of a black-haired cover character (`fce53c` p4–41: `own 0.48–0.62 <
    hi_sim=0.63`) sit at `0.84–0.92` cosine similarity to the unit centroid of her confirmed
    (`own >= hi_sim`) grayscale heads, while other characters sit `<= 0.75` (`b63ac2` second wife:
    `0.71–0.75`). Confirming at `BLACK_PROTO_SIM = 0.80` with `>= 0.08` margin over other
    prototypes added `+19` drifted heroine heads on `fce53c` with `0` false positives on `b63ac2`.
  - **Live verification on Space `48b1e98d` (`308.2 s` Hub quota total: `31.1 s` `/colorize_pages`
    + `277.1 s` 3 Worker jobs, all 3 temp jobs deleted via `/job_action`, 0 GCS leftovers):**
    - High #1 `/colorize_pages` (4 pages): `cdcbd9` p83 dead-white breasts/torso → seamless warm
      peach (margins crisp white); `cdcbd9` p98 white thigh & blue mosaic smear → warm peach;
      `c1cd1d` p56 sky-blue chest patch → warm tan (purple shirt untouched); `4e07d1` p148 top edge
      muted (lower half confirmed ripped denim shorts).
    - Full `fce53c` Worker job (40 gray + 1 cover, `122.5 s` GPU): `p7` (2/4 heads), `p11`, `p23`,
      `p24` (upside-down electric teal), `p29`, `p41` all fixed to glossy cover black; 0 regressions.
    - `cdcbd9` Worker slice (24 gray + 1 cover, `77.8 s` GPU): `p23` bottom-middle, `p68` bottom-
      left close-up, and `p89` bottom-left Yuji blue/gray hair → exact warm blond; `p83` breasts/
      torso → warm peach + hair → glossy black; 0 regressions.
    - `604df0` Worker slice (17 gray + 3 covers, `54.5 s` GPU): `p22` top-panel olive-brown dress
      → rich cover navy; `p8` bottom-right gray dress → rich cover navy; `p35` gray object and
      `p50` beige bra 100 % untouched; 0 regressions.
- **2026-12-27 High #1–#3 Round 2 fix run & live retest — PRs #157–#159 (Space `7650f86f`, 0 extra GPU/page):**
  0-GPU `/skin_hint_inputs` & `/identity_inputs` probes across 9 archives (`09f31d`, `9a2f14`,
  `4e07d1`, `aab768`, `c1cd1d`, `07c0d6`, `a310f8`, `a50b88`, `604df0`) uncovered 3 more
  root-cause bugs across all 3 High categories (plus mapped the hard detector limits on the rest):
  - **PR #157 (`hair.py` — white-drawn blonde hair + protect clean solid-black hair):**
    (1) `_prepare_page()` dropped `tone = None` whenever hair and face gray sat within
    `SKIN_TONE_GAP = 20`, wiping out every frontal head of white-drawn blonde characters (`09f31d`
    p13/19/20/24/28/35: hair gray 240–246 vs skin 253–255, `in_hair = 45–62 %`). Gating the drop
    on `in_hair < SKIN_TONE_MIN_HAIR (0.30)` keeps the blushing-face guard for sparse hair while
    restoring all 6 silver-drifted blonde pages on `09f31d` (and unlocking `07c0d6` blonde man
    `p6/p14`); (2) non-black-override cover profiles (e.g. 0-cover `9a2f14` where Cobra drifted
    half of black hair brown) now skip `_is_neutral_dark(h)` unless `has_partial_streak` fires,
    saving 5 clean solid-black heads (`p1, 4, 5, 150`) on `9a2f14` and 1 on `09f31d`.
  - **PR #158 (`skin_hints.py` — bare `shld` boxes don't cut bare torsos):**
    In `gate_mask()`, a `shld` box with `< 5 %` AnimeSeg clothes and `>= 50 %` AnimeSeg skin
    (`c1cd1d` p10 right back: `skin=72 %, cl=0 %`) no longer cuts a rectangular wall across a bare
    torso connected to a bare/censor seed (`c1cd1d` p10 hint `15.97 % → 19.23 %`; `0.00 %` diff on
    all clothed controls `a50b88` p5/p10 and `604df0` p35/p50). `shld` still never seeds skin on
    its own.
  - **PR #159 (`clothes.py` — 2-means grayscale CCIP split for single-cover archives):**
    When only 1 character appears on the covers (`len(ids) == 1`), `hair.assign` had `margin =
    inf` and assigned 92.8 % of heads on `aab768` (tripping `MAX_SHARE = 0.7` and turning
    `clothes.py` off), while gray-to-color domain bias missed all 3 heads on `c1cd1d` `p48`.
    `_single_cover_targets()` splits unit grayscale page features into 2 clusters (requiring min
    share `>= 15 %`, center cosine `<= 0.85`, cover-sim gap `>= 0.04`) and passes
    `[cover_cluster, other_cluster]` to `assign()`. On `aab768`: `cos=0.703, gap=0.108`, assigned
    `92.8 % → 50.0 %`, **0/6 male heads** on `p14`/`p21` assigned; on `c1cd1d`: `cos=0.216,
    gap=0.293`, assigned `44.6 %`, fixing `p12` & `p48`; on `07c0d6`: `cos=0.439, gap=0.229`,
    assigned `38.7 %` (0 FP).
  - **Probed & deliberately kept strict (no-regression guards):**
    - `07c0d6` p50 (`penis` only) & p79 (`hip` only): both AnimeSeg (`0.0 %` skin) and `anime-seg`
      (`character_mask = 0.00`) emit zero signal on disembodied crotch close-ups, so luminance-
      filtering `guard_cool_colors` cannot reach them (and `07c0d6` p14's teal apron sits at
      `Y = 210`).
    - `09f31d` p38 bare `belly` (`skin=55 %, cl=0 %`) vs `604df0` p50 beige bra (`bust`, `skin=80 %,
      cl=0 %`): cannot blindly drop `bust`/`belly` from `COVERED` without risking bras/white tops.
    - `c1cd1d` screentone close-ups (`p32/37/48/96`, `tone 104–186`) vs `09f31d` tanned man
      (`tone 114–157`): on `09f31d`, the tanned man hits `0.852` cosine similarity to the
      black-haired husband's `gray_proto`, proving `tone_range` must stay strict in `hair.py`.
    - `c1cd1d` `p13/17/29` (`gray = 175`), `07c0d6` cafe apron, `2b9fce` white bikini: confirmed
      different/neutral garments from the cover outfit, so garment drift demoted from High → Medium.
  - **Live verification on Space `7650f86f` (`231.8 s` Hub quota total across 3 end-to-end Worker
    jobs, 72 grayscale pages, all 3 temp jobs deleted via `/job_action`, 0 GCS leftovers):**
    - `09f31d` slice (24 gray + 2 covers, `75.0 s` Hub drop): `p13, p19, p20, p24, p28, p35, p41,
      p54` silver-white hair → **exact golden blonde** (0 face bleed, 0 regressions).
    - `aab768` slice (24 gray + 1 cover, `77.5 s` Hub drop): `p15, p16, p18, p19` faded aprons →
      **cover green**; `p14` & `p21` man in glasses **100 % untouched**; `p27, p31, p48` nude skin
      warm peach (`p45` coat stayed neutral gray); 0 regressions.
    - `c1cd1d` slice (24 gray + 1 cover, `79.3 s` Hub drop): `p10` right back/shoulder seam
      completely smooth warm skin (note: unhinted left arm under clothed `shld` `cl=37 %` drifted
      slightly lavender on this run); `p12` & `p48` red-orange/brown dress → **cover purple** (man
      100 % untouched); `p56` sky-blue chest patch confirmed fixed live; 0 regressions.
  - **Rejected CPU swaps:**
    - `AnimeSeg v4` (`anime_seg_mask2former_v4.safetensors`, Swin-L): faster on PyTorch CPU
      (9.6 vs 17.0 s/page on 2 vCPU) but worse on grayscale skin (`netorase_p010` 100 % blank
      background; `osanazuma_p020` and `deliheal_p003` lost large bare-skin regions).
      `AnimeSeg-Next` (Dec 2026) is gated (HTTP 403).
    - `booru_yolo` `yolov8m_as03`: 2× slower (2256 vs 1172 ms/page) and 0/11 bare hits (`as`
      branch is SFW-only).
    - `anime_head_detection` `v2.0_s_yv11` (410 vs 449 ms/page, 2 fewer heads) and `v2.0_m_yv11`
      (774 ms/page, still missed `netorase` p15/p30 and `deliheal` p48).
    - `hand_detect_v1.0_s`, `censor_detect_v1.0_s`, `skytnt/anime-seg` `isnetis.onnx` are already
      the latest/largest weights; `wd-eva02-large-tagger-v3` and `pixai-tagger-v0.9-onnx` are ~3×
      heavier (1.2 GB).
- **2027-01-02 High #1–#2 Round 3 fix run & live retest — PRs #162–#164 (Space `37d225b3`, 0 extra GPU/page):**
  0-GPU `/skin_hint_inputs` (`a1d89b`, `07c0d6`, `a310f8`, `604df0`) and full-archive `/identity_inputs`
  (`11597e`, `978031`, `09f31d`, `c1cd1d`) probes identified 3 remaining root-cause fixes across High #1 and #2:
  - **PR #162 (`skin_hints.py` — hint `nipple_f` ellipses in `censor_skin_mask`):**
    AnimeSeg labels shaded bare areolas/nipples as class 0 or class 11 (or `erode(skin, k)` carves
    holes inside `boob` boxes), leaving unhinted spots Cobra painted gray-blue (`604df0` p64: 8
    `nipple_f` boxes had `6–27 %` hint coverage; `a310f8` p27: `0 %`). Including `nipple_f >=
    NIPPLE_SCORE (0.35)` (0 false positives on clothed controls) in `censor_skin_mask` raised offline
    box hint coverage to `70–82 %` (`604df0` p64), `65 %` (`a310f8` p27), and `62–69 %` on missed
    right nipples (`07c0d6` p25/p30).
  - **PR #163 (`clothes.py` — merge repeated character thumbnails across promo reference pages):**
    `group_covers` previously blocked all `p_old & p_new` merges, so promo/collage second references
    showing multiple thumbnails of the primary cover lead (`978031` p81: 4 thumbnails matching `p1`
    at `0.79–0.90` and each other at `0.76–0.87`) created 3 clone cover characters that stole 27
    heroine heads (`46 → 80` assigned heads once merged). `group_covers` now blocks direct same-page
    merges (preserving Gitei's overlapping-face guard) and blocks cross-page merges only when any
    colliding same-page pair has `sim < MERGE`.
  - **PR #164 (`hair.py` — non-black colored cover hair override & off-tone close-up margin):**
    Added `cover_hair()` for unshared, non-black, clearly colored cover hair (`mag >= 10.0`) on
    naturally-lit covers (`is_natural_skin_chroma`, automatically skipping night-lit Gitei `cdcbd9`
    and purple-washed `09f31d` p69). When page consensus drifts far in hue (`>= 35°`) or washes out
    (`< 40 %` chroma, `dist >= 16`), `plan()` overrides the profile with the cover's band-safe
    profile and applies the same identity confirmation gates (`hi_sim` / `gray_protos` / confirmed
    neighbors) as black cover hair. Off-tone close-ups (`c1cd1d` p16/21/24/32/37/48 drawn in light
    screentone when small panels are solid black) also qualify when their grayscale prototype gap to
    every other character (including the single-cover 2-means competitor) is `>= 0.25` (`c1cd1d`:
    `0.37–0.55`; male friend: `−0.62`, 0 FP).
    - Offline 0-GPU replay: `978031` `8h/7p → 65h/53p`; `11597e` `2h/2p → 83h/39p`; `c1cd1d` (48p
      slice) `5h/4p → 73h/36p`; `09f31d` control `11h/10p → 11h/10p` (0 regressions).
  - **Probed & confirmed detector-limited (no-regression guards kept):**
    - `a1d89b` p23/24/29/32/34/38: AnimeSeg returns `98–100 %` background (`0 %` skin) and
      `anime-seg` `0–4.6 %` on sketchy hatched art; `p38` bottom panel emits no `boob`/`nipple_f`.
    - `a310f8` p61 male abs: `class 11` also labels all speech bubbles on the page, so flooding
      `class 11` would tint speech bubbles peach.
    - `09f31d` p1: all 4 hugging cover heads share AnimeSeg hair (`shared=True`); tanned man's
      per-box cover hair `(-20, +17)` is warm medium brown (matching his pages' hue).
    - `c1cd1d` p96 tilted close-up: sits at `proto0 = 0.498 < 0.80` (kept out for safety).
  - **Live verification on Space `37d225b3` (`314.9 s` Hub quota total: `11.9 s` `/colorize_pages` +
    `303.0 s` across 3 end-to-end Worker jobs, 92 grayscale pages, all 3 temp jobs deleted via
    `/job_action`, 0 GCS leftovers):**
    - `604df0` p50 + p64 (`/colorize_pages`, `skin_hints=True`, `9.5 s` GPU fn / `11.9 s` Hub drop):
      `p50` clothed bra control 100 % clean; `p64` bottom-panel nipples warm peach-pink, top-panel
      nipples shifted from gray-blue to clean neutral gray (50×70 px dark-screentone nipples stay
      low-chroma at 1/8 hint grid).
    - `11597e` FULL archive (42 gray + 1 cover, `117.3 s` GPU fn / `137.9 s` Hub drop): `p16, p17,
      p35, p39, p40` patchy black/blue hair → **uniform cover indigo-navy**; father/men 100 %
      untouched; 0 regressions.
    - `978031` slice (24 gray + 2 refs `p1, p81`, `82.5 s` GPU fn / `87.5 s` Hub drop): `p13, p20,
      p44, p55, p65` brown hair → **exact cover purple** (`p81` promo collage merged cleanly;
      boyfriend 100 % untouched; minor turned profile on `p44` middle-left stayed brown); 0
      regressions.
    - `c1cd1d` slice (24 gray + 1 cover, `72.3 s` GPU fn / `77.6 s` Hub drop): `p10` smooth bare
      shoulder, `p12` purple sweater + deep purple hair, `p24, p32, p37, p48` light-screentone
      close-ups brown/mauve → **exact cover lavender-purple**; man 100 % untouched (note: `p48`
      right skirt stayed coral-orange on this 24p slice); 0 hair regressions.
- **2027-01-02 High #1 & Medium watchlist audit & Round 4 fix run — PRs #166–#167 (Space `1496df19`, 0 extra GPU/page):**
  Audited the remaining High row (`c1cd1d`, `07c0d6`) and all 9 Medium rows across 14 bucket
  archives (`07c0d6`, `a310f8`, `09f31d`, `c1cd1d`, `4e07d1`, `604df0`, `11597e`, `b63ac2`,
  `df4a4c`, `fce53c`, `2b9fce`, `cdcbd9`, `bfd302`, `a1d89b`) via local pixel diagnostics, 0-GPU
  `/skin_hint_inputs` probes (`a310f8`, `09f31d`, `4e07d1`, `c1cd1d`), and an 8-page raw unguarded
  Cobra capture (`35.2 s` Hub quota):
  - **PR #166 (`postprocess.py` — hue-preserving RGB gamut mapping in `_to_rgb` + `restore_original_detail`):**
    Root cause of lemon-yellow thighs (`c1cd1d` p44–45, p47, p66–67, p89, p95, p97), glossy
    yellow-green skin (`4e07d1` p26, p86–87), and bright neon-yellow semen/fluids (`fce53c` p32,
    `2b9fce` p41, p54): `restore_original_detail` combines white source luma (`src >= 240`) with
    warm peach Cobra chroma and `_enhance` vibrance, then PIL's YCbCr→RGB clipped `R` at `255` on
    `76–99 %` of those pixels while leaving `G` and `B` unclamped, rotating warm peach ~15–20°
    into neon lemon-yellow (raw Cobra had only `0.00–0.48 %` yellow-green on `fce53c` p32,
    `c1cd1d` p67, and `4e07d1` p86 before `_detail` inflated it 7–19×). `_to_rgb` now absorbs up
    to `_GAMUT_LUMA_PULL = 0.35` of bright overflow toward `model_low` (never darker than Cobra)
    and uniformly scales `(Cb, Cr)` so all three RGB channels fit `[0, 255]` with exact hue.
  - **PR #167 (`postprocess.py` — chartreuse / neon yellow-green outlier guard):**
    Extended `_cool_outliers` (`guard_cool_colors`), `reference_palette`'s `BOOTSTRAP_COOL_MIN_SHARE`
    filter, and `guard_hinted_skin` to catch chartreuse / neon yellow-green (`Cb < -10`, `Cr < 6`,
    `Cr < 0.32 * (-Cb)`) when far from every reference palette color (`4e07d1` p73 neon-green
    waving hand `0.44 %` pulled to warm peach; `09f31d` p13 golden blonde hair `0.01 %` untouched;
    healthy warm tan skin in `guard_hinted_skin` `0.00 %`).
  - **Probed & deliberately kept unchanged (0-GPU offline findings):**
    - **Dark-skinned / tanned tone consistency (`a310f8`, `09f31d`):** `/skin_hint_inputs` showed
      both manga draw the tanned man's skin in light-to-mid flat tone (`Y = 187–255`, above
      `DARK_SKIN_LUMA = 165`), AnimeSeg splits his shirtless torso between `SEG_SKIN` and
      `SEG_CLOTHES`, `a310f8`'s tanned man has no face on the cover (arm only), and `09f31d`'s
      tanned man sits at `0.852` CCIP to the light-skinned husband.
    - **Uncensored pubic hair (`604df0` p41/43/44/47/68, `df4a4c` p44, `11597e` p6, `b63ac2` p17):**
      Visual check of full-page `_ink_patches` surrounded by warm colored skin hit vulvas, mouths,
      nipples, collarbones, and SFX text on negative controls (`604df0` p50, `df4a4c` p20/p30).
      Rejected; remains detector-limited until an uncensored genital detector is available.
    - **Washed-out pages (`11597e` p15–16, `df4a4c` p26, `cdcbd9` p2/105, `604df0` p3, `bfd302`
      p17/47):** Visual audit showed 6 of 8 are high-white dialog/credits pages whose faces are
      already colored; only `df4a4c` p26 (`mid_ch_med = 4.5`) and `cdcbd9` p2 have uncolored gray
      midtones from Cobra itself (`paper_margin_mask` ruled out at `<= 1.2 %` of midtones).
    - **Colab T4 vs ZeroGPU H200 (`b63ac2` p42):** `colab.py` passes identical `ColorizeParams`,
      `library_sets`, `skin`, and lossless PNG `hints` as `gpu.py`; minor latent drift comes from
      T4 SM 7.5 vs H200 SM 9.0 FP16 SDPA/cuBLAS kernels (plus JPEG q95/q96 transport).
    - **Non-cover garments (`df4a4c` p36, `09f31d` p33):** Both covers are topless/nude, so those
      garments do not appear on any cover.
  - **Live verification on Space `1496df19` (`114.9 s` Hub quota across 30 grayscale pages: 2
    end-to-end Worker jobs + 3 `/colorize_pages` checks; both temp jobs deleted via `/job_action`,
    0 GCS leftovers):**
    - `c1cd1d` Worker slice (16 gray + 1 cover, temp job `20270102-093458-9f9bb5`, `47.0 s` GPU):
      yellow-green pixel share fell on every bad page — `p45` `11.25 % → 0.20 %`, `p67` `9.95 % →
      0.08 %`, `p47` `6.79 % → 1.69 %`, `p66` `6.47 % → 0.01 %`, `p89` `4.65 % → 0.03 %`, `p44`
      `2.09 % → 0.81 %`, `p97` `1.81 % → 0.02 %`, `p95` `1.15 % → 0.11 %`, `p75` `4.76 % → 4.02 %`
      (hand lotion softened; dark-Y pouring stream stays slightly yellow); `p56` sky-blue chest
      still clean; 0 regressions.
    - `4e07d1` Worker slice (8 gray + 3 covers, temp job `20270102-093808-bd1910`, `27.5 s` GPU):
      `p86` `2.92 % → 0.37 %`, `p87` `0.88 % → 0.14 %`, `p26` `1.13 % → 0.46 %`, `p73` neon-green
      waving hand → soft warm cream-peach (`1.86 % → 1.55 %`, remaining `1.5 %` is green bg
      bokeh), `p148` `0.38 % → 0.01 %` (denim shorts kept); `p89` top-right glossy lime highlights
      stayed (`3.03 % → 2.92 %`, within ~10 chroma of cover cluster `(-9.2, 0.8)`); 0 regressions.
    - `/colorize_pages` (`palette_guard=True`, `skin_hints=True`, `subtle`, bucket skin refs):
      `fce53c` `p32` neon-yellow semen → clean cream-white (`2.06 % → 0.06 %`), `p38` `0.39 % →
      0.25 %`; `2b9fce` `p41` neon-yellow hands/arms → warm peach (`8.31 % → 0.84 %`), `p54`
      thighs → warm peach (`2.20 % → 0.26 %`); `09f31d` `p13` golden blonde hair 100 % preserved
      while over-yellow skin highlights cleaned up (`8.44 % → 2.23 %`), `p37` golden beer can &
      tanned man 100 % preserved (`0.88 % → 0.35 %`).
- **Round 5 — Full-archive live audit & High/Medium fixes (2027-01-02, PRs #169–#171, Space `18ef979c`, `264.6 s` Hub quota total):**
  - Scanned 16 GCS archives (including previously un-audited Dec 25–26 jobs `1dede9`, `8652bc`,
    `0a4d38`, `a50b88`, `fb5af9`, `a54a1e`, `f2ddb0`, `95fb8f`) and ran a full 41-page live baseline
    re-conversion of `fce53c` on `1496df19` (`117.0 s` GPU, temp job `20270102-095523-646a73`,
    deleted). Visual inspection of all 41 live pages exposed two real High hair bugs still occurring
    live on 8/40 pages (`p7, p9, p12, p18, p19, p27, p35`) plus bare-skin gaps on `07c0d6 p25/p50`,
    `09f31d p38`, and `fce53c p15/p37/p40`.
  - **PR #169 (`main/colorizer/hair.py`, `tests/test_hair.py`):** Colored-page + padded-crop
    AnimeSeg fallback (`HairFixer._augment_sparse_hair`) whenever full-page grayscale AnimeSeg
    returns `< 5 %` hair inside a detected head box (`< MIN_HAIR`). Full-page colored AnimeSeg
    recovered `fce53c p9` (`h0: 2.7k → 92k px`, `h1: 0 → 34k px`, `h2: 49k → 58k px`), `p12`
    (`0 → 231k px`), `p35` (`0 → 27k px`), and padded grayscale crop recovered sideways `p27 h0`
    (`0 → 69k px`). Zero extra calls on normal pages, 0 GPU.
  - **PR #170 (`main/colorizer/hair.py`, `tests/test_hair.py`):** Stage-1 confirmed anchored
    neighbors (`pair >= BLACK_NEIGHBOR_PAIR = 0.75`) now vote in `support` for remaining in-range
    heads of an anchored cover character in `hair.plan()`, fixing extreme-pose drifted heads
    (`fce53c p7` both remaining heads, `p18` top, `p19` top) in a single pass when Cobra drifts the
    majority of pages, while keeping distant heads (`pair < 0.75`) untouched.
  - **PR #171 (`main/colorizer/skin_hints.py`, `tests/test_skin_hints.py`):**
    1. Promoted `belly` boxes in `bare_boxes()` when AnimeSeg sees `>= 50 %` skin and `< 5 %`
       clothes (verified `0/8` false positives on clothed control pages `604df0 p8/22/50`, `07c0d6
       p7/58`, `c1cd1d p12/29`, `a310f8 p7`, where max clothed `belly` skin was `28 %`; `09f31d p38`
       bare belly measured `55–59 %, cl=0 %`).
    2. Added `censor_adjacent_mask()` for high-confidence `pussy`/`penis` boxes (`>= 0.5`) not
       overlapping a `head` box (skips blowjobs like `fce53c p8`), with `< 5 %` clothes and `< 10 %`
       skin: expands asymmetrically (`pad_x = s`, `pad_top = 0.35 * bh`, `pad_bot = s`), clips to
       the censor box's panel via `clothes.panel_cut`, and runs `bare_flood(..., max_tone=246)`
       below pure white paper/speech bubbles.
  - **Rejected in Round 5:** Post-Cobra high-frequency blood-red/cool pubic hair detector (`hp >= 24`,
    warm-skin ring) still hit false positives on `604df0 p8/p50` and `df4a4c p10/20/30/36` while
    missing `604df0 p43/44/47/68` and `df4a4c p44`. Candidate HF uncensored detectors
    (`KiraCensora`, `krau/anime-body-part-yolo26m`, `kitsumed`) are AGPL-3.0 (incompatible with MIT).
  - **Live verification on Space `18ef979c` (`147.6 s` Hub quota; temp job `20270102-102605-e5ad41`
    deleted, 0 GCS leftovers, 0 regressions):**
    - `fce53c` full 41-page Worker conversion (`124.3 s` Hub quota): `p7` (4/4 heads), `p8`, `p9`
      (all 3 close-ups), `p12` (navy close-up), `p18` top, `p19` top, `p27` top, and `p35` mid-left
      all fixed to clean jet black; `p15/p26/p37/p40/p41` skin/thighs warmed cleanly; 0 regressions
      across all 41 pages.
    - `/colorize_pages` (`23.3 s` Hub quota): `07c0d6 p50` bright sky-blue bare thighs → clean warm
      peach (zero cross-panel leak), `07c0d6 p25` bare thighs → warm peach, `07c0d6 p51` clothed
      control 100 % identical; `09f31d p38` lavender bare belly → clean warm peach, `09f31d p13`
      golden blonde hair 100 % preserved.
- **2027-01-02 CPU optimization: reuse `anime_head_detection` results — PR #173 (Space `5ca499aa`,
  0.00 s GPU quota):**
  - `SkinHinter.dark_bodies` and `HairFixer` / `HairPrefetch` both call `head_detector().detect(...,
    conf=HEAD_SCORE)` (~449 ms/page on 2 vCPU). Added opt-in `cache_detections=True` on
    `head_detector()` (non-head `BodyPartDetector` instances bypass hashing completely) and per-job
    thread-safe `reuse_heads()` keyed by `(detector, size, sha256(rgb), float(conf))`, caching
    successful results including empty `[]` in exact box order, skipping errors, bounded at 2048
    entries, and resetting cleanly on job end or resume (`main/colorizer/skin_hints.py`,
    `main/jobs.py`, `main/probe.py`).
  - Live 0-GPU verification on Space `5ca499aa`: `a310f8` p13–16 matched 16/16 `/skin_hint_inputs`
    output files and JSON report byte-for-byte (warm wall time `76.40 s → 67.78 s`); dark-skinned
    `Netorase Apart` (`95fb8f` p10/13/15/18) logged `Head detector reused 4 results, cached 4` and
    `AnimeSeg reused 4 label maps, cached 4`.
- **2027-01-02 CPU experiment: double-encoding check on re-encoded JPEG/WebP pages (0 GPU, no code
  change needed):**
  - Tested 32 real pages across 4 GCS archives (`fce53c` PNG→JPEG q95/q89, `604df0` JPEG q89→q89,
    `c1cd1d` and `09f31d` WebP q89→q89) by passing full-resolution `restore_original_detail` RGB
    through `encode_page` once vs twice (simulating unchanged regions outside hair/clothes fixes).
  - Quantitative `1× vs 2×` delta: `fce53c` `54.69 dB` Y / `50.29 dB` RGB (`p99 = 2.9`), `604df0`
    `55.22 dB` Y / `52.09 dB` RGB (`p99 = 2.0`), `c1cd1d` `52.09 dB` Y / `47.17 dB` RGB (`p99 = 3.6`),
    `09f31d` `51.24 dB` Y / `47.15 dB` RGB (`p99 = 3.4`); Y PSNR vs pre-encode raw fell `1.25–1.62 dB`
    (`46.0–48.4 → 44.8–46.8 dB`).
  - Visual 300 % nearest-neighbor inspection of speech-bubble text (`09f31d p20`, `c1cd1d p12`,
    `604df0 p8`), Japanese SFX (`c1cd1d p60`), and fine hatching/screentones (`c1cd1d p12/p60`,
    `604df0 p8/p50`, `fce53c p10`, `09f31d p13`) showed `1×` and `2×` are visually indistinguishable.
    Skipped temporary lossless intermediates (no visible damage to justify disk/CPU/resume overhead).
- **Round 6 — Uncensored genital/pubic hints (`yolov8m_pp13`) + `hip` overlap promotion & bucket re-audit (2027-01-02, PR #176, Space `940c1927`, `259.6 s` Hub quota total):**
  - Discovered `yolov8m_pp13` inside the already-permitted `deepghs/booru_yolo` repo (same MIT
    author permission as `yolov8s_aa11`; classes `pns`, `spr`, `ptr`, `fng`, `cun`, `pzu`, `hjb`,
    `orl`, `trb`). Probed on a temporary private free-CPU scratch Space (deleted when done) across
    17 uncensored/pubic/penis watchlist pages and 11 strictly clothed controls: `0/11` false
    positives on clothed controls even at `conf = 0.20`, `0.67 s/page` for 1 full-page view and
    `1.90 s/page` for 3 views on 2 vCPU.
  - **PR #176 (`main/colorizer/skin_hints.py`, `tests/test_skin_hints.py`, `README.md`):**
    1. Added lazy `SkinHinter.pp_boxes` running 1 full-page view by default and adding the 2 crop
       views only when an existing bare/pose/censor/nipple/`pp13` signal is present.
    2. Extended `censor_skin_mask` to hint tight anatomical `pns` (`>= 0.33`, `>= 0.40` near heads)
       and `spr` (`>= 0.45`) boxes with a shaded-organ speech-bubble guard (`blur < 248` when inner
       median `< 230`), keeping overlapping speech bubbles (`604df0` `p61`) pure white.
    3. Added panel-clipped, margin/head/clothes/aspect-guarded `pp_hair_mask` for uncensored pubic
       hair inside or directly above `spr`/`ptr`/`fng`/`cun` and non-head `pns` boxes.
    4. Added `"hip"` to `CENSOR_COVERED_PROMOTE` and included `pp13` explicit boxes (`>= 0.35`) in
       `bare_boxes` overlap promotion (`07c0d6` `p78` bare hip overlapping `pussy`, `11597e` `p6`
       `jackx` overlapping `spr`).
  - **Offline probes kept unchanged:** `4e07d1` `p85` tilted blue head sits at `sim = 0.57–0.635`
    within its own chapter (`p78–92`), only `0.043` above the man (`0.527`), so lowering
    `LOCAL_SIM` was rejected; `a310f8` `p61` `class 11` shares gray 250 with speech bubbles;
    `07c0d6` `p79` cover has cyan cluster `(+9.0, -8.9)` within dist `6.1` and only standalone `hip`
    boxes (`hip` also fires on clothed skirts like `604df0` `p26`); `604df0` `p26` top panel is
    headless (head cropped above `y=0`).
  - **Live verification on Space `940c1927` (`259.6 s` Hub quota total, 0 regressions; temp Worker
    job `20270102-134313-0c1589` deleted via `/job_action`, 0 GCS leftovers):**
    - `/colorize_pages` (`47.4 s` Hub quota): `604df0` `p61` concrete-gray penis → warm natural
      skin (speech bubble 100 % pure white), `p43` sky-blue vulva → warm peach & red pubic hair →
      dark neutral, `p44` bright blood-red pubic hair → clean dark neutral, `p63` gray vulva → warm
      flesh, `p22` control clean; `df4a4c` `p44` top-left & top-right red pubic hair → clean dark
      neutral (`p30` control clean); `11597e` `p6` bottom-left pubic hair → dark neutral; `07c0d6`
      `p78` bare hip → smooth warm peach.
    - Full 69-page live Worker re-conversion of `604df0` (`212.15 s` Hub quota, `191.7 s` GPU,
      `509.6 s` wall = `7.72 s/gray page`, `3.21 s/page` Hub GPU): visual audit of all 69 pages
      confirmed `p61/p43/p44/p47/p63` fixes, `p8/p11/p22` navy dress, 69/69 jet-black hair, and
      0 regressions; remaining misses logged (`p41` `ptr 0.208 < 0.30`, `p32`/`p38`/`p66` dark or
      foreshortened angles, `p64` blue tip above ellipse + neutral-gray nipples, `p68` sparse hair).
    - Audited 10 additional GCS archives (`f2ddb0`, `a54a1e`, `bfd302`, `0a4d38`, `a50b88`,
      `fb5af9`, `1dede9`, `27a600`, `7382f7`, `588ae0`), logging decensored `1dede9` (`p150` red
      penises, `p45` gray-blue penis, `p115`/`p164` red pubic hair, pre-PR #176) and `7382f7`
      `p105` non-cover pants drift in `FUTURE_FIXES.md`.

The full experiment history with numbers was in `FEASIBILITY.md` (and the original product plan
in `PLAN.md`). Both were removed once this summary replaced them; read them with
`git log --diff-filter=D -- FEASIBILITY.md PLAN.md` and `git show <sha>^:FEASIBILITY.md`.
