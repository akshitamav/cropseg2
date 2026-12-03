# Decisions log
Every decision about data, preprocessing, prompts, methods, metrics and evaluation, with where it is written down.
Started 2026-11-13 from three sources: Claude's project memory, the code, and the notes (README.md, PAPER_REFERENCE.md,
CONTENTS.md, datasets_processing/README.md, data_selection/README.md, and the paper draft artifact
https://claude.ai/artifact/5kLoHj6zVCQRg6dv7AG1DF, read 2026-11-13).

- **Status**: every entry is PROPOSED until approved. Change it to APPROVED or REJECTED (with a line saying why)
- **Evidence**: `file:line` (line numbers as of 2026-11-13 11:24; analyze.py and selftest.py were edited during that session),
  `paper §x` (the draft artifact), or "from memory, not yet verified"
- **Alternatives considered**: only alternatives written down somewhere; "none recorded" otherwise. Nothing invented
- Places where memory, code and notes disagree are listed at the end, under [Disagreements](#disagreements)

Template for new entries:
```
## D-000  <short title>
Status: PROPOSED
Area: data | preprocessing | prompts | methods | metrics | evaluation
Decision: <what we do>
Why: <reason, citation if any>
Alternatives considered: <...>
Evidence: <file:line | paper section | "from memory, not yet verified">
Date: <when decided, if known>
```

---

# Data

## D-001  Three datasets: Sen1Floods11, S1S2-Water, GEOID-Flood
Status: PROPOSED
Area: data
Decision: Test on Sen1Floods11 (Bonafilia 2020), S1S2-Water (Wieland 2024) and GEOID-Flood (Chiriaco 2026, held-out set).
Why: Three public SAR flood/water benchmarks with labels, each with published trained-model scores to cite as context.
Alternatives considered: MMFlood was used in the pilot and replaced by GEOID-Flood.
Evidence: data.py:30; README.md:2; paper §3.1, §6.3 ("MMFlood instead of GEOID-Flood"); unused/CONTENTS.md:2
Date: MMFlood replaced 2026-11-09 (unused/CONTENTS.md:2)

## D-002  Test images come from each paper's own test set
Status: PROPOSED
Area: data
Decision: Sen1Floods11: the 90 chips of `flood_test_data.csv` (Bolivia not used). S1S2-Water: tiles of the whole images whose split is "test". GEOID-Flood: the held-out set (EMSR857-871).
Why: Nothing is trained, so the split is not needed against leakage, but a paper's score only compares on its test images.
Alternatives considered: Bolivia (Sen1Floods11's second test set) left out; GEOID-Flood's main test split not used.
Evidence: data_selection/select_images.py:38-55; data_selection/README.md:5-7; PAPER_REFERENCE.md:59
Date: not recorded

## D-003  20 images per dataset, chosen at random, seed 2026, one per flood event first
Status: APPROVED (by the user in chat, 2026-11-13: keep plain random sampling from the test sets; random within water-share groups and the whole test set were considered and not chosen)
Area: data
Decision: 20 images per dataset (60 in total). Random with `SEED = 2026`. Every event gets one image before any event gets a second. Event = Sen1Floods11 event, S1S2-Water whole image, GEOID-Flood flood area (EMSRxxx-y).
Why: A random test sample keeps the hard cases; picking one per event first spreads the sample over floods.
Alternatives considered: The pilot chose images by label-radar agreement (AUC >= 0.90) and a water-share range. That was replaced by random selection.
Evidence: data_selection/select_images.py:19-20, 69-83; data.py:57-62; data_selection/README.md:11; paper §3.4, §6.3, Appendix B
Date: not recorded (the S1S2-Water images were picked again 2026-11-12, data_selection/README.md:6)

## D-004  Only selection rule: at least 95% of pixels have SAR data and a label
Status: APPROVED (by the user in chat, 2026-11-13, together with D-003)
Area: data
Decision: An image qualifies if >= 95% of its pixels are not no-data in `ground_truth.png`. There is no water-share rule and no image is removed by hand.
Why: A random test sample. The cost is dry images (see D-044) and all-water images, which are reported separately.
Alternatives considered: The pilot's water-share and agreement rules (D-003).
Evidence: data_selection/select_images.py:21, 106; data_selection/README.md:10, 14; paper §3.4
Date: not recorded

## D-005  Label-radar agreement and water share are recorded but not used to choose
Status: PROPOSED
Area: data
Decision: `selected_test.csv` stores the water share and the SAR agreement AUC (on a 5x5-smoothed VH). Neither is used to select. The AUC is blank with < 50 water or < 50 land pixels.
Why: Diagnostic only; using it would bias the sample towards easy images.
Alternatives considered: Using it as a rule (pilot).
Evidence: data_selection/select_images.py:28-35, 59-65, 111; data_selection/README.md:13
Date: not recorded

## D-006  Score all water (permanent + flood) in every dataset
Status: PROPOSED
Area: data
Decision: For the SAR runs, water = permanent + flood water in all three datasets. GEOID-Flood classes 1 and 2 = water, 255 = no data.
Why: The three datasets label water differently; all-water is the common denominator. GEOID-Flood does the same for single post-event images.
Alternatives considered: Flood-only IoU (the GEOID-Flood paper's main number) is not used.
Evidence: datasets_processing/convert_geoid_flood.py:9-10, 49; README.md:4; PAPER_REFERENCE.md:12; paper §3.1
Date: not recorded

## D-007  Label files: 255 water, 0 land, 128 no data
Status: PROPOSED
Area: data
Decision: `ground_truth.png` uses 255 = water, 0 = land, 128 = no data, and no-data pixels are not scored. No data = no SAR pixel, or the label is unsure (Sen1Floods11 -1, GEOID-Flood 255, S1S2-Water valid mask 0).
Why: One format for three datasets.
Alternatives considered: none recorded
Evidence: masks.py:5; datasets_processing/common_structure.py:71-74, 86-94; convert_sen1floods11.py:19-21; convert_geoid_flood.py:35-36; convert_s1s2_water.py:75
Date: not recorded

## D-008  Optical runs are scored on the optical picture's own label
Status: PROPOSED
Area: data
Decision: Sen1Floods11 uses its one label (drawn on S2). S1S2-Water uses the authors' S2 mask (`ground_truth_s2.png`; no data where `_s2_valid` = 0). GEOID-Flood uses permanent water only (`ground_truth_permanent_water.png`), because its optical picture predates the flood.
Why: Water can change between the S1 and S2 dates, and GEOID-Flood's S2 cannot show the flood.
Alternatives considered: Scoring optical on the SAR label.
Evidence: data.py:38-40, 85-87; datasets_processing/export_optical.py:48-55; convert_geoid_flood.py:10, 54; README.md:82; paper §3.2
Date: not recorded

## D-009  S1S2-Water: 8 random 512 px tiles per test scene, scene 31 excluded
Status: PROPOSED
Area: data
Decision: Each S1S2-Water test scene is cut into 512 x 512 tiles on the S2 10 m grid. 8 random tiles with >= 95% SAR data are kept per scene, seeded with 2026 + scene number. Scene 31 is excluded because its S1 file is uint16, not the documented Int16 dB x 100 (authors' issue #15). That leaves 15 scenes and 120 tiles.
Why: The scenes are 100 km wide; 8 tiles per scene give a manageable pool. Scene 31's unit is unknown.
Alternatives considered: The paper's own 256 px patches (not used).
Evidence: datasets_processing/convert_s1s2_water.py:22-25, 46-50, 89; data.py:47-52; datasets_processing/README.md:33; paper §3.3
Date: not recorded

## D-010  GEOID-Flood: 1024 px images cut into four 512 px tiles, kept at >= 95% valid
Status: PROPOSED
Area: data
Decision: Each 1024 x 1024 held-out image gives up to four 512 x 512 tiles. A tile is kept if >= 95% of its pixels have SAR data and a label. That gives 2,401 tiles.
Why: One input size (512) for all datasets.
Alternatives considered: The paper's 256 px windows (used for its metric only).
Evidence: datasets_processing/convert_geoid_flood.py:11, 20-21, 40-46; datasets_processing/README.md:34; paper §3.4
Date: not recorded

## D-011  GEOID-Flood: GRD post-event SAR, not RTC
Status: PROPOSED
Area: data
Decision: Use the S1 GRD post-event file, as in the paper's main results (Table 2).
Why: GRD is the paper's main benchmark input. Caveat: the paper's held-out results (Table 5) used RTC, so no paper score matches our exact SAR and images.
Alternatives considered: RTC (the Table 5 setting).
Evidence: datasets_processing/convert_geoid_flood.py:5-6; datasets_processing/README.md:27; README.md:99; paper §3.3
Date: not recorded

## D-012  S1S2-Water data version: Zenodo v1.0.1
Status: PROPOSED
Area: data
Decision: Download Zenodo record 11278238 (v1.0.1). The paper cites v1.0.0 (record 8314175). Two of the six zip parts differ and the change is not documented.
Why: v1.0.1 is the current record. The difference is reported as a limitation.
Alternatives considered: v1.0.0.
Evidence: README.md:98; PAPER_REFERENCE.md:70; paper §3.3, §8.2
Date: checked 2026-11-12 (memory: s1s2-water-paper)

## D-013  SAR input is the VH channel only
Status: PROPOSED
Area: data
Decision: The model sees one gray VH picture. VV is converted and saved but not used.
Why: VH separates water best among single bands (S1S2-Water: VH beats VV; Sen1Floods11's Otsu and weak labels use VH).
Alternatives considered: VV and a VV/VH RGB composite (the pilot used VV; the pilot's zero-shot also compared VV, VH and VVVH_rgb).
Evidence: data.py:37; datasets_processing/README.md:28; PAPER_REFERENCE.md:58; paper §1, §6.3, Appendix B
Date: not recorded

## D-014  Each image is also run as its optical (Sentinel-2) picture
Status: PROPOSED
Area: data
Decision: Two modalities x three datasets = six evaluation sets, on the same 60 images.
Why: Compare SAR with optical on the same ground.
Alternatives considered: none recorded
Evidence: data.py:36-37; run.py:67; README.md:6; paper §3.2
Date: not recorded

# Preprocessing

## D-015  No speckle filtering or correction of our own; each dataset keeps its authors' processing
Status: PROPOSED
Area: preprocessing
Decision: Sen1Floods11 is used as released (dB, no filter). S1S2-Water is used as released (authors' SNAP graph: thermal noise removal, sigma0, 3x3 median filter, terrain correction, dB). GEOID-Flood is converted linear -> dB (10 log10) as the authors' loader does, with no filter. The three datasets therefore do not look alike.
Why: Do not invent processing. The cross-dataset difference is reported as a limitation.
Alternatives considered: none recorded
Evidence: datasets_processing/graphs/sen1floods11.xml:1; graphs/geoid_flood_paper.xml:1, 15-16; datasets_processing/README.md:25-26; README.md:97; paper §3.3, §8.2
Date: not recorded

## D-016  S1S2-Water resampled to 10 m in linear power, labels by majority
Status: PROPOSED
Area: preprocessing
Decision: The released S1 rasters are 6-10 m. Tiles are cut on the S2 10 m grid. SAR is averaged in linear power (BOX resample) and converted back to dB. A pixel is water if > 50% of the S1 pixels under it are water, and no data if any S1 pixel under it has no data.
Why: The paper and the authors' SNAP graph say 10 m (authors' issue #12). S1 and S2 rasters share the corner and extent (checked on 5 scenes, 2026-11-12).
Alternatives considered: none recorded
Evidence: datasets_processing/convert_s1s2_water.py:6-10, 40-42, 68-69, 74-75; README.md:100; paper §3.3
Date: 2026-11-12 (data_selection/README.md:6)

## D-017  VH dB -> 8-bit gray with one window per dataset, from the SAR alone
Status: PROPOSED
Area: preprocessing
Decision: The window runs from the 1st to the 99th percentile of all VH pixels of the dataset's test images, rounded outward to whole dB. Sen1Floods11 -36..-9, S1S2-Water -49..-11, GEOID-Flood -37..-7 dB. Values below the window are black, above it white. S1S2-Water is sampled every 4th pixel and row.
Why: S1S2-Water's water is much darker (thermal noise removed), so one shared window either clips its water or flattens the others. The window is set without labels so no test label shapes the input.
Alternatives considered: One window for all (-30..-5 made 76% of S1S2-Water's water black; -50..-5 left 55 gray levels between water and land in Sen1Floods11). An earlier version set the windows from the test labels (5th percentile of water to 95th of land); it was replaced before any SAR run.
Evidence: data.py:31-34; datasets_processing/vh_windows.py:1-5, 17, 38, 54; datasets_processing/common_structure.py:35-37; graphs/*.xml (VH targetBand); datasets_processing/README.md:28-30; paper §3.3
Date: replaced before any SAR run (date not recorded)

## D-018  VV window -25..0 dB in all three datasets
Status: PROPOSED
Area: preprocessing
Decision: VV is mapped -25..0 dB -> 0..255. It is saved but not used.
Why: not recorded
Alternatives considered: none recorded
Evidence: graphs/sen1floods11.xml:13; graphs/s1s2_water.xml:19; graphs/geoid_flood_paper.xml:15; PAPER_REFERENCE.md:51
Date: not recorded

## D-019  No-SAR pixels are black in the picture
Status: PROPOSED
Area: preprocessing
Decision: No-data pixels are set to 0 in VV.png and VH.png. Pixels darker than the window are also 0, so for the model "black" means either no data or very dark. No-data pixels are not scored; dark-below-window pixels are.
Why: not recorded (a consequence of D-017).
Alternatives considered: none recorded
Evidence: datasets_processing/common_structure.py:62-68; README.md:96; paper §8.2 ("Rendering")
Date: not recorded

## D-020  Optical pictures: bands and brightness per dataset
Status: PROPOSED
Area: preprocessing
Decision: Sen1Floods11 uses B12-B8-B4 and S1S2-Water uses B12-B8-B3, both as reflectance x 255 with no stretch. GEOID-Flood uses B4-B3-B2 with a per-tile, per-band min-max stretch.
Why: Bands follow each paper's composite, and SWIR2 for S1S2-Water is our choice. None of the papers gives a Sentinel-2 display stretch, so the GEOID-Flood stretch is ours.
Alternatives considered: none recorded
Evidence: datasets_processing/export_optical.py:6-10, 24-27, 74-83; datasets_processing/README.md:40-46; paper §3.3
Date: not recorded

## D-021  Pictures are sent as PNG, shrunk if the long side exceeds 1536 px
Status: PROPOSED
Area: preprocessing
Decision: Every image is sent as PNG. Images whose long side is above `MAX_SIDE = 1536` are shrunk with Lanczos (our 512 px inputs are never shrunk).
Why: not recorded
Alternatives considered: none recorded
Evidence: llm.py:26, 100-105, 112-115
Date: not recorded

# Prompts

## D-022  Paint colour: blue on SAR, magenta on optical
Status: PROPOSED
Area: prompts
Decision: The model is asked to paint water blue on the gray SAR pictures and magenta on the optical pictures.
Why: SAR is gray, so blue stands out. In false- and true-colour composites water can already be blue, while magenta is neither water nor land (our design choice; the paper flags it as having no log entry).
Alternatives considered: Blue on optical (rejected for the reason above).
Evidence: masks.py:7-11; README.md:43; paper §4.2
Date: not recorded

## D-023  Zero-shot prompt shares the water hint and size request of every other painting prompt
Status: PROPOSED
Area: prompts
Decision: `"This is a SAR (radar) satellite image. Water appears dark and smooth. Highlight any water with a blue overlay. Return the image at the same size."`
Why: So that a loop and zero-shot differ only by the loop.
Alternatives considered: The shorter prompt quoted in the paper's Appendix A (see Disagreement X-01).
Evidence: methods.py:55-57
Date: not recorded

## D-024  Prompt texts of the loop and oracle methods
Status: PROPOSED
Area: prompts
Decision: These are the prompts as written in methods.py: SELF_REFINE, CRITIC (under 150 words, spatial), GENERATOR (critique inserted), ORACLE_CRITIC (one fix, fixed format Action/Region/BoundingBox/ImageSize), BOX_CRITIC (ORACLE_CRITIC without the label sentence, with an assert that "ground truth" is absent), FIX, CROP, and ORACLE_GENERATOR. Every box critic prompt is followed by `size_note(512, 512)`.
Why: The size note is there because without it the critic makes up its own coordinates. One fix per cycle, because several fixes at once contradicted each other in earlier runs.
Alternatives considered: Several fixes per critique (earlier runs).
Evidence: methods.py:152-158, 173-186, 204-232, 235-239, 249-250, 276-280, 108-113; paper Appendix A
Date: not recorded

## D-025  Optical prompts: SAR templates with words swapped, critic's text untouched
Status: PROPOSED
Area: prompts
Decision: For optical runs, "blue" becomes "magenta" and the SAR descriptions become the dataset's optical description (`PICTURE`). The SAR critic's dark/bright rule is rewritten to water/not water. An assert stops the run if a SAR word is left. The swap is applied to the template before the critic's words are filled in, so those words are sent as written.
Why: Same experiment on the other modality. True-colour water can be green or brown, so "dark = water" does not hold there.
Alternatives considered: none recorded
Evidence: methods.py:15-50; llm.py:134-138; run.py:27-30
Date: not recorded

## D-026  Prompt texts are fingerprinted in every run
Status: PROPOSED
Area: prompts
Decision: run.json stores a SHA-256 fingerprint of the exact prompts a method sends, for that band and dataset (after the optical swap). A changed prompt makes old runs stale.
Why: Provenance; no run can silently mix prompt versions.
Alternatives considered: none recorded
Evidence: methods.py:440-455; data.py:156-168, 197-211
Date: not recorded

# Methods

## D-027  One model: gemini-nano-banana-2.1 through LangChain, as both generator and critic
Status: PROPOSED
Area: methods
Decision: Default provider is Gemini, `gemini-nano-banana-2.1`, via langchain-google-genai 4.4.2. The same model is critic and generator. Decoding settings (temperature etc.) are the provider defaults; none is set in code. ChatGPT (gpt-4o) and Claude (outlines) paths exist but have not been run.
Why: The only provider tested on the real API.
Alternatives considered: ChatGPT and Claude (future work; Claude answers with outlines, a different task).
Evidence: llm.py:23, 85-98 (no temperature argument); requirements.txt; README.md:48-52; paper §4.7 (TODO: record decoding settings)
Date: not recorded

## D-028  Eight methods
Status: PROPOSED
Area: methods
Decision: zero_shot, voting, self_refine, generator_vs_critic, generator_vs_critic_with_crop_and_paste, generator_vs_oracle_critic, generator_vs_oracle_critic_with_crop_and_paste, and oracle_generator.
Why: Q1 zero-shot vs threshold; Q2 drawing ceiling (oracle generator); Q3 words ceiling (oracle critic); Q4 interface (crop-and-paste).
Alternatives considered: none recorded
Evidence: methods.py:436-438; README.md:27-39; paper §1, §4.4
Date: not recorded

## D-029  Zero-shot and oracle generator: n = 5 independent calls, score = mean over calls
Status: PROPOSED
Area: methods
Decision: Default n = 5. Each call is independent; the result is the mean IoU of the n calls.
Why: The model's answer changes on every call.
Alternatives considered: none recorded
Evidence: run.py:70; data.py:43-44; analyze.py:29-30; README.md:46, 83, 91; paper §4.4
Date: not recorded

## D-030  Voting: per-pixel majority of the zero-shot masks, a tie is land
Status: PROPOSED
Area: methods
Decision: A pixel is water if > 50% of the saved zero-shot masks say so. Needs >= 3 calls and every planned call.
Why: Shows how much loss is run-to-run noise (see D-046).
Alternatives considered: none recorded
Evidence: methods.py:92-105
Date: not recorded

## D-031  Loops start from zero-shot call 1 and run n = 5 cycles; zero-shot must exist first
Status: PROPOSED
Area: methods
Decision: Step 0 of every loop is zero-shot call 1 of the same image, and the loop runs n cycles (default 5). A loop method fails the image if that call is missing or stale; it does not make the call itself.
Why: Making call 1 inside a loop would leave a one-call zero-shot run that looks finished.
Alternatives considered: none recorded
Evidence: methods.py:81-89, 143-149; run.py:70; README.md:41; from memory (method-decisions-2026-11-12 item 5), consistent with the code
Date: 2026-11-12/13 (memory)

## D-032  Critics see the scored mask drawn on the input, not the generator's raw picture
Status: PROPOSED
Area: methods
Decision: Every critic, and self_refine, sees the last attempt as its extracted mask, drawn in our colour at 40% input / 60% colour.
Why: So the critic judges exactly what is scored.
Alternatives considered: none recorded
Evidence: methods.py:1-4; masks.py:67-81; README.md:42; paper §4.4
Date: not recorded

## D-033  Oracle critic sees the label as white water, black land, gray unknown
Status: PROPOSED
Area: methods
Decision: The label is shown as an RGB picture: 255 water, 0 land, 128 no data.
Why: not recorded
Alternatives considered: none recorded
Evidence: masks.py:97-102; methods.py:204-207
Date: not recorded

## D-034  Crop-and-paste geometry: 8 px margin, square crop >= 64 px, sent at 512 px bicubic
Status: PROPOSED
Area: methods
Decision: The paste region is the box plus 8 px, kept inside the image. The crop is the smallest square holding it, at least 64 px, shifted (not cut) to stay inside the image, and enlarged to 512 px (bicubic) for the generator. The crop mask is brought back with NEAREST.
Why: The margin puts the water edge in the paste. The square shape is used because image models answer in a few fixed shapes, and a thin crop came back re-framed (observed in development). The 64 px minimum gives the model something to look at, and models do better with bigger pictures.
Alternatives considered: Non-square crops (came back re-framed).
Evidence: methods.py:264-274, 367-382; paper §4.5
Date: not recorded

## D-035  Crop-and-paste merge is monotone inside the paste region
Status: PROPOSED
Area: methods
Decision: ADD = mask OR crop mask; REMOVE = mask AND crop mask; only inside the paste region.
Why: Localising the edit and fixing its direction stops the generator from undoing a correct fix elsewhere (our interpretation).
Alternatives considered: Whole-image repaint from words (methods M4/M5).
Evidence: methods.py:400-405; paper §4.5
Date: not recorded

## D-036  Rollback only in the oracle crop-and-paste method; its result is its best step
Status: PROPOSED
Area: methods
Decision: If a step lowers IoU below the best so far, the next cycle starts from the best mask. Every edit is still saved and scored. The result is the best step, so it is a ceiling. The non-oracle crop-and-paste method has no rollback.
Why: Rollback needs the score, which only the oracle has.
Alternatives considered: Oracle crop-and-paste without rollback over all 5 rounds, to separate the box from the undo (future work).
Evidence: methods.py:409-433; data.py:140-145; paper §4.4, §9
Date: not recorded

## D-037  Box reader rules
Status: PROPOSED
Area: methods
Decision:
- The last Action and the last box in the reply count, in either order. Reading stops at the first complete box.
- Each number goes to the coordinate named for it: x1/y1/x2/y2, xmin..ymax, Gemini's `[ymin, xmin, ymax, xmax] = [..]`, x/y/width/height, or "from x a to b, y c to d".
- Refused, never guessed:
  - numbers without coordinate names
  - `box_2d` (0..1000)
  - an ImageSize that is not the image size
  - a box outside the image (2 px slack)
  - an empty box
- A refused box is a no-op step, and the refused-box rate is reported.
Why: The prompt asks for pixels, and converting units would mean guessing the convention. A 0..1000 box that falls inside the image cannot be detected, so a high refusal rate is the warning sign.
Alternatives considered: Converting 0..1000 boxes. Reading unnamed numbers in a fixed order (the first version; revised the same day after a second review).
Evidence: methods.py:282-362; README.md:45; paper §4.5; memory method-decisions-2026-11-12 item 1 (consistent with the code)
Date: 2026-11-12 (memory; methods.py:282)

## D-038  Only failed model calls become no-op steps; any other error crashes the image
Status: PROPOSED
Area: methods
Decision: In loops, `llm.CallFailed` (API error, no picture, unreadable or re-framed picture, no outlines) becomes a logged step that changes nothing. A refused or unreadable box is also a no-op step. Any other error fails the image loudly.
Why: Failing the image would drop exactly the images the model struggles with, and a bug must not pass as a model failure. See Disagreement X-09 on how broadly `llm.send` converts errors.
Alternatives considered: A broad catch (`tried()` in an earlier version, removed).
Evidence: methods.py:128-135, 385-406; llm.py:60-63; README.md:44; memory method-decisions-2026-11-12 item 4; memory research-engineer-rules
Date: 2026-11-12 (memory)

## D-039  Retry and give-up rules for failed calls
Status: PROPOSED
Area: methods
Decision:
- zero_shot and oracle_generator retry a failed call in place and log every failure to failures.csv.
- In every method, an image is given up after 5 failed calls in a row (`llm.MAX_FAILS_IN_A_ROW`).
- 3 images given up in a row stop the run (`run.MODEL_DOWN_IMAGES`).
- Rate limits are waited out with pauses of 30/60/120/240 s.
- Out of credits stops the run.
Why: An outage must not pass as "no improvement". The earlier rule (give up after 1 failure) caused 17 restarts on the fake model at 22% failures.
Alternatives considered: Giving up after one failure (replaced 2026-11-13).
Evidence: methods.py:67-78; llm.py:34-39, 65-68, 140-151; run.py:16, 22-61; README.md:44, 46, 53; memory method-decisions-2026-11-12 item 5
Date: revised 2026-11-13 (memory)

## D-040  Re-framed replies are refused (aspect ratio change > 2%)
Status: PROPOSED
Area: methods
Decision: A reply whose aspect ratio differs from the input's by more than 2% is a failed call. Otherwise the reply is resized to the input size (bilinear).
Why: Stretching back a re-framed picture would move the water. 2% is at most 5 px on 512.
Alternatives considered: none recorded
Evidence: llm.py:27, 236-261; paper §4.3
Date: not recorded

# Metrics

## D-041  Mask reading: colour change towards the paint colour, thresholds 25 and 10
Status: PROPOSED
Area: metrics
Decision: A pixel is water if (a) its hue towards the paint colour rose by >= 25 and (b) each of the colour's channels rose by >= 10, or reached 255 when it started within 10 of it. Hue = mean of the colour's channels minus the mean of the others. Both thresholds are stored in run.json.
Why: The model returns a picture, not a mask. The thresholds were set by hand on blue before any run; magenta reuses them untuned. Sensitivity is reported, not tuned.
Alternatives considered: none recorded
Evidence: masks.py:14-35; data.py:167; README.md:95; paper §4.2
Date: before any run (date not recorded)

## D-042  Water IoU per image, no-data excluded; IoU = 1.0 when neither has water
Status: PROPOSED
Area: metrics
Decision: IoU = |pred ∩ label water| / |pred ∪ label water| over valid pixels. If neither has water, IoU = 1.0. Precision, recall, F1, land IoU, accuracy, area ratio (NaN without water), false alarm and painted share are also stored.
Why: Standard water IoU. The 1.0 convention makes dry images a lottery, hence D-043 and D-044.
Alternatives considered: none recorded
Evidence: masks.py:104-130; paper §5.1
Date: not recorded

## D-043  Per evaluation set: mean, pooled and wet IoU; pooled and wet are primary
Status: PROPOSED
Area: metrics
Decision: Report the mean IoU over images, the pooled IoU (pixels of all images added up; for call methods all calls are pooled), and the wet IoU (mean over images with >= 0.1% water). Pooled and wet are the numbers to read.
Why: Dry images move the mean IoU between 0 and 1 on a single pixel. Pooled IoU is how GEOID-Flood scores.
Alternatives considered: Mean IoU per image as the main score (PAPER_REFERENCE.md; see X-08).
Evidence: analyze.py:78-88, 102-150; README.md:84; paper §5.1
Date: not recorded

## D-044  Dry image = label water < 0.1% of scored pixels; dry images get painted share
Status: PROPOSED
Area: metrics
Decision: `DRY = 0.001`. On dry images, report the mean share of the image painted as water.
Why: IoU means nothing on images with no water.
Alternatives considered: none recorded
Evidence: data.py:41; analyze.py:109, 114, 136-137; paper Terms, §5.1
Date: not recorded

## D-045  Registration check: shift of the reply against the input
Status: PROPOSED
Area: metrics
Decision: Each reply's shift is estimated by cross-correlating the brightness of unpainted pixels, normalised by their overlap. It is stored per step (`shift_px`). It is blank when < 10% of the picture is unpainted.
Why: A shifted picture scores low for the wrong reason. Three 98-100% water tiles gave false shifts of 85-235 px before the 10% rule.
Alternatives considered: none recorded
Evidence: masks.py:38-59; data.py:239-242; README.md:85; paper §4.3
Date: not recorded

## D-046  Report the voting gap: voting IoU minus mean single-call IoU
Status: PROPOSED
Area: metrics
Decision: Per dataset and evaluation set, report the mean single-call IoU, the voting IoU and the difference, in the export/summary.
Why: The gap shows how much of the loss is run-to-run noise. You asked for it on 2026-10-29.
Alternatives considered: none recorded
Evidence: analyze.py:110 (vs_zero for voting = voting minus mean single call); paper §6.2 ("Voting gap"); memory voting-vs-single-gap
Date: 2026-10-29 (memory)

## D-047  No-model baselines: Otsu and fixed dB thresholds, raw and 5x5-smoothed
Status: PROPOSED
Area: metrics
Decision: Baselines are computed on the same 8-bit VH pictures. Otsu is computed per image on the non-black pixels. Fixed thresholds are -18, -20, -22 and -24 dB. Each is run with and without 5x5 mean smoothing over non-black pixels, and black pixels count as water. All ten are reported; none is picked.
Why: The fairest comparison on the same images. The papers' numbers come from trained models. The fixed range is described as "from the range used in the literature", but no citation is given anywhere.
Alternatives considered: Sen1Floods11's grid-based, per-event Otsu on a smoothed VH (not reproduced).
Evidence: analyze.py:272-318; PAPER_REFERENCE.md:62-63; paper §4.6, §6.1
Date: not recorded

# Evaluation

## D-048  All comparisons on the images every method finished; stale or unfinished runs excluded and named
Status: PROPOSED
Area: evaluation
Decision: Tables use the intersection of images all methods have. Runs whose inputs, label, colour, prompts, thresholds or settings changed, or that stopped short of n, are left out and listed.
Why: Paired comparison, no silent mixing.
Alternatives considered: none recorded
Evidence: analyze.py:46-75, 126-129; data.py:197-211; README.md:73-78; paper §5.2
Date: not recorded

## D-049  Paired tests against zero-shot, own start and vote; flood-cluster bootstrap
Status: PROPOSED
Area: evaluation
Decision: Each method is compared per image against the zero-shot mean, the loop's own start (call 1) and the vote. Each comparison gets a 95% percentile bootstrap with 10,000 draws and seed 0, resampling whole floods with replacement (31 floods over the 60 images; GEOID-Flood floods = Copernicus activation). A two-sided sign test per image is a secondary check. No multiplicity correction is applied, and every comparison is reported.
Why: Images of one flood are not independent.
Alternatives considered: Resampling images (the pilot may have done this, unverified; paper §6.3 CHECK).
Evidence: analyze.py:160-176, 196-230; data.py:64-68; README.md:89; paper §5.2
Date: not recorded

## D-050  Results picked with the label get no interval or test
Status: PROPOSED
Area: evaluation
Decision: The oracle crop-and-paste method's result (best step) and every "best step" are shown as numbers only. The oracle critic (M5) and the oracle generator (M8) use the label as input but are not picked with it, so M5 vs zero-shot is tested.
Why: Ceilings, not estimates.
Alternatives considered: none recorded
Evidence: analyze.py:178-193, 207, 220; README.md:92-93; paper §5.3
Date: not recorded

## D-051  Failed-call sensitivity check at 50%, fixed before any run
Status: PROPOSED
Area: evaluation
Decision: The main test keeps all images. Failed calls are printed next to it. Each test is repeated without the images where >= 50% of loop steps had a failed call.
Why: Dropping images biases towards easy ones. The cutoff was fixed in advance so it cannot be tuned.
Alternatives considered: Dropping failed images from the main test.
Evidence: analyze.py:183-186, 221-226; README.md:94; paper §5.2; memory method-decisions-2026-11-12 item 2
Date: 2026-11-12 (analyze.py:183)

## D-052  Threshold sensitivity on zero-shot and oracle generator only; not used to pick
Status: PROPOSED
Area: evaluation
Decision: Re-read masks at hue 15/20/25/30/35 (channel 10) and channel 5/15 (hue 25), one threshold moved at a time. Only call methods are re-read.
Why: In loops the critic saw masks at 25/10, so re-thresholding them is not counterfactual. The data is the test set, so the table is not used to choose thresholds.
Alternatives considered: none recorded
Evidence: analyze.py:233-269; README.md:95; paper §5.4
Date: not recorded

## D-053  Pilot numbers are kept only as a marked, older-setup block
Status: PROPOSED
Area: evaluation
Decision: Pilot results (VV, MMFlood, agreement-selected images, plus a 21-image holdout) appear only in paper §6.3 and Appendix B, marked as an older setup to be replaced. None appear in the abstract.
Why: They are real, traceable results that motivated the protocol but are not comparable.
Alternatives considered: Removing them; mixing them with the final results.
Evidence: paper §6.3, Appendix B; memory method-decisions-2026-11-12 item 3. But see X-12: pilot numbers also appear in §7 and §8
Date: 2026-11-12 (memory)

## D-054  Run provenance recorded per run and per step
Status: PROPOSED
Area: evaluation
Decision: run.json stores fingerprints of the input, label, paint colour and prompts; the model; the mask thresholds; only the settings that can change that run; n; the start picture or votes; and library versions (recorded, not compared). scores.csv stores the API-reported model version and `reply` (format, mode and size of the returned picture) per step.
Why: Reproducibility, and to see JPEG replies that would blur the painted edges.
Alternatives considered: Recording all settings in every run (it made unrelated runs stale).
Evidence: data.py:153-168, 172-181, 217-257; README.md:74; paper §4.7; memory method-decisions-2026-11-12 item 5
Date: `reply` column 2026-11-13 (memory)

## D-055  Free test before any paid run
Status: PROPOSED
Area: evaluation
Decision: `selftest.py` runs every method on both bands with a fake model. The fake fails on purpose: no picture, re-framed or shifted pictures, several box formats, unreadable answers. It must pass before money is spent. `run.py --provider fake` is the end-to-end check.
Why: No API money on untested code.
Alternatives considered: none recorded
Evidence: selftest.py:1-3; llm.py:5-7, 166-199; README.md:14; memory code-style-and-paper
Date: not recorded

---

# Disagreements
Places where memory, code and notes do not say the same thing. "Checked" means I recomputed it on 2026-11-13 with `.venv/bin/python`, read-only.

| # | Topic | What each source says | Which is right |
|---|---|---|---|
| X-01 | Zero-shot prompt | **Code** methods.py:56-57: "This is a SAR (radar) satellite image. Water appears dark and smooth. Highlight any water with a blue overlay. Return the image at the same size." **Paper** Appendix A: "This is a satellite radar (SAR) image. Highlight any water with a blue overlay." | Code is what runs. The paper's Appendix A is out of date |
| X-02 | Where `optical_prompt` lives | **Paper** Appendix A: "run.py optical_prompt". **Paper** §4.7 and **code**: methods.py:25 | Code. The paper contradicts itself |
| X-03 | Number of selftest checks | **Memory** (method-decisions): 80. **Paper** §4.7: 96. **README.md:14, 62** and **CONTENTS.md:19**: 103. **Checked**: `selftest.py` printed "all 113 checks passed" (selftest.py was edited again during the session) | 113 now. All three notes are stale |
| X-04 | S1S2-Water dry SAR images | **README.md:90** and **data_selection/README.md:14**: 7 (3 none, 4 with 10-27 water pixels). **Paper** §3.4: 8 (3 none, 5 with 10-153). **Checked**: 8, pixel counts 0, 0, 0, 10, 16, 18, 27, 153 | Paper. Both READMEs are stale |
| X-05 | S1 vs S2 label agreement, S1S2-Water | **README.md:82**: "only 0.29 and 0.39 on two tiles". **Paper** §3.2: mean 0.929, minimum 0.385, 1 tile below 0.5. **Checked**: mean 0.929, min 0.385 (s1s2_80_y10240_x1024), 1 tile below 0.5, next lowest 0.727 | Paper. README is stale |
| X-06 | Median water dB per dataset | **datasets_processing/README.md:29** and **PAPER_REFERENCE.md:72**: -34.5 / -25.4 / -26.1 ("test set"). **Paper** §3.3: -34.4 / -25.3 / -25.9 ("test pools", from paper/numbers/dataset_facts.json) | Not checked. May be two different pixel sets; the paper's source file is not in the repo (X-07) |
| X-07 | Where the paper's numbers come from | **Paper** header: "built from paper/drafts/ by paper/build_html.py", and many [src] tags point to paper/numbers/*.json/txt. **Repo**: no paper/ folder. **Memory** (code-style-and-paper): no local copy, by your choice | Those [src] tags cannot be checked from the repo. Needs a decision: keep the numbers files somewhere, or re-derive the numbers |
| X-08 | Main score | **PAPER_REFERENCE.md:61**: "Our score is mean IoU per image, like Sen1Floods11". **README.md:84**, **paper** §5.1 and **code** analyze.py:102-150: pooled and wet are the numbers to read | Code, README and paper agree. PAPER_REFERENCE.md is stale |
| X-09 | Which errors count as "failed model call" | **Memory** (item 4), **README.md:44**, **paper** §4.5: only real model failures; any other error is a bug and crashes the image. **Code** llm.py:123-130: inside `send()`, every exception except ImportError/NameError/SyntaxError becomes `CallFailed`. So a bug in our own message-building code (e.g. a TypeError or KeyError) would be logged as a failed model call | Code is broader than the notes. Read, not tested. Needs your decision |
| X-10 | What happens on a non-model error in a loop | **README.md:53**: "Any other error skips the image (loop methods: the step)". **Code** methods.py:131-135 and run.py:55-57, and **README.md:44**: the whole image fails, not the step | Code. README.md:53 contradicts README.md:44 |
| X-11 | Bands named in the voting-gap memory | **Memory** voting-vs-single-gap: `run.py zero_shot --band all --n 5`, bands VV, VH, VVVH_rgb. **Code** data.py:37 and run.py:67: bands VH and optical_rgb only, no `all` | Code. The memory is from the pilot setup; the commands in it would fail |
| X-12 | Where pilot numbers appear | **Memory** item 3: "kept only in the paper's pilot block (6.3 + Appendix B)". **Paper**: pilot numbers also in §7 (Spearman +0.65, IoU 0.254 at 0-3% water, 20 of 81 images), §8.1 ("If the pilot pattern holds") and §8.2 ("oracle generator stayed near 0.8") | They appear outside the pilot block. Each is labelled "pilot" but this breaks the stated rule. Needs your decision |
| X-13 | Box outside the image | **Paper** §4.5: "a box outside the image" is refused. **Code** methods.py:357: 2 px slack, then clipped | Minor. The paper should say "more than 2 px outside" |
| X-14 | Registration blank-shift rule | **Code** masks.py:44-51 and **README.md:85**: no shift is measured when < 10% of the picture is unpainted. **Paper** §4.3: not mentioned | Gap in the paper, not a conflict |
| X-15 | Paper says no decisions log exists | **Paper** §4 intro: "no decisions log exists"; §4.2: "[CHECK: no decisions-log entry]" for magenta | Out of date once these entries are approved (D-022 covers magenta) |
| X-16 | Fixed dB baseline thresholds | **Code** analyze.py:274: "from the range used in the literature". **Notes and paper**: no citation | Unsourced. Needs a citation or a different justification |

---

# Added 2026-11-13 afternoon (changes made in the code after the 11:24 snapshot above)
Each entry is PROPOSED. Each one was tested with `.venv/bin/python selftest.py` (130 checks pass) and, where it says so, by putting the old code back and seeing the new check fail ("mutation test").

## D-056  `--redo` remakes only runs that are stale or of another `--n`
Status: PROPOSED
Area: evaluation
Decision: `run.py --redo` remakes a run only when `data.status` reports it stale or made with another `--n`. A finished, up-to-date run is never remade; a stopped `--redo` command is repeated and goes on where it stopped. Images left alone (stale, another n) make `run.py` exit with status 1.
Why: The verifier found that repeating a `--redo` command re-paid for finished images and could never finish (57 paid-equivalent calls instead of 15 on 3 images). A finished, valid run has no reason to be paid for twice.
Alternatives considered: Only changing the message to "run again without --redo" (leaves the waste).
Evidence: run.py:22-60; selftest.py checks "--redo leaves a finished, up-to-date run alone", "repeating a stopped --redo command goes on"; mutation test; all 8 methods on 60 fake images: 0 of 60 remade by a repeated --redo
Date: 2026-11-13

## D-057  Box reader additions (extends D-037)
Status: PROPOSED
Area: methods
Decision:
- The box is the last box word followed by at least 4 numbers ("this box covers 3 ponds" is prose). If it cannot be read, the reply is refused; it is never swapped for an earlier (draft) box.
- `px` after a number is accepted ("x1=10px").
- An ImageSize is also read in the forms `width: N px, height: N px` and `W=N, H=N`; a size other than the image's is refused.
- A number with a thousands comma (`1,000`), or numbers with no space after a comma (`(100,200)`, which cannot be told apart from it), in the box text is refused. In the Region sentence it does not matter.
Why: Verifier findings D and L: an unreadable final box fell back to a draft box and was paired with the final action; `x1=1,000` was read as 1; two ImageSize forms let 0..1000 boxes through.
Alternatives considered: Reading `1,000` as one thousand (cannot be told from a compact pair).
Evidence: methods.py (THOUSANDS, IMAGE_SIZE, read_box, parse_critique); selftest.py box checks; mutation test for the fallback
Date: 2026-11-13

## D-058  Claude outline answers: stricter checks
Status: PROPOSED
Area: methods
Decision: An outline answer is a failed call if a coordinate is true/false, if `holes` is given but is not a list (`{}`), or if every polygon coordinate is between -1 and 1 (fractions of the picture, not the pixels asked for). Numbers written as text ("1") are still read (earlier decision, selftest.py outline check).
Why: Verifier finding M: these produced a wrong mask that was scored instead of counted as a failed call.
Alternatives considered: Refusing numbers written as text too (tried for a few minutes on 2026-11-13; it broke the existing check and was reverted to the earlier decision).
Evidence: llm.py paint_with_outlines; selftest.py outline checks
Date: 2026-11-13

## D-059  Only provider errors become failed calls (resolves X-09)
Status: PROPOSED
Area: methods
Decision: In `llm.send`, only these exceptions become `CallFailed`: google.genai.errors.APIError, langchain_google_genai GoogleGenerativeAIError, langchain_core ModelError, openai.OpenAIError, anthropic.AnthropicError, httpx.HTTPError. Any other exception (TypeError, AttributeError, ...) crashes the image as a bug in our code.
Why: X-09 / verifier item 8: the broad `except Exception` would log our own bugs as model failures. The classes are the base classes in the installed versions (checked with `issubclass` on google-genai 2.33.0, langchain-google-genai 4.4.2, langchain-core 1.7.0, openai 3.40.0, anthropic 2.3.0).
Alternatives considered: Keep the broad catch and log full tracebacks (verifier's second option).
Evidence: llm.py provider_errors, send; selftest.py checks for TypeError, AttributeError (crash) and httpx.ConnectError (failed call); mutation test
Date: 2026-11-13
Risk: a provider error of a class not in this list would crash the image instead of being retried. Not seen; only real calls can show it.

## D-060  Voting counts exactly zero-shot's n, and records it (changes D-030)
Status: PROPOSED
Area: methods
Decision: Voting needs the zero-shot run to be up to date, made with the same `--n` as the voting command, with all n calls present, and n >= 3. run.json of the voting run records n; the summary shows it.
Why: Verifier item 9: voting accepted any zero-shot run with >= 3 calls, and the vote count appeared only in a note.
Evidence: methods.py voting; analyze.py Result; selftest.py voting checks
Date: 2026-11-13

## D-061  A run.json without n is stale (older code), everywhere
Status: PROPOSED
Area: evaluation
Decision: `data.check` calls a run.json without `n` stale, so status, resume and analysis treat it the same way. The two special branches for such runs were removed.
Why: Verifier item 7. Every run made by the current code records n; runs/ is empty, so nothing is affected.
Evidence: data.py check, status; analyze.py unfinished; selftest.py "a run.json without n (older code) is stale"
Date: 2026-11-13

## D-062  Analysis: fake runs left out, left-out images named, threshold sweep built around the default
Status: PROPOSED
Area: evaluation
Decision: Without `--model`, analysis leaves out `runs/fake`. The summary names every image left out of a comparison, also those no method has. The threshold sweep is built around the thresholds in use (same 7 settings as before) and stops if the default is missing; its check prints "x of N saved scores differ".
Why: Verifier items O, K, 10, 11.
Evidence: analyze.py models_and_bands, summary, SETTINGS, thresholds; selftest.py checks; mutation tests for 10 and 11
Date: 2026-11-13

## D-063  Data and environment checks
Status: PROPOSED
Area: data
Decision: The six S1S2-Water zips match the md5 sums Zenodo publishes for record 11278238 (all six checked 2026-11-13); download_datasets.sh now checks them before unzipping. `requirements-lock.txt` pins every package in `.venv` (pip freeze). ChatGPT is asked for PNG (`output_format`); Gemini cannot be asked (google-genai 2.33.0 says `output_mime_type` is Vertex AI only), so its format is only recorded (`reply`).
Evidence: datasets_download/download_datasets.sh; requirements-lock.txt; llm.py chat_model
Date: 2026-11-13

## Disagreements: status at 2026-11-13 afternoon (the table above is left as written)
| # | Now |
|---|---|
| X-03 | selftest.py prints "all 130 checks passed". README.md:14, 62 and CONTENTS.md:19 say 130 |
| X-04 | Re-checked: 8 dry S1S2-Water SAR images, water pixels 0, 0, 0, 10, 16, 18, 27, 153. README.md:90 and data_selection/README.md:14 still say 7: stale |
| X-05 | Both numbers are right, under different rules. Over the 20 tiles with the 3 tiles that have no water in either label counted as IoU 1.0: 0.929. Over the 17 tiles with water: 0.916 (median 0.973, min 0.385 on a tile with 10 S1 water pixels). The "0.29 tile" in the old README could not be reproduced on the 20 tiles or on all 120. README.md:82 and the paper artifact now give 0.916 with the rule |
| X-09 | Resolved by D-059 |
| X-10 | README.md:53 was corrected 2026-11-13 to match README.md:44 |
| X-14 | The paper artifact (version 15) now describes the 10% rule |

## D-064  SAR mask reader: count any clearly bluer pixel; cutoff set on 10 non-test pictures (proposed change to D-041)
Status: APPROVED (by the user in chat, 2026-11-13 ("yes" to the reader change with cutoff 10))
Area: metrics
Decision: For the SAR (gray) pictures, a pixel is water if the reply is at least `cutoff` bluer than the input (blue minus the mean of red and green, reply minus input). The second rule of D-041 (each of the colour's channels must rise by >= 10) is dropped for SAR. The cutoff comes from `calibrate_reader.py`: one zero-shot call on each of 10 pictures that are not among the 60 (test split, >= 95% valid, seed 2027, 4/3/3); noise = 99.9th percentile of "bluer" on pixels more than 10 px from any pixel bluer by >= 40; cutoff = noise rounded up to a multiple of 5, at least 10. The optical (magenta) reader is studied the same way later.
Why: The pilot (3 test images x 5 calls, 2026-11-13) showed Gemini paints by darkening red and green, leaving blue about the same: e.g. gray 211 -> (114, 153, 210). The channel rule rejects that paint; on one GEOID-Flood reply the reader found 76 of about 5,000 painted pixels. Every reply was JPEG RGB 1024x1024 with 0.0 px shift. The rule and cutoff are set without test pictures or scores, so they are not tuned on the test set.
Alternatives considered: Ask for one exact colour (prompt change, costs calls, old replies cannot be re-read); ask for a black-and-white mask (changes the method); keep D-041 (misses dark paint).
Evidence: runs/gemini-nano-banana-2.1/zero_shot/ (15 pilot replies); calibrate_reader.py (tested with the fake model)
Date: 2026-11-13

## D-065  Crop-and-paste extends R²Seg's crop step
Status: PROPOSED (confirmed by the user in chat, 2026-11-13)
Area: methods
Decision: The paper describes crop-and-paste as an extension of R²Seg's crop step (Shen et al., CVPR 2026, arXiv:2511.12691: crop regions, segment each on its own, paste back): here a critic picks the region and the paste can only add or only remove water. Replaces the earlier claim "originally a training method for object detection in geospatial data", which no paper supported.
Evidence: paper draft §2.4 and abstract; reference [31] (full text checked 2026-11-12, Sec. 3.2)
Date: 2026-11-13

## D-064 update (2026-11-13): calibration result and a revised calibration rule
Status: APPROVED (by the user in chat, 2026-11-13, with D-064: cutoff 10)
- First measurement (10 non-test replies, all JPEG RGB 1024x1024): noise 36.0 -> cutoff 40. This defeated the purpose: "certain paint" was also 40, so faint paint never reached it. Two replies (s1s2_57_y9216_x8704, geoid_EMSR861-15-35_y512_x512) were painted in a faint blue (bluer 15-38); those pixels lay in solid clumps (90% and 99% with >= 5 of 9 neighbours also >= 15), i.e. paint, not noise, but the rule counted them as unpainted.
- In the other 8 replies the 99.9th percentile of "bluer" on unpainted pixels is 3-6.
- Revised rule (decided on the calibration pictures only; no test picture or score was looked at): certain paint = bluer >= 15. Result: noise 5.0 -> cutoff 10. With 10 or 20 instead of 15 the cutoff is also 10, so it does not hinge on that choice.
- Proposed SAR reader: water = bluer >= 10. Visual check on geoid_EMSR861-15-35_y512_x512: >= 10 reads the painted shapes; >= 40 reads almost nothing.
Evidence: runs_calibration/gemini-nano-banana-2.1/result.json; calibrate_reader.py (revision note at the top)

## D-064 implemented (2026-11-13, approved by the user in chat: "yes")
- masks.THRESHOLDS = {"blue": (10, None), "magenta": (25, 10)}: SAR reads water as bluer by >= 10, no channel rule; optical unchanged.
- run.json records the thresholds of the run's paint colour, so old SAR runs are stale. `run.py zero_shot --reread` (data.reread) reads saved zero_shot / oracle_generator pictures again with the reader in use, no calls; refused for loop methods and for runs stale for any other reason.
- Selftest: Gemini-style paint fitted to the calibration replies (a blend of the gray with a fixed blue: 211 -> (114, 153, 210); 60 -> (48, 71, 101); faint, ~24 bluer), JPEG quality 75: >= 95% found, <= 0.1% false. The old reader finds 13.8% (mutation test).
- Side effect found by the selftest: with the more sensitive reader, a blurred 66%-water tile (Pakistan_849790) moved by 6 px read a 155 px shift. Fix: masks.MAX_SHIFT = 32, the shift search stays within +-32 px (a bigger change of frame is refused as re-framed). 0 of 540 test cases off by more than 2 px; mutation test brings the 155 px back.
- Pilot (15 replies) read again, no calls. IoU per call before -> after: GEOID EMSR870-10-7 0.132/0.075/0.126/0.047/0.003 -> 0.126/0.126/0.124/0.103/0.147; S1S2 s1s2_77 0.713/0.703/0.705/0.694/0.704 -> 0.721/0.716/0.539/0.719/0.721; Sen1Floods11 Mekong 0.022/0.013/0.038/0.003/0.037 -> 0.008/0.010/0.018/0.009/0.010. Checked by eye: the new masks follow the paint (dark river now read; wrongly painted roads now counted).
- 136 selftest checks pass.


## Corrections and follow-ups, 2026-11-13 (after the fifth verifier pass)
Status: PROPOSED
- Correction to D-064 "Why": dropping the channel rule was prompted by Gemini's replies on the 3 pilot test pictures (looked at as pictures; no labels or scores were used). Only the cutoff value (10) was set without any test picture. The earlier wording "set without test pictures" applied to the cutoff alone.
- Superseded by D-064 for SAR: D-041 (two thresholds 25 / 10) now applies to optical (magenta) only. D-052: the threshold sweep is per paint colour (analyze.settings): SAR bluer 5/10/15/20/25 with no channel rule; optical as before. X-03: selftest now prints "all 138 checks passed".
- D-045 changed (registration): pixels that are black in either picture are left out (no texture: no data, below the gray range, or the empty edge of a moved picture); the search stays within +-32 px (masks.MAX_SHIFT); a peak at the edge is reported as 32 = "32 or more". Why: the verifier showed shifts > 32 px read as 11-44 px; testing found 11 of 900 cases (shifts 0-21 px) off by > 2 px when black pixels were kept, 0 of 900 without them. Limit: moved by 85 px, 2 of 56 images read 0. All 28 real replies: 0 px.
- data.reread fixed (verifier bug 1): it checks staleness other than the thresholds without writing, reads and scores every picture first, and writes run.json last, so a stop part way leaves the run stale instead of mixing old and new scores. Selftest reproduces the verifier's case (a missing picture).
- calibrate_reader.py: the seed-2027 draw is now code (draw()) and must reproduce the recorded 10 pictures; result.json records the old rule's count as "read_old_rule" (thresholds 25 / 10) instead of "read_now", so re-measuring cannot overwrite it. Re-measured: noise 5.0, cutoff 10, old-rule counts identical to the first run.
- Runs not started by Claude: zero_shot on India_1018327_S1Hand, USA_504150_S1Hand, Paraguay_913449_S1Hand (2026-11-13 12:30-12:33, new reader). Paraguay has 3 of 5 calls; running the same command again makes the other 2. Shifts of all 6 saved zero-shot runs recomputed with the new registration (no calls): all 0.0.

## D-066  The model's pictures are used as they come back: no post-processing except a resize that is printed
Status: DIRECTED by the user in chat (2026-11-15): "look for anywhere that we are doing post-processing of the outputs of the model for any purpose other than just stitching back together the combined image from any tiles exactly as they are provided. IFF resizing of them is required, do ONLY that, and surface textually in the program output that it is being done"
Area: methods, scoring
Decision:
- Removed the shift estimate (masks.misalignment, the shift_px column, the analysis column). Supersedes the shift parts of D-064 implemented and of the 2026-11-13 corrections. Re-reading a saved run drops its old shift_px column.
- Removed the refusal of replies of another shape (llm.MAX_ASPECT_CHANGE). A reply of another size or shape is resized to the input's size and the run's output prints "the model's picture is WxH, resized to WxH". A reply of the input's size is used exactly as sent. The mask reader no longer resizes on its own; it refuses pictures of another size.
- The critics and self_refine see the generator's last picture as it came back, not its mask redrawn in our colour (masks.mask_overlay removed). Supersedes the "critic judges exactly what is scored" choice.
- Crop and paste: the model's painted tile, resized to the crop's size (printed), is pasted into the current picture as it came back, over the whole crop square. Removed: reading a mask from the tile, pasting only the box plus margin, and the ADD-only-adds / REMOVE-only-removes rule (D-065's "the paste can only add or only remove water" no longer holds). The critic's action is recorded but no longer changes what is pasted. The oracle version's rollback to its best picture is kept (it is the method, not a change to a picture).
- All prompts moved to prompts.py, one global per prompt with a comment on where it is used. Text unchanged: all 49 prompt fingerprints identical before and after.
Kept, and why: converting a reply to RGB (reads its colours; the mode is recorded in scores.csv); the mask reader (turning paint into water/not water is the measurement); Claude's outlines filled in as polygons (its only form of answer; Claude is not used so far); the input-side resizes (shrinking inputs over 1536 px, printed, never happens on the 512 px test images; crops enlarged to 512 before sending).
Effect on saved runs: the 6 Gemini zero-shot runs count as stale ("settings changed": max_aspect_change is no longer a setting). None of their replies was refused for shape (no failures.csv), so their pictures and scores are what the new code makes. Their saved pictures are the resized 512 px ones: the 1024 px replies were not kept.
Evidence: selftest.py, 140 checks pass; the new checks fail when the old behaviour is put back (critic shown a redrawn mask, action-gated paste, silent resize)
Date: 2026-11-15

## D-067  Type hints on every function, checked with mypy --strict
Status: DIRECTED by the user in chat (2026-11-15): "This codebase is missing type hints and it makes it horrible to read. I want type hints, and I want them checked with a linter." The user chose mypy and strict checking when asked.
Area: code quality
Decision: Every function in the project has type hints. `.venv/bin/python -m mypy` (settings in mypy.ini) checks all 16 Python files with --strict; it passes. mypy 2.4.1 is a new dependency, kept in requirements-dev.txt so that requirements.txt (what the runs were made with) is unchanged. Packages without hints (tifffile, dotenv, the LangChain provider packages' own internals) are not errors.
Changes that were more than adding hints (behaviour the same, checked by selftest.py: 140 checks, unchanged):
- Pillow's resize settings are written Image.Resampling.X (the same values as Image.X, which the checker does not see)
- data.py takes the outline note from prompts.py, not through llm.py. selftest.py now changes it there, so the check "another model's runs are not stale" can fail
- data.Run no longer keeps a reference to the llm module (self.llm); it imports it where it is used
- measured() refuses being given neither a picture nor a mask. The Claude outline reader raises ValueError("no JSON in the answer") instead of an AttributeError (the failed call's message changes). The converters raise a ValueError with the file name where a name did not match
- common_structure.run_graph: the number of tries is the constant GRAPH_TRIES (it was an unused keyword)
- Pairs returned by methods.tried() (result, error) are narrowed with an assert where the result is used
- Two lines in the converters carry a type: ignore (the SNAP graph values passed as ** cannot be told apart from convert's own options)
Not re-run: the converters (they need SNAP and the raw datasets); only type-checked and imported.
Evidence: mypy: 726 errors before, 0 after. Three planted mistakes (a wrong argument type, a function without hints, a mask of the wrong kind) each fail the check
Date: 2026-11-15

## D-068  A second model, Nano Banana 2 Lite, run as a separate full set; one mask reader per model
Status: DIRECTED by the user in chat (2026-11-15): "I want to have support for both nano banana 2.1 and nano banana 2 lite". Chosen when asked: separate runs per model (not mixed generator/critic roles), and the reader calibrated on Lite before any Lite score is reported (10 calls, about $0.35)
Area: models, scoring
Decision:
- Model ids (Google's model pages, read 2026-11-15; not yet called): Nano Banana 2.1 = gemini-nano-banana-2.1 (the default); Nano Banana 2 Lite = gemini-3.1-flash-lite-image. Both are stable, paid tier only. Select with run.py --model; results go to runs/<model>/ and the analysis already handles several models. D-027 (one model is both critic and generator) holds within each model's own run.
- masks.THRESHOLDS is now per model, then per paint colour. A model with no entry is refused (masks.thresholds_for, checked in run.py before any call and again when a run starts), so Lite is never scored with 2.1's cutoff. The entry is added by hand after calibrate_reader.py --model <name>. The fake model has an entry equal to 2.1's. Magenta (optical) is still set by hand and not calibrated for any model.
- extract_water_mask takes the colour and thresholds as required arguments (no default reader). data.made_with records the model's thresholds, so a change makes only that model's runs stale. The 2.1 values are unchanged ((10, None) blue, (25, 10) magenta).
Known differences, from Google's pages (not tested): Lite outputs 1K (1024 px) only and is "not optimized for multiple reference inputs or multi-turn sequential editing" (the oracle generator, self-refine and the critics send 2 or 3 images, so expect Lite to do worse there; report it as a result); output limit 4,096 tokens (2.1: 32,768). The price of a 1K image is the same on both ($0.0336, $0.0168 in batch); Lite is cheaper only on text.
Cost levers looked at: the Batch API is 50% of the price for both models (turnaround up to 24 h, expires after 48 h). Fits only zero_shot and oracle_generator (independent calls). Not confirmed by the docs for these two models: batch support, image input in a batch request, the model version in each result, whether failed requests are billed, LangChain support. Not built; a 2-request smoke test per model comes first.
Evidence: selftest.py 144 checks pass (4 new: no reader for an uncalibrated model, 2.1's cutoff unchanged, the run and run.py refuse before any call; both fail when the protection is removed); mypy --strict clean
Date: 2026-11-15

## D-068 update (2026-11-15): Lite calibrated, reader added
Status: DIRECTED by the user in chat (the 10 calls were approved)
Result: calibrate_reader.py --model gemini-3.1-flash-lite-image, 10 calls on the same 10 non-test pictures and the same rule as for 2.1 (noise = 99.9th percentile of "bluer" on unpainted pixels, cutoff = noise rounded up to a multiple of 5, at least 10). All 10 replies came back (JPEG, RGB, 1024 x 1024, like 2.1). Noise 9.0 (2.1: 5.0), cutoff 10 (2.1: 10). The same cutoff with a thinner margin: JPEG colour noise on Lite is higher, so expect a few stray pixels read as water on Lite (about 0.1% of unpainted pixels are above 9).
The old rule (25, 10) reads 22 to 153,435 pixels where paint is certain on 11,000 to 258,000 (it misses most of Lite's paint, as it did for 2.1), the cutoff 10 reads 3 to 15% more than the certain paint (the edges). Checked by eye on 3 pictures: the masks follow the paint.
Added to masks.THRESHOLDS: gemini-3.1-flash-lite-image blue (10, None), magenta (25, 10) (magenta not calibrated, as for 2.1). selftest.py checks each model's blue cutoff against its runs_calibration/<model>/result.json.
Cost: 10 calls, about $0.34 (price per image from Google's pages, not from a bill: check the bill).
Evidence: runs_calibration/gemini-3.1-flash-lite-image/result.json; selftest.py 145 checks

## D-069  Generator prompts describe what the image is, not what water looks like in it
Status: DIRECTED by the user in chat (2026-11-15): "tweak the generator prompts to not include direct hints as to the appearance of things in the images. Describe what the image is, but don't contextualize things to look for in them (like what water looks like or such)". Changes the wording of D-023 (the zero-shot prompt, still not approved) and of the "same water hint in every painting prompt" rule
Area: prompts
Decision: The sentence "Water appears dark and smooth." is removed from the zero-shot, generator (after the critic), fix (oracle critic) and crop prompts, and "water looks dark and smooth" from the self-refine prompt, which now says "(radar backscatter)". The oracle generator prompt had no such hint. What stays: what the picture is (a SAR (radar) satellite image, a crop of one), the colour to paint, and "Return the image at the same size." The optical versions are made the same way (prompts.optical_swaps): they name the picture ("optical (Sentinel-2, false-colour SWIR-NIR-red) satellite image") and say nothing on what water looks like. selftest.py checks that no generator prompt (radar or optical) contains words for what water or land looks like (dark, bright, smooth, looks, appears, ...).
Not changed: the critic prompts (critic, oracle critic, box critic) still say "water looks dark and smooth" and tell the critic to look for dark areas missed and bright areas marked. Only the generators were asked about. Also unchanged: the unused ALL_GENERATORS_FINAL_INSTRUCTION in prompts.py, which is not sent by any method.
Effect on saved runs: the prompt fingerprints of zero_shot, self_refine, both critic loops and both crop-and-paste methods changed, so the 6 saved 2.1 zero-shot runs (the pilot and the 3 the user started) are stale by prompt, and the 15 pilot replies are old-prompt pilot data, not results. oracle_generator and voting fingerprints are unchanged.
Open: the reader calibration (D-064, D-068) used replies to the OLD zero-shot prompt. A prompt without the hint may change how a model paints (colour, strength), so the cutoff of 10 (noise 5.0 on 2.1, 9.0 on Lite) was measured on replies that no run will now produce. Calibrate again with the new prompt before the full run: 20 calls, about $0.70. Not done.
Evidence: selftest.py 147 checks pass; the new checks fail when a hint is put back in the zero-shot or crop prompt or in an optical swap
Date: 2026-11-15

## D-070  No image selection by a quality rule we made up, unless explicitly revisited
Status: DIRECTED by the user in chat (2026-11-19): "I want to _ban_ selecting images based on any quality selection that we have come up with unless we _explicitly revisit it", and mirror each dataset's own preprocessing and selection
Area: data
Decision: Which images enter the test pool, and which are drawn from it, follows each dataset's paper and code (docs/dataset_mirroring_spec.md). A selection or exclusion rule of our own (valid share, water share, radar agreement, hand removal, scene exclusion) is not applied unless it has been explicitly revisited and approved. Plain random sampling from the test pool (D-003) is allowed.
Why: Our own rules shape the sample and break comparability with the published scores.
Rules this covers, still in the code until revisited: the >= 95% valid rule (D-004, APPROVED 2026-11-13, now in conflict with this entry); the >= 95% SAR rule and 8 tiles per scene for S1S2-Water, and the exclusion of scene 31 (D-009); the >= 95% rule for GEOID-Flood pieces (D-010). One-per-event-first (D-003) is our sampling design, not a quality rule: open whether it counts.
Alternatives considered: none recorded
Evidence: docs/dataset_mirroring_spec.md §4; data_selection/select_images.py:23, 108; datasets_processing/convert_s1s2_water.py:26, 50-52, 95; datasets_processing/convert_geoid_flood.py:21, 46
Date: 2026-11-19

## D-071  OpenRouter: FLUX.2 Klein paints, DeepSeek writes the critiques
Status: DIRECTED by the user in chat (2026-11-30): use OpenRouter, FLUX.2 Klein instead of Nano Banana, and DeepSeek instead of Gemini for the generator and critics. DeepSeek has no image output, so the roles are split: FLUX.2 Klein is the generator, DeepSeek is the text model (the critics)
Area: methods, models, evaluation
Decision:
- New provider `openrouter`, two models at once: `--model` (image role, default `black-forest-labs/flux.2-klein-4b`) and `--critic-model` (text role, default `deepseek/deepseek-v4.1-flash-1017`). The other providers keep one model for both roles unless `--critic-model` is given.
- Images go to `POST https://openrouter.ai/api/v1/images` with `input_references` (the input picture, or the input and the true mask for the oracle generator), `output_format: png`, `response_format: b64_json` and the allowed `aspect_ratio` closest to the picture. Text goes to `POST https://openrouter.ai/api/v1/chat/completions`, with the pictures as `image_url` data URLs before the prompt. DeepSeek V4.1 Flash accepts image input (checked in OpenRouter's model catalog, 2026-11-30), so the critics see what Gemini saw.
- The key is `OPENROUTER_API_KEY` in `.env`. A missing key is a configuration crash, not a failed model call. HTTP 402 stops the run as out of credits; 429 is waited out with the existing `RATE_WAITS`; every other HTTP error is a failed model call (`CallFailed`).
- One mask reader per image model, as before: FLUX.2 Klein gets no entry in `masks.THRESHOLDS` until `calibrate_reader.py --provider openrouter --model black-forest-labs/flux.2-klein-4b` has measured it, so `run.py` refuses before any call. The magenta (optical) reader remains hand-set, as for every model.
- Run folders: `runs/<generator>/` for zero_shot, voting, self_refine and oracle_generator; `runs/<generator>@<critic>/` for the four methods with a critic, "/" written as "__". `run.json` records both model names, so a second critic reuses the first one's paid zero-shot calls and two critics never overwrite each other. `check` reads both names back from every saved run.
Why: The user wants to compare FLUX.2 Klein with Nano Banana on the same images, and DeepSeek's text model as the critic. Splitting the roles is required because an OpenRouter image model cannot write critiques and DeepSeek cannot paint.
Alternatives considered: one OpenRouter model for both roles (impossible with these two); keeping one model per provider and only adding a provider name (cannot express FLUX + DeepSeek).
Evidence: OpenRouter Images API docs and model catalog (`/api/v1/images/models`, `black-forest-labs/flux.2-klein-4b`: input text+image, up to 4 references, aspect_ratio, output_format png, $0.014/MP); `deepseek/deepseek-v4.1-flash-1017` page (input text+image, chat completions); llm.py `openrouter_*`, `use`, `roles`; data.py `run_label`, `made_with`, `check`; run.py `--critic-model`; calibrate_reader.py; selftest.py OpenRouter checks
Date: 2026-11-30
Open: no full run yet. FLUX.2 Klein is an image editor, not a segmentation model, so how well it preserves the input is the experiment, not an assumption. The 1 MP output is resized to the input's 512 px and the program prints that (D-066).

## D-071 update (2026-11-30): calibration and first live calls
Status: PROPOSED (measured)
- Key added to `.env` (not versioned). 15 calls, $0.18: the 10 calibration pictures, 2 prompt diagnostics, 3 smoke calls.
- Calibration: noise 13.0 -> cutoff 15 (rule unchanged; thin margin, 0.1% of unpainted pixels are above 13). Added `masks.THRESHOLDS["black-forest-labs/flux.2-klein-4b"] = {"blue": (15, None), "magenta": (25, 10)}`; result in `runs_calibration/black-forest-labs__flux.2-klein-4b/result.json`. All 10 replies were PNG RGB 1024x1024, resized to 512.
- Finding: FLUX.2 Klein 4B re-renders and colourises the whole scene instead of painting blue onto the input. On the 10 calibration pictures the cutoff-15 mask covers 13-100% of the image where the labels have 0-45% water (India_747992: mask 99.9%, label 44.8%; dry pictures 13-31% vs 0-0.5%). A stricter "keep the image unchanged" prompt made it worse (85.7% and 100% blue on two pictures), so the common generator prompts stay unchanged. The reader still reads blue; the large masks are the model's over-painting, not a reader failure. FLUX scores are a model result, not a like-for-like overlay.
- Smoke (temp runs folder, deleted): Sen1Floods11/Mekong_45934_S1Hand, n=1. zero_shot IoU 0.001; generator_vs_critic step 0 0.001, step 1 0.001 after a readable, spatial DeepSeek critique. The run folders, `run.json` generator/critic/thresholds and the critique file were all correct.
- Analysis: `--model <generator>@<critic>` reads the critic methods from that folder and the generator-only methods (`zero_shot`, `voting`, `self_refine`, `oracle_generator`) from `<generator>`, so the loops are paired with zero_shot. A generator-only label covered by a critic label is not listed twice.
- Not run: the 60-image set. The calibration cutoff has a thin margin, and FLUX's re-rendering means its masks measure its own colourised water, not an overlay on the input.
Evidence: `runs_calibration/black-forest-labs__flux.2-klein-4b/result.json`; OpenRouter key usage $0.18; selftest 163 checks pass
Date: 2026-11-30

## D-071 first SAR run (2026-12-01): FLUX.2 Klein + DeepSeek critic, 60 images
Status: PROPOSED (measured; budget stopped the last method)
- Completed on all 60 images, 0 failed calls: `zero_shot` (300 calls), `voting` (free), `self_refine` (300), `generator_vs_critic` (300 + DeepSeek text), `generator_vs_critic_with_crop_and_paste` (300 + text; 5 of 300 steps changed nothing, 0 refused).
- Mean IoU / pooled IoU, Sen1Floods11 / S1S2-Water / GEOID-Flood:
  - zero_shot: 0.126/0.213, 0.132/0.267, 0.110/0.111
  - voting: 0.111/0.189, 0.151/0.321, 0.116/0.114. Paired vs zero-shot +0.004 (95% by flood -0.006..+0.015)
  - self_refine: 0.099/0.158, 0.119/0.257, 0.075/0.082. Paired -0.025 (-0.044..-0.007), sign p=0.049: worse
  - generator_vs_critic: 0.117/0.134, 0.156/0.225, 0.096/0.084. Paired +0.000 (-0.018..+0.021)
  - generator_vs_critic_with_crop_and_paste: 0.151/0.211, 0.167/0.242, 0.089/0.090. Paired +0.013 (-0.003..+0.034), sign p=0.272; per dataset +0.024 / +0.035 / -0.021
- The crop-and-paste run is the only method with a positive point estimate on two datasets, but not significant. Per image it clearly repairs whole-image damage: Pakistan_849790 0.516 -> 0.631, India_399883 0.319 -> 0.375, Spain_7387658 0.358 -> 0.423, while the plain critic loop fell to 0.304 / 0.098 / 0.197 on the same images. The pasted 512 px re-rendered crops leave visible square seams (D-066 pastes the whole crop).
- `oracle_generator` stopped at 49 of 60 finished, 2 partial (2 and 3 of 5 calls), 9 not started when the key's $25 weekly cap was hit (HTTP 403). Those runs are saved; it will resume after 2026-12-07 or with a raised cap. No oracle-critic method was run.
- Budget: $25.03 of $25.00, 0 remaining. A 403 with "key limit" is now `OutOfCredits` and stops the run immediately, instead of being retried as a failed call (`llm.openrouter_json`; selftest check).
- Visual check: the masks follow FLUX's blue regions, but FLUX over-paints on dry images (mask 13-31% where the label has <=0.5% water), so mean IoU on dry images stays near 0 and the all-water images dominate the mean. Pooled and wet remain the numbers to read.
Evidence: `runs/black-forest-labs__flux.2-klein-4b/{zero_shot,voting,self_refine}/`, `runs/black-forest-labs__flux.2-klein-4b@deepseek__deepseek-v4.1-flash-1017/{generator_vs_critic,generator_vs_critic_with_crop_and_paste,oracle_generator}/`; `results/summary.csv`; `analyze.py paired`; OpenRouter key usage $25.03; selftest 163 checks pass
Date: 2026-12-01

## D-071 FLUX 3 Image attempt (2026-12-01): blocked by account credits
Status: PROPOSED (attempted, not run)
- Requested: 10 test images (first 4 Sen1Floods11, 3 S1S2-Water, 3 GEOID-Flood), only `generator_vs_critic_with_crop_and_paste`, generator `black-forest-labs/flux-3-image` ("the big one"), critic `google/gemini-4-carbon`, 2 cycles per image to fit the remaining budget.
- Code: the Images payload is now per model. flux-3-image does not accept `output_format` (its `/endpoints` record), so that field is omitted and the reply's actual format is recorded; it accepts `resolution`, set to 768 px ($0.041 per picture, against $0.048 at 1K) and recorded in `run.json` settings. selftest 164 checks pass, mypy clean.
- Calibration: 9 of 10 pictures returned (PNG RGB 768x768, resized to 512), then HTTP 402 "Insufficient credits" with `limit_source: openrouter_credits`. The key cap had been raised to $35 (key remaining $11.90), but the account has $25 of credits and $24.27 used: $0.73 left, and image generation is refused. One retry of the missing picture also got 402. No zero_shot, crop or Gemini Carbon call was made; there are no scores.
- Visual on the 9 replies: FLUX 3 preserves the SAR frame and paints a localized blue overlay (India_79637 mean absolute difference 2.9/255; GEOID river 9.4), unlike FLUX 2 Klein's full re-render. Ghana is a blue-grey wash (26.8). Whether the calibrated reader separates its paint is untested.
- To resume: add account credits at openrouter.ai/settings/credits (raising the key limit does not add credits). `calibrate_reader.py` skips the 9 saved replies, makes the missing call, then the 10-image crop run at n=2 costs about $1.4 at 768 px plus the Gemini Carbon text calls.
Evidence: `runs_calibration/black-forest-labs__flux-3-image/` (9 replies); `/tmp/flux3_calibration_retry.log`; OpenRouter key and credits endpoints, 2026-12-01; selftest 164 checks pass
Date: 2026-12-01

## D-071 FLUX 3 update (2026-12-01): 10-image crop run after credits were added
Status: PROPOSED (measured; small, deliberately limited run)
- Calibration completed 10/10 after credits: one picture needed a retry after a 502. Noise 1.0 -> cutoff 10 at 768 px; `masks.THRESHOLDS["black-forest-labs/flux-3-image"] = {"blue": (10, None), "magenta": (25, 10)}`.
- Run: first 4 Sen1Floods11, 3 S1S2-Water, 3 GEOID-Flood from `selected_test.csv` (deterministic, not picked by score). `zero_shot` n=1 (10 calls) as the crop start; `generator_vs_critic_with_crop_and_paste` n=2 with critic `google/gemini-4-carbon` (20 crop calls + 20 critiques). All 10 finished, 0 failed calls, 0 refused boxes, 0 no-op steps. FLUX 3 at 768 px, crop steps resized to 64-512 px.
- Mean IoU / pooled IoU on these 10 images:
  - best baseline (per dataset, picked on the same 10 = optimistic; overall -22 dB smoothed): 0.360 / 0.807
  - FLUX 3 zero_shot (one call): 0.391 / 0.779
  - FLUX 3 crop (step 2): 0.360 / 0.690; crop minus its own start -0.030
  - FLUX 2 zero_shot on the same 10 (for context): 0.139 / 0.267
- Per dataset, baseline / zero-shot / crop (mean IoU, pooled): Sen1 0.191/0.305, 0.235/0.282, 0.229/0.240; S1S2 0.571/0.987, 0.561/0.983, 0.542/0.858; GEOID 0.359/0.558, 0.428/0.558, 0.355/0.523.
- One call per image for zero-shot and two cycles for crop, on 10 images: descriptive only, no interval or test. The subset is the first N, not random; its all-water S1S2 tiles inflate the mean. Crop reduced IoU on 6 of 10, raised it on 2, flat on 2.
- Spend for this block: about $2.8 (calibration, 30 run images, 21 Gemini Carbon text calls); key remaining $8.95. No other FLUX 3 method was run.
Evidence: `runs/black-forest-labs__flux-3-image/zero_shot/` (10), `runs/black-forest-labs__flux-3-image@google__gemini-4-carbon/generator_vs_critic_with_crop_and_paste/` (10); `runs_calibration/black-forest-labs__flux-3-image/result.json`; selftest 164 checks pass
Date: 2026-12-01

## D-072  Runtime caches and the reread path removed; llm.py is an object library
Status: DIRECTED by the user in chat (2026-12-02): "rip out the caching logic, the 'reread' piece, and convert 'llm' from this lib of free standing functions into an object library"
Area: code quality, evaluation
Decision:
- Runtime caches removed: `data.current_inputs` and `llm.chat_model` no longer use `functools.cache`; fingerprints and provider clients are rebuilt on every use. The two `lru_cache(maxsize=1)` calls in `datasets_processing/export_optical.py` remain: they only avoid re-reading a whole Sentinel-2 scene per tile during conversion.
- The reread path removed: `data.reread`, `run.py --reread` and `reread_all`, and their selftest checks. A saved run whose reader changed is remade with `--redo` instead of re-read.
- `llm.py` is an object library: `LLM(provider, model, critic_model, paint_color, rewrite)` carries the two roles and the call state (`last_model_version`, `last_reply`, `fails_in_a_row`) and has `paint` and `ask`. No module-level mutable provider state. `run.py`, `methods.py`, `data.py`, `calibrate_reader.py` and `selftest.py` create and pass the object; pure helpers (`retrying`, `openrouter_json`, `model_folder`) stay module-level. `data.run_label` and `run_dir` take explicit generator/critic names; `check` and `status` take the run label.
- Live check of the object path (2026-12-02): `LLM("openrouter", "black-forest-labs/flux-3-image-klein")` with the default critic `deepseek/deepseek-v4.1-flash-1017`, on Sen1Floods11/Mekong_45934_S1Hand. Calibration 10/10 (noise 5.0 -> cutoff 10; JPEG RGB 1024x1024 replies, resized to 512), added to `masks.THRESHOLDS`. zero_shot n=1 IoU 0.004; generator_vs_critic step 1 0.014 after a DeepSeek critique; crop_and_paste step 1 0.004. run.json records generator, critic and thresholds `[10, None]`.
- Verification: selftest 160 checks pass; mypy --strict clean.
Evidence: commits `1efe45bb` (caches), `3be263d28f` (reread), `90f9e268` (LLM object); `runs_calibration/black-forest-labs__flux-3-image-klein/result.json`; live runs under `runs/black-forest-labs__flux-3-image-klein/` and `...@deepseek__deepseek-v4.1-flash-1017/`
Date: 2026-12-02
