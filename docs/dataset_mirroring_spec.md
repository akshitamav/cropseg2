# How each dataset's authors preprocessed and selected their images

Written 2026-11-19 so that our pipeline can mirror each paper. For each dataset, from its paper **and** its official code:
1. what was done before release (already in the files we download),
2. what the authors' code does after loading,
3. how the test images were chosen,
4. how they were scored,
5. what we do now and what mirroring would change.

The rule behind this document (decisions log D-070): **no image is selected or dropped by a quality rule we made up, unless we explicitly revisit it.** Plain random sampling from a test set is not a quality rule (D-003, approved).

Sources were read on 2026-11-19 unless marked:
- **Code** was cloned read-only into the scratchpad. Line numbers below refer to these commits:
  - [cloudtostreet/Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) @ b9e460d (2021-04-09)
  - [MWieland/s1s2_water](https://github.com/MWieland/s1s2_water) @ 4494bd0 (2024-05-24)
  - [links-ads/geoid-flood](https://github.com/links-ads/geoid-flood) @ 1a97884 (2026-10-29)
- **Papers**:
  - Sen1Floods11: local PDF (`~/Downloads/sen1floods11.pdf`)
  - S1S2-Water: the authors' accepted version on [DLR eLib](https://elib.dlr.de/199251/)
  - GEOID-Flood: [arXiv HTML v1](https://arxiv.org/html/2608.02315)
- **Local data checks** were read-only, with `.venv/bin/python`

Every claim is tagged:
- **[paper §]**: quoted or closely paraphrased from the paper
- **[code file:line]**: read in the authors' code
- **[checked]**: counted on our local copy of the data
- **[not stated]**: neither the paper nor the code says it

---

## 1. Sen1Floods11 (Bonafilia et al., CVPRW 2020)

### 1.1 Done before release (baked into the files)
- **Events:** 11 flood events from the Dartmouth Flood Observatory. An event needed Sentinel-1 coverage and Sentinel-2 imagery "on the same day or within 2 days". Cambodia and Spain were added after a news search, for more geographic spread [paper §2.2].
- **Imagery:**
  - Google Earth Engine filtered the imagery by the DFO start and end dates. S1 and S2 were stacked over the intersection of their scenes and sampled to 10 m [paper §2.2, "Preprocessing"].
  - S1 is IW GRD in dB, with the GEE standard processing [code README.md, S1 row, which links to the GEE Sentinel-1 page]. That processing is thermal noise removal, radiometric calibration, terrain correction and conversion to dB (GEE catalog, not re-read today). There is no speckle filter in the released chips [not stated anywhere as applied].
  - S2 is L1C top-of-atmosphere reflectance × 10000, all 13 bands, with no QA mask [code README.md, S2 row].
- **Chip selection, all done by the authors before release:**
  - "a smaller subset of the imagery was selected by remote sensing analysts in order to sample regions predominantly affected by flooding" [paper §2.2, "Chip Creation and Sampling"].
  - The subsets were cut into non-overlapping 512 × 512 chips, and "Chips with majority cloud cover were removed" [same].
  - The 446 hand-labelled chips are "a stratified sample": 75% (336) with more than 0.02 km² of water in the S2 classification, 25% (112) with 0.02 km² or less [same].
- **Labels:**
  - Analysts started from the S2 water classification (NDVI 0.2 and MNDWI 0.3 thresholds, clouds masked by blue < 0.2, cloud shadows projected). They added and removed water, and marked areas they could not identify confidently as "no data" [paper §2.2, "Hand Labeling"].
  - Values are 1 water, 0 not water, −1 no data [code README.md, QC row].
- **Split:**
  - Bolivia is held out as a separate test event.
  - The other hand-labelled chips are split 60/20/20 at random, at chip level [paper §2.2, "Training, Validation, and Testing Data"].
  - The test list is `splits/flood_handlabeled/flood_test_data.csv`, 90 chips [checked].

### 1.2 What the authors' code does after loading
Everything here is in `Train.ipynb`:
- **Test set:** every row of `flood_test_data.csv`. A row is skipped only if its file is missing [cell 17, `download_flood_water_data_from_list`]. **No chip is filtered by valid share, water share or anything else.**
- **SAR:**
  - NaN becomes 0 (`np.nan_to_num`), values are clipped to −50..1 dB, then scaled as (x + 50) / 51 [cell 17].
  - Each channel is then normalized with mean [0.6851, 0.5235] and standard deviation [0.0820, 0.1102] [cell 15].
  - These numbers do not match the released data's mean (GitHub issue #14, in PAPER_REFERENCE.md).
- **Label:** −1 becomes 255 and is ignored [cell 17; `computeIOU` masks 255, cell 23].
- **Test geometry:** each 512 chip is cut into four non-overlapping 256 × 256 crops [cell 15, `processTestIm`].
- **IoU as computed in the code:** water IoU is pooled over all pixels of one batch, then averaged over batches [cells 23, 27, 29]. The test batch size is not fixed in the notebook; validation uses 4 chips, so 16 crops.

### 1.3 How the test images were chosen
- All 90 chips of the test split, as the authors' random 60/20/20 split left them.
- Bolivia (15 chips) is a second, separate test set.
- No further selection.

### 1.4 How they scored
- The paper reports "the mean IOU (equal weighting of all chips)" on the hand-labelled test chips, for permanent, flood and all water [paper §3.2].
- **Mismatch between paper and code:** the paper says mean over chips; the code averages batch-pooled IoUs [1.2]. They differ when chips differ in water area.

### 1.5 Us now, and what mirroring changes

| Item | Authors | Us now | Mirror |
|---|---|---|---|
| Test pool | all 90 test chips | 55 of the 90, after our ≥ 95% valid rule (D-004) [checked: 74 of the 90 have some −1 pixels, 6 have SAR NaN, 1 is entirely −1] | **all 90**. Random 20 from them (D-003) stays allowed |
| Bolivia | separate test set | not used | unchanged unless you want it (not a quality rule) |
| SAR values | dB as released, NaN → 0 | dB as released, NaN = no data | same values. Our 8-bit window (D-017) is a rendering step for the model, not one of theirs |
| No-data | −1 ignored in scoring | −1 and SAR NaN → 128, not scored | same (ignore −1). SAR NaN: they score those pixels (as 0 dB input); we don't. Your call |
| Scoring | mean IoU over chips (paper) | per image, then mean / pooled / wet | add **mean IoU over chips, equal weight** as the Sen1Floods11-comparable number |

---

## 2. S1S2-Water (Wieland et al., IEEE JSTARS 2024)

### 2.1 Done before release (baked into the files)
- **Scene selection:**
  - A stratified random sample of Sentinel-2 grid cells (100 × 100 km), stratified by predominant ESA CCI land cover.
  - "we remove grid cells that do not cover any water bodies", using the Global Surface Water maximum extent.
  - "a minimum distance constraint of 370 km ... to avoid choosing neighboring grid cells" [paper §III-A].
  - The result is 65 scenes in 29 countries, 2018-05-21 to 2020-11-26 [paper §II-A].
- **Split:** "a fixed train, validation and test splitting at the level of individual satellite scenes" [paper §III-A]. It is stored in each scene's STAC metadata (`properties.split`) [paper §III-B]. Locally: 33 train, 16 val, 16 test [checked]. The test scenes are 23, 25, 29, 31, 33, 35, 47, 53, 57, 75, 77, 78, 80, 82, 88 and 89.
- **S1:**
  - GRD IW, "geometrically corrected and radiometrically calibrated according to ... Twele et al." [paper §III-C].
  - The authors' SNAP graph `prepare/preproc_s1_snap.xml` runs these steps in order:
    - Apply-Orbit-File (precise)
    - ThermalNoiseRemoval [lines 24-31]
    - Calibration to sigma0, linear [35-50]
    - Speckle-Filter Median 3 × 3 [54-62]
    - Terrain-Correction with an external DEM, bilinear, 10 m [74-87]
    - LinearToFromdB [123-128]
    - Reproject to UTM (AUTO:42001), nearest, 10 m [132-141]
  - The result is stored as dB × 100, Int16 [code README.md table].
- **S2:**
  - L1C, within 21 days of S1 (1 day on average), with a 5% cloud-cover filter.
  - Six bands: B, G, R, NIR, SWIR1, SWIR2 [paper §III-C].
  - Stored as TOA reflectance × 10000 [code README.md].
- **Labels:**
  - An NDWI threshold, then manual refinement "in multiple iterations by three independent image interpretation experts". Masks are "adjusted to the images of each sensor specifically" [paper §III-C].
  - "valid pixel masks are created to identify areas where the reference data is of insufficient quality or where no image data is available (e.g., due to partial cloud cover)" [paper §III-C]. Invalid = cloud, cloud shadow or no data [code README.md, VALID row].
- **Version:** v1.0.1 (2024-05-24) added the S1 scenes of samples #31 and #59, which were missing in v1.0.0 [code README.md, "Dataset version update"]. So the authors treat scene 31's S1 as part of the dataset.

### 2.2 What the authors' code does after loading
This is `prepare/split.py`, run through `s1s2_water.py` with `settings.toml`:
- **Values:** the image is divided by 100 for S1 (so dB) or by 10000 for S2, with no clipping [split.py:22-25, 51; utils.py:4-8].
- **Grid:** the S1 image, mask and valid mask are each tiled on their **own** raster grid [split.py:42-58]. S1 is not resampled onto the S2 grid.
- **Tiling:**
  - Non-overlapping tiles, `TILE_SHAPE = [256, 256]` by default, no padding, so the edge strip that doesn't fill a tile is dropped [split.py:57-63; settings.toml:2].
  - A 10980 px scene gives 42 × 42 = 1,764 tiles. That is arithmetic, not checked on the S1 files, which are 6–10 m (issue #12).
- **Tile filter:** with `EXCLUDE_NODATA = true` (the shipped default), **any tile with even one invalid pixel is dropped**, in every split including test [split.py:65-68; settings.toml:5].
- **Paper text on this tiling:** non-overlapping 256 tiling gives "50,000+ patches for training and 25,000+ patches for validation and testing respectively" [paper §II-A]. The paper does not say whether these counts are after the no-data filter [not stated].

### 2.3 How the test images were chosen, and scored
The paper and the code differ here, and this is the main choice for us:
- **Paper (how the reported scores were made):**
  - "During testing, we split the test image scenes into overlapping tiles of 256 x 256 pixels ... recombined to the original scene size and a tapered cosine window function is used to smoothly blend overlapping tiles" [paper §III-D].
  - "We compute the performance metrics for every scene in the test set and further compute the weighted averages across all scenes", with a 0.5 probability threshold, using the authors' `ukis-metrics` package, seed 4 [paper §III-E].
  - So all 16 whole test scenes are scored, and **no tile is dropped**.
  - Not stated: the overlap amount, what the weights of the weighted average are, and whether invalid pixels are left out of the metric. The valid mask exists for that purpose, but the paper doesn't say how it is used.
- **Code (the released preparation tool):** non-overlapping 256 tiles, dropping any tile with an invalid pixel [2.2]. The repo has no test or evaluation code.

### 2.4 Us now, and what mirroring changes

| Item | Authors | Us now | Mirror |
|---|---|---|---|
| Test scenes | all 16 | 15: scene 31 excluded because its S1 file is uint16 and the unit is unknown (issue #15) (D-009) | **all 16** if scene 31's unit can be settled. The exclusion is ours, so it falls under the ban until revisited |
| Grid | S1 tiled on its own grid | S1 averaged in linear power onto the S2 10 m grid (D-016) | tile on the S1 grid as the authors do, **or** keep our resampling (it is preprocessing, not selection). Your call |
| Tile size | 256 | 512 (our model input) | 256 is their unit. Keeping 512 is a necessary difference for the model; it must be stated |
| Which tiles | paper: every pixel of every test scene. Code: every non-overlapping tile with zero invalid pixels | 8 random 512 tiles per scene, among those with ≥ 95% SAR data (D-009) | random tiles from the full grid with **no valid-share rule** (paper), **or** the code's "no invalid pixel" rule (theirs, not ours). See question Q2 |
| Values | dB (÷100), no clip | dB (÷100), then our 8-bit window | same; the window is ours (rendering) |
| Scoring | per scene, weighted average across scenes | per image, mean / pooled / wet | add a **per-scene** score: pool each scene's tiles, then average over scenes (the weights are not stated by the paper; ask the authors or use pixel-weighted) |

---

## 3. GEOID-Flood (Chiriaco et al., arXiv:2608.02315, ECCV 2026 workshop)

### 3.1 Done before release (baked into the files)
- **Events:** CEMS Rapid Mapping activations EMSR151–871. One product per event-AoI pair: a Sentinel-derived product is preferred, otherwise the highest-quality one (Grading > Delineation Monitoring > Delineation > First Estimate). "All selected labels were manually inspected and corrected where necessary" [paper §3.1].
- **Imagery:**
  - S1 GRD and RTC (VV, VH), pre- and post-event, from Sentinel Hub [paper §3.2]. Post-event is the CEMS analysts' scene if available, otherwise the closest acquisition after the event [paper §3.1].
  - The paper does not describe GRD calibration or speckle filtering [not stated]. The authors' loader reads the files as linear sigma0 [code datasets/geoid.py:329].
  - S2 L2A is a pre-event median composite, at most 3 acquisitions, "a window of three weeks from the event date" [paper §3.2].
- **Tiles:** AoIs are cut into 10,240 m UTM boxes, giving 1024 × 1024 tiles at 10 m [paper §3.2-3.3].
- **Tile selection, all done by the authors before release:**
  - "We discard bounding boxes that had missing or partial modalities, excessive cloud cover, or imagery inconsistent with the reference label" [paper §3.2, "Quality filtering"]. No threshold is given.
  - In the code, the catalog fields `is_valid == True` and `invalid_pixel_frac <= 0.95` are "the paper's two tile-selection criteria; with their defaults the selection is exactly the tile inventory the paper reports" [code scripts/make_tiles.py:110-125].
  - The shipped catalog is already filtered: 1,301 tiles in the held-out tree [code README.md, metadata table]. The paper says 1,429 held-out tiles in 83 event-AoI pairs [paper §3.3]; our download has 73 event-AoI folders [checked].
- **Labels:**
  - 0 background, 1 permanent water, 2 flooded water, 255 invalid [paper §3.2].
  - Invalid = "pixels under thick cloud when the cloud mask is selected, or outside the validity mask". The validity mask is the AoI boundary ∩ the image footprint ∩ the tile box, so SAR footprint gaps are already 255 [paper §3.2].
- **Splits:**
  - AoIs are stratified by continent, 70/10/20, with adjacent AoIs kept in the same split [paper §3.3].
  - The **held-out set** is EMSR857–871 (Feb–Mar 2026). It is "used exclusively for the cross-dataset comparison" [paper §3.3]. Every row of the held-out CSV has `split = test` [checked].

### 3.2 What the authors' code does after loading
- **SAR:** linear values that are not finite, ≤ 0 or > 1000 are set to 0, then clamped to float epsilon. The result is 10·log10, so dB with no speckle filter [code datasets/geoid.py:328-340]. It is then normalized with VV −12.599 / 5.195 and VH −20.293 / 5.890 [configs, `means`/`stds`; paper App. A.3].
- **Labels for the single-image task:**
  - Pre-event tiles: flood becomes background.
  - Post-event tiles: permanent and flood are merged into water.
  - 255 is ignored [code datasets/geoid.py:395-408; paper §4.1].
- **Test chips:**
  - Each 1024 tile is cut into 16 non-overlapping 256 × 256 windows, at stride 256 for val and test [code README.md "Re-tiling"; make_tiles.py:177; paper App. A.4].
  - The chip list is `data_tiles_s256_st128.csv`.
- **Chip filters:**
  - The loader supports `max_cloud_cover`, `min_positive` (water share) and `min_valid_proportion` [code datasets/geoid.py:82-84, 171-179]. They apply to the test split too [datamodules/geoid.py:194-195].
  - **All 60 shipped configs use `max_cloud_cover: 1`, `min_positive: 0.0` and `min_valid_proportion: 0.01`** [checked by grep over configs/].
  - So test chips with **at least 1% valid label pixels** are kept, whatever their water share or cloud.
  - In the paper, this 1% filter is [not stated].
- **Temporal scope:**
  - Main benchmark (Table 2): `s1grd`, `image_scope: [pre, post]`. So pre-event chips are in the test metric too [configs/backbone_benchmark/*; paper §4.2(i)].
  - Held-out evaluation (Table 5): `s1rtc`, `paired: true`, `image_scope: [pre, post]` [configs/cross_dataset/eval_heldout/*.yaml].

### 3.3 How the test images were chosen
- **Main test split:** every 256 window of every test tile with ≥ 1% valid pixels.
- **Held-out set:** the same rule on the held-out tree.
- **Counts:** of 20,816 post-event GRD windows in our held-out copy [checked]:
  - 15,512 pass ≥ 1% valid
  - 11,427 would pass ≥ 95% valid
  - 11,054 have no water at all
- No water-share or cloud rule.

### 3.4 How they scored
- "metrics are accumulated over all windows" [paper App. A.4], so pooled over windows. It is computed with terratorch's metrics; I did not read the terratorch source.
- Binary water IoU and F1; IoU_flood is the primary flood metric [paper §5.1].

### 3.5 Us now, and what mirroring changes

| Item | Authors | Us now | Mirror |
|---|---|---|---|
| Source tiles | the 1,301 held-out tiles (already filtered by the authors) | the same 1,301 | same |
| Test unit | 256 windows, stride 256 | 512 pieces (D-010) | 256 is their unit; 512 is our model input (state the difference) |
| Which pieces | windows with ≥ 1% valid | pieces with ≥ 95% SAR data and label (D-010): 2,401 of 5,204 | **≥ 1% valid**, the authors' own rule. Ours falls under the ban |
| Pre-event images | in the test set, flood relabelled as background | not used | include them (as the authors do), or keep post-only; see Q4 |
| SAR product for the held-out set | RTC (Table 5) | GRD (D-011, "as in Table 2") | **RTC** mirrors the held-out evaluation; GRD mirrors the main benchmark on other tiles. See Q3 |
| SAR invalid pixels | set to 0 then eps, still scored unless the label is 255 | SAR-invalid → 128, not scored | label 255 only (theirs). In practice the footprint gaps are 255 already |
| Scoring | pooled over windows | per image, mean / pooled / wet | **pooled** is the comparable number (we have it) |

---

## 4. Our own selection rules that the ban covers
These are rules we made up, not the authors'. Each stays as it is until you explicitly revisit it. Revisiting one changes the 60 images, so it needs a new decision first.

| Rule | Where | Status in the log | Mirroring replaces it with |
|---|---|---|---|
| ≥ 95% of pixels have SAR data and a label | select_images.py:23, 108 (all datasets) | **D-004 APPROVED** (2026-11-13) | Sen1Floods11: nothing (all 90). GEOID-Flood: ≥ 1% valid. S1S2-Water: paper = nothing; code = no invalid pixel |
| ≥ 95% SAR data per S1S2-Water tile, 8 random tiles per scene | convert_s1s2_water.py:26, 50-52 | D-009 PROPOSED | see 2.4 |
| Scene 31 excluded (uint16 S1) | convert_s1s2_water.py:95; data.py:55 | D-009 PROPOSED | include if its unit is resolved (the authors added it in v1.0.1) |
| ≥ 95% SAR data and label per GEOID-Flood 512 piece | convert_geoid_flood.py:21, 46 | D-010 PROPOSED | ≥ 1% valid per 256 window |
| SAR NaN pixels treated as no data in Sen1Floods11 | convert_sen1floods11.py:21 | D-007 PROPOSED | scoring choice, not selection; listed for completeness |

Not covered by the ban: random sampling with seed 2026 (D-003, approved). One-per-event-first is our sampling design, not a quality rule, but it is ours; say whether you want it treated as covered. The water share and radar agreement in the CSV are only recorded, never used (D-005).

## 5. Questions you need to answer before any code changes
1. **Sen1Floods11:** use all 90 test chips as the pool, with −1 pixels ignored? Mirroring says yes. One chip is entirely −1 and cannot be scored by any metric; it could be kept and reported as unscorable, or dropped as a stated exception.
2. **S1S2-Water:** for the pool, follow the paper (every tile of the 16 scenes, invalid pixels not scored) or the released code (only tiles with no invalid pixel)? I recommend the paper, because it is how the published scores were made and the code's rule is a training-prep default.
3. **GEOID-Flood:** for the held-out SAR, RTC as in Table 5, or GRD as in Table 2 and D-011?
4. **GEOID-Flood:** include pre-event tiles, as the authors' single-image test does?
5. **All:** keep 512 px pieces, our model's input, or use the authors' 256 px unit? Mirroring the unit exactly means 256.
6. **Scores:** add each paper's own aggregation next to ours?
   - Sen1Floods11: mean over chips
   - S1S2-Water: per scene, weighted average
   - GEOID-Flood: pooled over windows

## 6. What I could not confirm
- **S1S2-Water:** the weights of the "weighted average across scenes", the test-tile overlap, and how the valid mask enters the metric. The paper doesn't say, and `ukis-metrics` was not read.
- **GEOID-Flood:** why the paper says 1,429 held-out tiles in 83 pairs, while the release ships 1,301 tiles in 73 folders.
- **Sen1Floods11:** the exact GEE S1 steps. The README only links the GEE page, which I didn't re-read today.
- **terratorch:** I didn't read its metric code, so "pooled" rests on the paper's word "accumulated".
