# What the three dataset papers did, and how our setup compares
Written 2026-11-09 from the papers' text, our setup rows updated 2026-11-12. Only numbers printed in the text are listed. Sen1Floods11 Tables 1-2 were read on 2026-11-12 from the IEEE Xplore PDF. S1S2-Water Tables II-VII were pictures in our copy and are not listed.

## The papers
| | Sen1Floods11 (Bonafilia 2020) | S1S2-Water (Wieland 2024, IEEE JSTARS 17:1084-1099) | GEOID-Flood (Chiriaco 2026, arXiv:2608.02315) |
|---|---|---|---|
| Size | 4,831 images of 512x512 at 10 m, 11 events. 446 hand labeled, 4,385 weak labels | 65 images of 100 km x 100 km at 10 m, 29 countries | 14,282 images of 1024x1024 at 10 m, 219 events. Held-out set: 1,429 images, EMSR857-871 (we have 1,301) |
| SAR | Sentinel-1 GRD from Google Earth Engine, VV and VH. Nothing about speckle filtering in the paper | Sentinel-1 GRD, "geometrically corrected and radiometrically calibrated" after Twele 2016. VV and VH in separate channels | Sentinel-1 GRD and RTC (via Sentinel Hub). Main benchmark (Table 2) uses GRD. Cross-dataset test re-processes everything as RTC (terrain-flattened gamma0, GLO-30 DEM, 10 m) |
| SAR scaling for the models | mean/std over the hand-labeled train set: [0.6851, 0.5235] and [0.0820, 0.1102] | zero mean, unit variance from the train set | per channel z-score in dB: VV mean -12.6 std 5.2, VH mean -20.3 std 5.9 (stated for GRD) |
| Optical | Sentinel-2, 13 bands, 0-2 days from the SAR picture. Used to make the labels, not as model input | Sentinel-2 L1C (no atmospheric correction), 6 bands (B, G, R, NIR, SWIR1, SWIR2), cloud cover under 5%, within 21 days of the SAR (average 1 day) | Pre-event only: median of at most 3 Sentinel-2 L2A acquisitions in a 3 week window from the event date, 12 bands at 10 m. OmniCloudMask as a separate layer |
| Labels | Hand labeled: Sentinel-2 water classification corrected by analysts who saw S1 VH and two S2 false-colour views. Weak: S1 (Otsu on VH) and S2 (NDVI and MNDWI thresholds) | NDWI threshold on Sentinel-2, then manual correction in several rounds by 3 experts, adjusted per sensor, plus a valid-pixel mask | Copernicus EMS delineations (manually checked) for flood, plus a permanent water layer from AlphaEarth embeddings. Classes: background, permanent water, flooded water, invalid |
| Water class we score | permanent + flood water together | water | permanent + flood merged for single images (the paper does the same on post-event images) |
| Splits | Hand-labeled images: random 60/20/20 train/valid/test, image level. Bolivia held out as a separate test | Fixed, per image: train / validation / test (about 50k / 25k / 25k patches of 256x256) | Main: by area, continent stratified, 70/10/20 = 8,938 / 1,241 / 2,674 images. Held-out: test only, never a training set |
| Metric | Mean IoU over images, water class. Also overall accuracy, omission, commission | IoU, precision, recall per image, then a weighted average over images. Threshold 0.5 | IoU and F1, accumulated over all 256x256 windows of the test images. IoU of the flood class is the main number |
| Which band did the models use | VV and VH together. Their Otsu baseline and the S1 weak labels use VH | VV and VH together. VH alone beat VV alone | VV and VH together |

## Their scores (from the text)
**Sen1Floods11** (FCNN with ResNet50, mean IoU per image)
- IoU is the mean over chips ("equal weighting of all chips"), on the hand-labeled test chips
- Table 1, the 10 test events (all but Bolivia), mean IoU for permanent water / flood water / all water:
  Sentinel-1 weak .2872 / .2422 / .3092; Sentinel-2 weak .3818 / .3389 / .4084; hand-labeled .2570 / .2421 / .3125; permanent water .3391 / .1693 / .2452; Otsu threshold-VH .4571 / .2850 / .3591
- Table 2, Bolivia: Sentinel-1 weak .2506 / .3296 / .3871; Sentinel-2 weak .1946 / .2738 / .3160; hand-labeled .2300 / .2905 / .3524; permanent water .2881 / .2684 / .3422; Otsu threshold-VH .2859 / .3239 / .3862
- (Both table captions write "all water(FW)"; the column header says AW)
- Otsu on the 10 events: overall accuracy 0.9389, flood omission error 0.3756 (text)
- Otsu procedure: the paper makes its Sentinel-1 weak labels with Otsu on a histogram of high-variance 1 km grid cells, applied to a focal-mean smoothed VH band. The baseline is "Otsu thresholding on the VH band, as described ..."; the end of that sentence is cut off in our copy, so that the baseline uses the same procedure is likely, not confirmed
- The hand-labeled model was never the best by any metric (text)
- Odd: the text gives overall accuracy 0.9277 and 0.9384 for both the 10 events and Bolivia. Check the tables before quoting accuracy

**S1S2-Water** (U-Net, EfficientNet-B0, test images)
- Sentinel-1 best model (VV + VH + slope): IoU 0.845, precision 0.932, recall 0.896
- Sentinel-2 best model: IoU 0.965, precision 0.989, recall 0.951
- All encoders: IoU at least 0.842 (S1) and 0.911 (S2)
- Bands: VV + VH beats VV alone by 0.095 IoU and VH alone by 0.048. Slope adds 0.072 on S1
- Applied to floods (S1S2-Flood): S1 model 0.752 IoU, 0.086 below its S1S2-Water score. S2 0.816
- No classical baseline

**GEOID-Flood** (Tables 2 and 5, TerraMind and others)
- Main test split, S1 GRD, single image, binary water IoU: all models 0.844-0.884 except frozen Satlas Swin-B at 0.751. Best is fine-tuned TerraMind-L (IoU 0.884, F1 0.936). TerraMind-B 0.877 frozen, 0.878 fine-tuned. Swin-T 0.873
- This binary number covers pre- and post-event images (single-image training treats both as samples), so it is not post-event flood only
- Flood class IoU at best 0.484 (single image) and 0.521 (optical + SAR fusion, fine-tuned)
- Held-out set (our images' source), binary IoU, every training set reprocessed to S1 RTC (Table 5), trained on: GEOID-Flood 0.845 frozen / 0.854 fine-tuned; Kuro Siwo 0.809 / 0.811; WorldFloods v2 0.802 / 0.795; MMFlood 0.790 / 0.659; Sen1Floods11 0.759 / 0.797. Flood class IoU: GEOID 0.590 / 0.601, Sen1Floods11 0.463 / 0.504
- The held-out permanent water labels come from the same method as GEOID's training labels, so the binary lead of GEOID-trained models is partly expected (their own caveat)
- Optical: pre-event Sentinel-2 added to SAR raised binary IoU 0.931 to 0.946 (frozen TerraMind-B, pre-event images). It "helps only before the event"
- No classical baseline

## How our data matches
| Item | Sen1Floods11 | S1S2-Water | GEOID-Flood |
|---|---|---|---|
| SAR | as given: dB, no filter | as given (thermal noise removed, sigma0, 3x3 median filter, terrain corrected: their SNAP graph), brought to 10 m | GRD of the held-out set (the paper's held-out results used RTC, its main results GRD on the main test split). dB, no filter, as in their loader |
| Our steps | 8-bit PNG, VH window -36..-9 dB, 512 x 512 as given | VH window -49..-11 dB, 512 x 512 image tiles at 10 m from the 100 km images (paper: 256 patches). The released SAR is 6-10 m, we average it to the 10 m grid of the Sentinel-2 image (in linear power) | VH window -37..-7 dB, 512 x 512 image tiles from 1024 x 1024 images (paper: 256 windows) |
| VH window | the 1st to 99th percentile of all VH pixels of the dataset's test images, from the SAR alone (no labels, `datasets_processing/vh_windows.py`). VV -25..0 dB everywhere, not used | | |
| Labels | water = 1, -1 = no data | water mask, invalid = no data | classes 1 + 2 = water, 255 = no data. Optical runs: class 1 only |
| Test images | 20 of `flood_test_data.csv` (Bolivia not used) | 20 of the 120 image tiles of the 15 usable test images (image 31 left out, see data_selection/README.md) | 20 of the held-out set |
| Optical | same day or within 2 days | within 21 days | pre-flood composite, 18-773 days before the SAR (median 93) |

## Answers
- **Train and test?** All three have them. Sen1Floods11: random 60/20/20 by image, plus Bolivia. S1S2-Water: fixed per whole image. GEOID-Flood: by area, and the held-out set is test only
- **VV, VH or optical?** All three papers train on VV and VH together. VH is the better single band: Sen1Floods11's Otsu and weak labels use VH, S1S2-Water finds VH better than VV. We give the model VH
- **Do we need their splits?** We train nothing, so not for leakage. For comparison yes: a paper's score only compares on its test images, so we pick from those
- **How to compare:**
  - Our score is mean IoU per image, like Sen1Floods11 and close to S1S2-Water. GEOID-Flood pools pixels over windows, so it differs
  - The fairest comparison on the same images is our own Otsu baseline (`python analyze.py baseline`). The papers' numbers come from trained models, so they are references, not rivals
  - Their Otsu is per event, on a smoothed VH. Ours is per image, VH only, with and without 5 x 5 smoothing
- **Does the setup make sense?** Yes for comparing zero-shot methods on the same images. Not for beating the papers: they train on thousands of images with both bands
- **Open questions**
  - GEOID-Flood: the paper says gamma0 for RTC, the code and the dataset card say sigma0
  - GEOID-Flood: the held-out count is 1,429 in the paper and 1,301 in the download
  - GEOID-Flood: the optical window is 3 weeks in the paper but 18-773 days in the files
  - S1S2-Water has the median filter, the others do not, so the three SAR sets are not equally clean. Source: the authors' SNAP graph (github.com/MWieland/s1s2_water, prepare/preproc_s1_snap.xml: Apply-Orbit-File, ThermalNoiseRemoval, Calibration to sigma0, Speckle-Filter Median 3x3, Terrain-Correction 10 m, LinearToFromdB). The paper itself only says "geometrically corrected and radiometrically calibrated according to Twele et al."
  - S1S2-Water versions: we download Zenodo record 11278238 (v1.0.1, 2024-05-24); the paper cites v1.0.0 (doi:10.5281/zenodo.8314175, 2023). part2.zip and part4.zip differ between the two (other md5, part4 0.3 GB larger); neither page says what changed
  - Sen1Floods11 pages: 835-845, doi 10.1109/CVPRW50498.2020.00113 (checked in the IEEE Xplore PDF). The GEOID-Flood paper and the authors' GitHub README give 210-211, which does not match the published version
  - S1S2-Water's water is far darker than the others' (median water on the test sets: S1S2-Water -34.5 dB, Sen1Floods11 -25.4 dB, GEOID-Flood -26.1 dB): thermal noise removal in its SNAP graph. The authors' code only divides by 100, no clipping. Hence one VH window per dataset
  - S1S2-Water: the released S1 files are 6-10 m, the paper and the SNAP graph say 10 m (GitHub issue #12, no answer)
  - Sen1Floods11: the normalization numbers (mean [0.6851, 0.5235], std [0.0820, 0.1102] after clip to -50..1 dB and (x + 50) / 51) match the spread of the released data but not its mean: v1.0 (gs://cnn_chips/S1) and v1.1 are the same values and give 0.78 / 0.65, i.e. 5-6 dB brighter. GitHub issue #14 asks where they come from, no answer
  - GEOID-Flood: GRD and RTC are almost the same on flat ground (EMSR857-1-13: mean VH -17.22 and -17.28 dB)
