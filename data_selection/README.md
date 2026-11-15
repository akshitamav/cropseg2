# data_selection: the test images
20 images per dataset (60 in total), picked at random from the test set each dataset's paper used for its scores.

## Test sets
- Sen1Floods11: the 90 images of `flood_test_data.csv`. Bolivia (the paper's second test set) is not used
- S1S2-Water: the 120 image tiles at 10 m of the 15 usable test images, cut by `convert_s1s2_water.py` (the 16th, image 31, is not converted: S1 file is uint16, unit not given). The 20 were picked again on 2026-11-12, when the image tiles moved to the 10 m grid
- GEOID-Flood: the held-out set (EMSR857-871), the paper's test set for the comparison across datasets

## Rules
- 95% of the pixels have SAR data and a label (no data in `ground_truth.png` covers both). This is the only rule: no water share rule, no images removed by hand. For Sen1Floods11 it is the label part that removes images: 85 of the 90 test images have 95% SAR data, 55 also have 95% labeled
- Random with `SEED = 2026`, one image per flood event first (S1S2-Water: per whole image, GEOID-Flood: per flood area), then a second per event, and so on
- The VH picture plays no part in the choice, so changing the VH window does not change the 60 images
- Water share and SAR agreement (the chance that a random water pixel is darker than a random land pixel in VH) are written to the csv, but not used to choose. SAR agreement is blank when the image has fewer than 50 water or 50 land pixels (13 of the 60)
- No water rule, on purpose (a random test sample). The price: 7 of the 20 S1S2-Water image tiles have under 0.1% water (3 none, 4 with 10 to 27 water pixels) and 3 are all water. `analyze.py summary` therefore reports the IoU on the images with water (`wet`) and the share painted on the others (`dry`) apart

## To run
`python data_selection/select_images.py`, or `... select_images.py geoid_flood` for one dataset only

## Output in `data_selected/`
- `selected_test.csv`: the list the methods read
- `test/<dataset>/<image>/`: copies of `VH.png`, `optical_rgb.png`, `ground_truth.png` and, where the optical runs use another label, `ground_truth_s2.png` (S1S2-Water) or `ground_truth_permanent_water.png` (GEOID-Flood). Only for looking at; nothing reads them. Each run replaces them

