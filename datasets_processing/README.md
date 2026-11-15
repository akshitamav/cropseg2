# datasets_processing: tifs => PNGs
The models only take picture files, so every image becomes an 8-bit PNG.

## To run
Needs ESA SNAP (`gpt` on your PATH, or set `GPT_PATH`, else `~/esa-snap/bin/gpt`). Download the data first.
```
python datasets_processing/convert_sen1floods11.py
python datasets_processing/convert_s1s2_water.py
python datasets_processing/convert_geoid_flood.py
python datasets_processing/export_optical.py
python datasets_processing/vh_windows.py     # only to check or remake the VH windows (reads the raw data, no labels)
```
- The converters write `datasets_converted/<dataset>/<image>/`. Running again only does what is missing
- `--raw` and `--out` change the folders, `--workers` sets how many images run at once
- `export_optical.py` writes `optical_rgb.png` into every image folder

## What the datasets come with
| | SAR | Optical (Sentinel-2) |
|---|---|---|
| Sen1Floods11 | dB, corrected by Google Earth Engine, no speckle filter | L1C, 13 bands, value = reflectance x 10000 |
| S1S2-Water | dB x 100 (authors' README), processed by the authors' SNAP graph: thermal noise removal, sigma0, 3x3 median speckle filter, terrain correction to 10 m, dB; whole 100 km images (Zenodo v1.0.1) | L1C, 6 bands, value = reflectance x 10000 |
| GEOID-Flood | post-flood GRD (and RTC, not used), linear values, no speckle filter | L2A pre-flood composite, 12 bands, can be months before the flood |

## What we did
- No correction of our own. Each dataset keeps what its authors did
- GEOID-Flood: linear to dB (10 x log10), as the authors' loader does
- GEOID-Flood: the GRD post-event image, as in the paper's main results (`get_data.py --tree geoid-flood-heldout --layer s1grd label`)
- dB to 0..255. VV: -25..0 dB in all three (VV is saved but not used). VH: one window per dataset (`data.VH_WINDOW_DB`), set from the SAR alone, no labels: the 1st and 99th percentile of all VH pixels of the dataset's test images, rounded out to whole dB (`vh_windows.py`): Sen1Floods11 -36..-9, S1S2-Water -49..-11, GEOID-Flood -37..-7. Below the window is black, above is white. Same window for every image of a dataset, but a gray level is not the same dB across datasets (0.11 to 0.15 dB)
- Why per dataset: S1S2-Water's water is much darker (thermal noise removed: median water -34.5 dB on its test set against -25.4 dB in Sen1Floods11 and -26.1 dB in GEOID-Flood), so one window for all either clips much of its water to black (-30..-5 made 76% of it black) or leaves the other two with little contrast (-50..-5: median water and median land only 55 gray levels apart in Sen1Floods11)
- An earlier version set the windows from the labels (5th percentile of water to 95th percentile of land), which used the test labels. The label-free windows are 0 to 3 dB away from those, and replaced them before any SAR run was made
- `--redo` converts images again that are done (overwrites their PNGs)
- S1S2-Water: brought to 10 m (the paper's and SNAP graph's pixel size, the released files are 6-10 m): the image tiles are cut on the 10 m grid of the Sentinel-2 image, SAR averaged in linear power, label by majority, no data if any S1 pixel under a 10 m pixel has none
- S1S2-Water: 8 random 512 x 512 image tiles (95% SAR data) of each of the 16 test images, except image 31. Its S1 file is uint16, not Int16 dB x 100 as the README says, and its unit is not given (authors' GitHub issue #15), so it is skipped
- GEOID-Flood: 1024 x 1024 images cut into 512 x 512 image tiles, kept if 95% of the pixels have SAR data and a label (2,401 image tiles)
- `ground_truth.png`: 255 water, 0 land, 128 no data. GEOID-Flood counts permanent and flooded water as water
- GEOID-Flood also has `ground_truth_permanent_water.png` (permanent water only), for scoring its pre-flood optical picture
- S1S2-Water also has `ground_truth_s2.png`: the authors' water mask for the Sentinel-2 image (they made one per sensor), for scoring the optical picture. Written by `export_optical.py` (`--labels-only` writes only it)

## Optical pictures (`optical_rgb.png`)
Bands follow each dataset's paper. Brightness is never the authors': none of the three gives a Sentinel-2 stretch:

| Dataset | Bands | Brightness |
|---|---|---|
| Sen1Floods11 | B12, B8, B4 (the paper's false colour) | reflectance x 255, the authors give no stretch |
| S1S2-Water | B12, B8, B3 (the paper's SWIR-NIR-green, SWIR2 chosen by us) | reflectance x 255, the authors give no stretch |
| GEOID-Flood | B4, B3, B2 (the paper's RGB) | our choice: per 512 x 512 image tile and band, darkest = black, brightest = white (the authors' plot() stretches only the Sentinel-1 picture) |

## Limits
- The three datasets are not equally processed: S1S2-Water has a speckle filter, the others do not
- GEOID-Flood's optical picture is from before the flood, so it cannot show flooded water

## Files
- `convert_<dataset>.py`: reads one dataset, marks the no-data pixels, hands over to `common_structure.convert`
- `common_structure.py`: the shared steps (run SNAP, save the PNGs and the ground truth, run images in parallel)
- `graphs/<dataset>.xml`: the SNAP graph of each dataset (every constant written with .0: SNAP's BandMaths divides whole numbers as whole numbers)
- `export_optical.py`: the optical pictures
- `vh_windows.py`: the VH window of each dataset, from the SAR alone
