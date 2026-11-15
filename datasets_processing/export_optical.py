# Optical (Sentinel-2) pictures => optical_rgb.png, and the Sentinel-2 label of S1S2-Water => ground_truth_s2.png
# To run:  python datasets_processing/export_optical.py [--labels-only]
#   writes optical_rgb.png into every image folder of datasets_converted/, next to VH.png (run.py --band optical_rgb reads it)
#   S1S2-Water folders also get ground_truth_s2.png: the authors made a separate water mask for the Sentinel-2 image
#   (water can move between the two dates), so the optical runs are scored on it. --labels-only writes only that file
# Bands follow each dataset's paper, brightness is the authors' only where they give one (none of the three does for Sentinel-2):
#   Sen1Floods11  B12, B8, B4 (the paper's false-colour composite)            value / 10000 x 255, the authors give no stretch
#   S1S2-Water    B12, B8, B3 (the paper's SWIR-NIR-green, SWIR2 chosen by us)  value / 10000 x 255, the authors give no stretch
#   GEOID-Flood   B4, B3, B2 (the paper's RGB)                                  our choice: per-band min-max over each 512 x 512 image tile
#                 (the authors' plot() in src/geoid_flood/datasets/geoid.py stretches only the Sentinel-1 picture, they have no Sentinel-2 display code)
import argparse
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image
from convert_geoid_flood import RAW as GEOID_RAW # also puts the project folder on the path, for data.py
from common_structure import save_ground_truth
from data import DATASETS, INPUTS, ROOT

RAW = ROOT / "datasets_download" / "datasets"
TILE = 512

# Positions of the 3 bands in each dataset's optical tif
#   Sen1Floods11: 13 bands B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12
#   S1S2-Water: 6 bands Blue, Green, Red, NIR, SWIR1, SWIR2 (authors' README)
BANDS: dict[str, list[int]] = {"sen1floods11": [12, 7, 3], "s1s2_water": [5, 3, 1]}


# Optical bands (h, w, bands) of one Sen1Floods11 or S1S2-Water image
def load_optical(dataset: str, image: str) -> NDArray[Any]:
    if dataset == "sen1floods11":
        path = RAW / "sen1floods11/v1.1/data/flood_events/HandLabeled/S2Hand" / f"{image.replace('S1Hand', 'S2Hand')}.tif"
        return np.moveaxis(tifffile.imread(path), 0, -1)
    # S1S2-Water: s1s2_<whole image>_y<row>_x<col>, the position is in 10 m pixels, the grid of the Sentinel-2 image
    name, window = s1s2_window(image)
    return s1s2_image(name)[window]


# S1S2-Water image tile s1s2_<whole image>_y<row>_x<col> => (whole image, its window in the Sentinel-2 image)
# convert_s1s2_water.py cuts the image tiles on the Sentinel-2 10 m grid, so the position is used as it is
def s1s2_window(image: str) -> tuple[str, tuple[slice, slice]]:
    _, name, y, x = image.split("_")
    y0, x0 = int(y[1:]), int(x[1:])
    return name, np.s_[y0:y0 + TILE, x0:x0 + TILE]


# ground_truth_s2.png of one S1S2-Water image tile: the authors' Sentinel-2 water mask (_s2_msk, 1 = water) on the same ground,
# No data where the Sentinel-2 valid mask (_s2_valid) is 0
def s1s2_s2_label(image: str, path: Path) -> None:
    name, window = s1s2_window(image)
    folder = RAW / "s1s2_water" / name
    water = tifffile.imread(folder / f"sentinel12_s2_{name}_msk.tif")[window] > 0
    nodata = tifffile.imread(folder / f"sentinel12_s2_{name}_valid.tif")[window] == 0
    save_ground_truth(water, nodata, path)


# The optical image of one S1S2-Water whole image, kept while its image tiles are written (the folders are read in name order)
@lru_cache(maxsize=1)
def s1s2_image(name: str) -> NDArray[Any]:
    return tifffile.imread(RAW / "s1s2_water" / name / f"sentinel12_s2_{name}_img.tif")


# The pre-event optical image of one GEOID-Flood whole image, kept while its image tiles are written
@lru_cache(maxsize=1)
def geoid_image(image: str) -> NDArray[Any]:
    folder = GEOID_RAW / image.rsplit("-", 1)[0] / "s2l2a"
    files = sorted(folder.glob(f"{image}_s2l2a_pre_*.tif"))
    if len(files) != 1:
        raise FileNotFoundError(f"{image}: {len(files)} pre-event Sentinel-2 files, expected 1")
    return tifffile.imread(files[0])


# Sen1Floods11 and S1S2-Water: reflectance = value / 10000 (both READMEs), 0..1 => 0..255
def to_png(bands: NDArray[Any]) -> Image.Image:
    return Image.fromarray((np.clip(bands / 10000, 0, 1) * 255).astype(np.uint8))


# GEOID-Flood: B04, B03, B02 of its 12 bands (B01-B8A, B09, B11, B12), per band darkest => 0 and brightest => 255
def geoid_png(s2: NDArray[Any]) -> Image.Image:
    rgb = s2[..., [3, 2, 1]].astype(np.float32)
    low, high = rgb.min(axis=(0, 1)), rgb.max(axis=(0, 1))
    return Image.fromarray((np.clip((rgb - low) / (high - low + 1e-8), 0, 1) * 255).astype(np.uint8))


# optical_rgb.png of one converted image
def optical_picture(dataset: str, image: str) -> Image.Image:
    if dataset == "geoid_flood":
        found = re.fullmatch(r"geoid_(.+)_y(\d+)_x(\d+)", image)
        if found is None:
            raise ValueError(f"{image} is not a geoid_<image>_y<row>_x<col> name")
        whole, y, x = found.group(1), int(found.group(2)), int(found.group(3))
        return geoid_png(geoid_image(whole)[y:y + TILE, x:x + TILE])
    return to_png(load_optical(dataset, image)[..., BANDS[dataset]])


def main() -> None:
    p = argparse.ArgumentParser(description="Optical pictures, and the Sentinel-2 label of S1S2-Water")
    p.add_argument("--labels-only", action="store_true", help="only write ground_truth_s2.png (S1S2-Water), keep the pictures")
    labels_only = p.parse_args().labels_only
    done = 0
    for dataset in (["s1s2_water"] if labels_only else DATASETS):
        for folder in sorted(p for p in (INPUTS / dataset).iterdir() if p.is_dir()):
            if not labels_only:
                optical_picture(dataset, folder.name).save(folder / "optical_rgb.png")
            if dataset == "s1s2_water":
                s1s2_s2_label(folder.name, folder / "ground_truth_s2.png")
            done += 1
    print(f"{done} image folders written in {INPUTS}")


if __name__ == "__main__":
    main()
