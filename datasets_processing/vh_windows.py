# The VH window of each dataset (data.VH_WINDOW_DB), from the SAR alone: no labels are read
# Rule: the 1st and 99th percentile of all VH pixels with SAR data of the dataset's test images, rounded out to whole dB
#   (a plain display stretch: 1% of the pixels end up black, 1% white)
# To run:  python datasets_processing/vh_windows.py      prints the windows, copy them into data.VH_WINDOW_DB, then convert again
#   in:  the raw downloads, as the converters read them. S1S2-Water: every 4th pixel of every 4th row (the whole images are 1.5 GB)
import glob
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
import numpy as np
import tifffile
from numpy.typing import NDArray
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) # data.py is one folder up
from convert_geoid_flood import RAW as GEOID_RAW
from data import ROOT, VH_WINDOW_DB, s1s2_sar_is_db

RAW = ROOT / "datasets_download" / "datasets"
PERCENTILES = (1, 99)


# VH in dB of every pixel with SAR data, image by image
def sen1floods11() -> Iterator[NDArray[np.float32]]:
    lines = (RAW / "sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data.csv").read_text().split()
    for line in lines:
        vh = tifffile.imread(RAW / "sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand" / line.split(",")[0])[1]
        yield vh[np.isfinite(vh)]


def s1s2_water() -> Iterator[NDArray[np.float64]]:
    for meta in sorted(glob.glob(str(RAW / "s1s2_water/*/sentinel12_*_meta.json"))):
        with open(meta) as f:
            split = json.load(f)["properties"]["split"]
        if split != "test":
            continue
        folder = Path(meta).parent
        img = folder / f"sentinel12_s1_{folder.name}_img.tif"
        if not s1s2_sar_is_db(img):
            continue
        vh = tifffile.imread(img)[::4, ::4, 1]
        valid = tifffile.imread(folder / f"sentinel12_s1_{folder.name}_valid.tif")[::4, ::4] > 0
        yield vh[valid] / 100


def geoid_flood() -> Iterator[NDArray[np.float64]]:
    for path in sorted(glob.glob(str(GEOID_RAW / "*/s1grd/*_s1grd_post_*.tif"))):
        sar = tifffile.imread(path)
        ok = np.isfinite(sar).all(axis=-1) & (sar > 0).all(axis=-1) & (sar <= 1e3).all(axis=-1) # as convert_geoid_flood.py
        yield 10 * np.log10(sar[..., 1][ok])


def main() -> None:
    sources: tuple[tuple[str, Callable[[], Iterator[NDArray[np.floating]]]], ...] = (
        ("sen1floods11", sen1floods11), ("s1s2_water", s1s2_water), ("geoid_flood", geoid_flood))
    for name, pixels in sources:
        values = np.concatenate(list(pixels()))
        lo, hi = np.percentile(values, PERCENTILES)
        print(f"{name:<14} p{PERCENTILES[0]} {lo:6.1f} dB  p{PERCENTILES[1]} {hi:6.1f} dB  => window ({int(np.floor(lo))}, {int(np.ceil(hi))})"
              f"   now {VH_WINDOW_DB[name]}   ({values.size:,} pixels)", flush=True)


if __name__ == "__main__":
    main()
