# S1S2-Water test images => 512 x 512 image tiles at 10 m => PNGs
# To run:  python datasets_processing/convert_s1s2_water.py
#   in:  datasets_download/datasets/s1s2_water/<image>/sentinel12_s1_<image>_{img,msk,valid}.tif
#   out: datasets_processing/datasets_converted/s1s2_water/s1s2_<image>_y<row>_x<col>/{VV,VH,ground_truth}.png
# Only the whole images in the paper's test split (16, image 31 is left out, see data.s1s2_sar_is_db). Each is cut into 512 x 512 image tiles and 8 random ones are kept
# 10 m: the paper and the authors' SNAP graph (prepare/preproc_s1_snap.xml, pixelSpacingInMeter 10.0) give 10 m, but most released S1 files
#   are 6-10 m (authors' GitHub issue #12, no answer yet). They cover the same ground as the Sentinel-2 image (same corner, 100 km), so the
#   image tiles are cut on the Sentinel-2 10 m grid: <row> and <col> are 10 m pixels, the same as in the optical picture
#   SAR: averaged over each 10 m pixel in linear power, then back to dB (the authors' graph also resamples before going to dB)
#   label: water if more than half of the S1 pixels under a 10 m pixel are water. No data if any S1 pixel under it has no data
# Workers is 2 because reading one whole image takes about 1.5 GB of memory
import json
import re
import tempfile
from pathlib import Path
from typing import Any
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image
import common_structure as structuring
from data import s1s2_sar_is_db

TILE = 512
TILES_PER_IMAGE = 8
MIN_VALID = 0.95 # an image tile needs 95% of its pixels with SAR data, any water share
SEED = 2026


# Rows and columns of the 10 m grid (the Sentinel-2 image), and S1 pixels per 10 m pixel along each side
def grid_10m(img_tif: Path, image: str, s1_shape: tuple[int, ...]) -> tuple[tuple[int, int], tuple[float, float]]:
    with tifffile.TiffFile(img_tif.with_name(f"sentinel12_s2_{image}_img.tif")) as t:
        h, w = t.series[0].shape[:2]
    return (h, w), (s1_shape[0] / h, s1_shape[1] / w)


# The S1 pixels under the 10 m image tile at (y, x)
def s1_window(y: int, x: int, ratio: tuple[float, float]) -> tuple[slice, slice]:
    return np.s_[round(y * ratio[0]):round((y + TILE) * ratio[0]), round(x * ratio[1]):round((x + TILE) * ratio[1])]


# One band brought to 512 x 512 by averaging (Image.BOX: each 10 m pixel is the plain mean of the S1 pixels whose centres fall in
# it, all with the same weight; a pixel cut by the edge is not weighted by its area)
def to_10m(band: NDArray[Any]) -> NDArray[np.float32]:
    return np.asarray(Image.fromarray(band.astype(np.float32)).resize((TILE, TILE), Image.Resampling.BOX))


# Top-left 10 m pixels (row, col) of 8 random image tiles with enough SAR data, seeded with SEED + the image number
def pick_image_tiles(valid: NDArray[Any], grid: tuple[int, int], ratio: tuple[float, float], image: str) -> list[tuple[int, int]]:
    tiles = [(y, x) for y in range(0, grid[0] - TILE + 1, TILE) for x in range(0, grid[1] - TILE + 1, TILE)
             if (valid[s1_window(y, x, ratio)] > 0).mean() >= MIN_VALID]
    chosen = np.random.default_rng(SEED + int(image)).permutation(len(tiles))[:TILES_PER_IMAGE]
    return [tiles[i] for i in chosen]


# Converts the chosen image tiles of one whole image, image tiles that are done are skipped (unless redo)
# SAR (_img): dB x 100, band 0 = VV, band 1 = VH. Label (_msk): 1 = water. Valid mask (_valid): 0 = no data
def convert_image(job: tuple[Path, Path, bool]) -> None:
    img_tif, out, redo = job
    found = re.search(r"sentinel12_s1_(\d+)_img", img_tif.name)
    if found is None:
        raise ValueError(f"{img_tif.name} is not a sentinel12_s1_<number>_img file")
    image = found.group(1)
    sar = tifffile.imread(img_tif)
    msk = tifffile.imread(img_tif.with_name(f"sentinel12_s1_{image}_msk.tif"))
    valid = tifffile.imread(img_tif.with_name(f"sentinel12_s1_{image}_valid.tif"))
    grid, ratio = grid_10m(img_tif, image, sar.shape)
    for y, x in pick_image_tiles(valid, grid, ratio, image):
        out_dir = out / f"s1s2_{image}_y{y}_x{x}"
        if structuring.is_done(out_dir) and not redo:
            continue
        window = s1_window(y, x, ratio)
        ok = valid[window] > 0
        linear = [np.where(ok, 10 ** (sar[window][..., b] / 1000), 1e-6) for b in range(2)] # dB x 100 => linear power
        db100 = np.stack([1000 * np.log10(to_10m(band)) for band in linear]) # back to dB x 100, what graphs/s1s2_water.xml reads
        with tempfile.TemporaryDirectory(prefix="s1s2_") as tmp:
            snap_in = Path(tmp) / "image.tif"
            tifffile.imwrite(snap_in, db100.astype(np.float32), photometric="minisblack", planarconfig="separate")
            structuring.convert("s1s2_water", snap_in, out_dir,
                                water=to_10m(msk[window] > 0) > 0.5,
                                sar_nodata=to_10m(ok) < 0.999,
                                region=f"0,0,{TILE},{TILE}", # the whole 10 m image tile
                                **structuring.vh_window("s1s2_water"))  # type: ignore[arg-type] # the graph values cannot be named like convert's own options


# True if the paper put this whole image in its test split
def is_test_image(img_tif: Path) -> bool:
    meta = next(img_tif.parent.glob("sentinel12_*_meta.json"))
    with open(meta) as f:
        return bool(json.load(f)["properties"]["split"] == "test")


def main() -> None:
    args = structuring.parse_args("S1S2-Water images => 512 x 512 PNG image tiles at 10 m", "s1s2_water", "s1s2_water", workers=2)
    images = [t for t in sorted(args.raw.glob("**/sentinel12_s1_*_img.tif")) if is_test_image(t) and s1s2_sar_is_db(t)]
    structuring.run_parallel(convert_image, [(t, args.out, args.redo) for t in images], args.workers)


if __name__ == "__main__":
    main()
