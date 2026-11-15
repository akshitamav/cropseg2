# GEOID-Flood held-out images => 512 x 512 image tiles => PNGs
# To run:  python datasets_processing/convert_geoid_flood.py [--raw DIR] [--out DIR] [--workers W] [--limit N] [--redo]
#   in:  <raw>/<area>/{s1grd,label}/<image>_*.tif   (default raw: /big/datasets/geoid-flood/geoid-flood-heldout)
#   out: <out>/geoid_<image>_y<row>_x<col>/{VV,VH,ground_truth,ground_truth_permanent_water}.png   (default out: /big/datasets/geoid_flood_converted_paper)
# SAR: the s1grd "post" file (after the flood), linear sigma0, band 0 = VV, band 1 = VH. GRD as in the paper's main results (Table 2);
#   its held-out results (Table 5) used s1rtc, the authors' loader reads both the same way
#   SNAP (graphs/geoid_flood_paper.xml) does what the authors' loader does: 10 * log10, no speckle filter. Then the dB window to 0..255 (data.VH_WINDOW_DB for VH)
#   No SAR data: NaN or infinite, 0 or below, or above 1000 (as in the authors' loader)
# Label: 1 = permanent water, 2 = flooded water, 255 = outside the mapped area
#   ground_truth.png: 1 and 2 are water. ground_truth_permanent_water.png: only 1 is water (for the optical picture, which is from before the flood)
# Each 1024 x 1024 image gives up to 4 image tiles, an image tile is kept if 95% of its pixels have SAR data and a label
import argparse
import glob
import tempfile
from pathlib import Path
import numpy as np
import tifffile
import common_structure as structuring

TILE = 512
MIN_VALID = 0.95
RAW = Path("/big/datasets/geoid-flood/geoid-flood-heldout")
OUT = Path("/big/datasets/geoid_flood_converted_paper")


# Converts the image tiles of one whole image, image tiles that are done are skipped (unless redo)
def convert_image(job: tuple[Path, Path, bool]) -> None:
    label_tif, out, redo = job
    image = label_tif.name.removesuffix("_label.tif")
    post = sorted(glob.glob(str(label_tif.parent.parent / "s1grd" / f"{image}_s1grd_post_*.tif")))
    if len(post) != 1:
        raise FileNotFoundError(f"{image}: {len(post)} post-event SAR files, expected 1")
    label = tifffile.imread(label_tif)
    sar = tifffile.imread(post[0]) # (H, W, 2)
    sar_nodata = ~np.isfinite(sar).all(axis=-1) | (sar <= 0).any(axis=-1) | (sar > 1e3).any(axis=-1)
    label_nodata = label == 255
    with tempfile.TemporaryDirectory(prefix="geoid_") as tmp:
        snap_in = Path(tmp) / "image.tif" # SNAP cannot read the compressed tif with the 'nan' tag, so it is saved plain
        tifffile.imwrite(snap_in, np.moveaxis(np.nan_to_num(sar), -1, 0).copy(), photometric="minisblack", planarconfig="separate")
        for y in range(0, label.shape[0] - TILE + 1, TILE):
            for x in range(0, label.shape[1] - TILE + 1, TILE):
                tile = np.s_[y:y + TILE, x:x + TILE]
                out_dir = out / f"geoid_{image}_y{y}_x{x}"
                nodata = sar_nodata[tile] | label_nodata[tile]
                permanent = out_dir / "ground_truth_permanent_water.png" # written last, so it marks a finished image tile
                if (permanent.exists() and not redo) or (~nodata).mean() < MIN_VALID:
                    continue
                structuring.convert("geoid_flood_paper", snap_in, out_dir,
                                    water=(label[tile] == 1) | (label[tile] == 2),
                                    sar_nodata=sar_nodata[tile],
                                    label_nodata=label_nodata[tile],
                                    region=f"{x},{y},{TILE},{TILE}",
                                    **structuring.vh_window("geoid_flood"))  # type: ignore[arg-type] # the graph values cannot be named like convert's own options
                structuring.save_ground_truth(label[tile] == 1, nodata, permanent)


def main() -> None:
    p = argparse.ArgumentParser(description="GEOID-Flood held-out images => 512 x 512 PNG image tiles")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="only the first N images, for a test")
    p.add_argument("--redo", action="store_true", help="convert again image tiles that are done (overwrites them)")
    args = p.parse_args()
    images = sorted(args.raw.glob("*/label/*_label.tif"))[:args.limit]
    structuring.run_parallel(convert_image, [(t, args.out, args.redo) for t in images], args.workers)


if __name__ == "__main__":
    main()
