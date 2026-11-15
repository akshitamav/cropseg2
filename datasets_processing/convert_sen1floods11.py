# Sen1Floods11 hand-labeled images => PNGs (446 images, already 512 x 512)
# To run:  python datasets_processing/convert_sen1floods11.py
#   in:  datasets_download/datasets/sen1floods11/v1.1/data/flood_events/HandLabeled/{S1Hand,LabelHand}/<image>.tif
#   out: datasets_processing/datasets_converted/sen1floods11/<image>/{VV,VH,ground_truth}.png
# SAR: dB values, band 0 = VV, band 1 = VH, NaN = no data. Label: 1 = water, 0 = land, -1 = the labeler was unsure (no data)
from pathlib import Path
import numpy as np
import tifffile
import common_structure as structuring


# Converts one image, skipped if it is done (unless redo)
def convert_image(job: tuple[Path, Path, Path, bool]) -> None:
    s1_tif, label_tif, out_dir, redo = job
    if structuring.is_done(out_dir) and not redo:
        return
    sar = tifffile.imread(s1_tif)
    label = tifffile.imread(label_tif)
    structuring.convert("sen1floods11", s1_tif, out_dir,
                        water=label == 1,
                        sar_nodata=np.isnan(sar).any(axis=0),
                        label_nodata=label == -1,
                        fix_nan=True, # SNAP cannot read the 'nan' no-data tag of these files
                        **structuring.vh_window("sen1floods11"))


def main() -> None:
    args = structuring.parse_args("Sen1Floods11 hand-labeled images => PNGs", "sen1floods11", "sen1floods11")
    s1_files = sorted(args.raw.glob("**/HandLabeled/S1Hand/*_S1Hand.tif"))
    jobs = [(s1, s1.parents[1] / "LabelHand" / s1.name.replace("S1Hand", "LabelHand"), args.out / s1.stem, args.redo)
            for s1 in s1_files]
    structuring.run_parallel(convert_image, jobs, args.workers)


if __name__ == "__main__":
    main()
