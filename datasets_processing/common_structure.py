# Shared by the three convert_*.py scripts
# Runs a SNAP graph on a tif, then saves the PNGs and the ground truth
# SNAP's pconvert is not used for the PNGs because it changes the contrast of every image
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import tifffile
from numpy.typing import NDArray
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) # data.py is one folder up
from masks import NO_DATA, WATER
from data import ROOT, VH_WINDOW_DB # the project folder, the gray levels of ground_truth.png, the VH windows

GPT = os.environ.get("GPT_PATH") or shutil.which("gpt") or str(Path.home() / "esa-snap/bin/gpt") # SNAP command line tool
GRAPHS = Path(__file__).resolve().parent / "graphs" # graphs/<dataset>.xml
GDAL_NODATA_TAG = 42113 # tif tag that holds the no-data value
GRAPH_TRIES = 3 # SNAP can fail when several start together, so run_graph tries again

# Command line options of the converters
def parse_args(description: str, raw_name: str, out_name: str, workers: int = 4) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--raw", type=Path, default=ROOT / "datasets_download" / "datasets" / raw_name, help="the downloaded dataset")
    p.add_argument("--out", type=Path, default=ROOT / "datasets_processing" / "datasets_converted" / out_name, help="where the PNGs go")
    p.add_argument("--workers", type=int, default=workers, help="how many files are processed at once")
    p.add_argument("--redo", action="store_true", help="convert again images that are done (overwrites them)")
    return p.parse_args()

# Graph values for the VH window of a dataset: dB => (dB + vhOffset) / vhWidth x 255. Written with .0 like every constant in the
# graphs: SNAP's BandMaths does integer division when both sides are whole numbers
def vh_window(dataset: str) -> dict[str, str]:
    low, high = VH_WINDOW_DB[dataset]
    return {"vhOffset": f"{-low:.1f}", "vhWidth": f"{high - low:.1f}"}

# Runs graphs/<graph>.xml with SNAP, params fill the ${...} in the graph, -q 1 = one thread per call
def run_graph(graph: str, **params: str | Path) -> None:
    cmd = [GPT, str(GRAPHS / f"{graph}.xml"), "-q", "1"]
    cmd += [f"-P{k}={v}" for k, v in params.items()]
    for attempt in range(GRAPH_TRIES):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and Path(params["output"]).exists():
            return
        time.sleep(2 + attempt * 3)
    tail = "\n".join((result.stdout + result.stderr).splitlines()[-6:])
    raise RuntimeError(f"gpt failed for {params['input']}:\n{tail}")

# Copies a tif and changes its no-data tag from 'nan' to 'NaN', SNAP cannot read 'nan'
def fix_nan_tag(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)
    with tifffile.TiffFile(src) as tf:
        page = tf.pages[0]
        assert isinstance(page, tifffile.TiffPage) # the first page is a full page, not a frame that repeats an earlier one
        tag = page.tags.get(GDAL_NODATA_TAG)
        offset = tag.valueoffset if tag is not None and tag.value == "nan" else None
    if offset is not None:
        with open(dst, "r+b") as f:
            f.seek(offset)
            f.write(b"NaN\x00")

# Saves VV.png and VH.png, the nodata pixels become black
def save_pngs(tif8: Path, out_dir: Path, nodata: NDArray[np.bool_]) -> None:
    vv, vh = tifffile.imread(tif8)
    vv[nodata] = vh[nodata] = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, img in (("VV", vv), ("VH", vh)):
        Image.fromarray(img).save(out_dir / f"{name}.png")

# Saves the label: 255 = water, 0 = not water, 128 = no data
def save_ground_truth(water: NDArray[np.bool_], nodata: NDArray[np.bool_], path: Path) -> None:
    gt = np.where(water, WATER, 0).astype(np.uint8)
    gt[nodata] = NO_DATA
    Image.fromarray(gt).save(path)

# True if the image is converted already, ground_truth.png is saved last
def is_done(out_dir: Path) -> bool:
    return (out_dir / "ground_truth.png").exists()

# Converts one image: SNAP graph, then the PNGs and the ground truth in out_dir
#   water         True where the label says water
#   sar_nodata  True where the satellite saw nothing, black in the images
#   label_nodata  True where the label is unsure, only the ground truth marks it
#   fix_nan       fix the 'nan' tag first (Sen1Floods11)
#   graph_params  extra values for the graph
def convert(graph: str, src: Path, out_dir: Path, water: NDArray[np.bool_], sar_nodata: NDArray[np.bool_],
            label_nodata: NDArray[np.bool_] | bool = False, fix_nan: bool = False, **graph_params: str | Path) -> None:
    with tempfile.TemporaryDirectory(prefix="snap_") as tmp_name:
        tmp = Path(tmp_name)
        if fix_nan:
            fix_nan_tag(src, tmp / "in.tif")
            src = tmp / "in.tif"
        run_graph(graph, input=src, output=tmp / "out.tif", **graph_params)
        save_pngs(tmp / "out.tif", out_dir, sar_nodata)
    save_ground_truth(water, sar_nodata | label_nodata, out_dir / "ground_truth.png")

# Runs func on every item, `workers` of them at the same time, one failure does not stop the rest
def run_parallel[T](func: Callable[[T], object], items: Sequence[T], workers: int) -> None:
    print(f"{len(items)} to process")

    def guarded(item: T) -> int:
        try:
            func(item)
            return 0
        except Exception as e:
            print(f"FAILED {item}: {e}")
            return 1

    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, f in enumerate(pool.map(guarded, items), 1):
            failed += f
            if i % 50 == 0 or i == len(items):
                print(f"{i}/{len(items)} done", flush=True)
    print(f"finished, {failed} failed")

