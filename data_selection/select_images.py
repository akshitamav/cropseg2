# Picks the test images: 20 per dataset, at random from the test images of each dataset's paper (rules in README.md)
# To run:  python data_selection/select_images.py [dataset]     (with a dataset name, only that dataset is picked again)
#   in:  datasets_processing/datasets_converted/<dataset>/<image>/
#   out: data_selection/data_selected/selected_test.csv, and a copy of every selected image in data_selected/test/ (only for looking at)
import collections
import csv
import glob
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) # data.py is one folder up
from masks import NO_DATA, WATER, box_mean
from data import DATASETS, INPUTS, ROOT, SELECTED, event_of

N = 20 # images per dataset
SEED = 2026
MIN_VALID = 0.95 # the only rule: 95% of the pixels have SAR data and a label (ground_truth.png is not 128 there)
RAW = ROOT / "datasets_download" / "datasets"
COPIES = SELECTED.parent / "test"
# What is copied for each image: the SAR picture, the optical picture, the label, and the optical runs' own label where it differs
COPIED = ("VH.png", "optical_rgb.png", "ground_truth.png", "ground_truth_s2.png", "ground_truth_permanent_water.png")


# Chance that a random water pixel is darker than a random land pixel (1.0 = always). Only written to the csv, not a rule
# None (blank in the csv) if the image has almost no water or almost no land, then there is nothing to compare
def agreement(darkness: NDArray[np.float64], is_water: NDArray[np.bool_]) -> float | None:
    rng = np.random.default_rng(0)
    water, land = darkness[is_water], darkness[~is_water]
    if len(water) < 50 or len(land) < 50:
        return None
    return float((rng.choice(water, 4000)[:, None] > rng.choice(land, 4000)[None, :]).mean())


# Converted images that are in the test set of the dataset's paper
#   Sen1Floods11: flood_test_data.csv (Bolivia, the paper's second test set, is not used)
#   GEOID-Flood: all of the held-out set, the paper's test set for the comparison across datasets
#   S1S2-Water: the image tiles of the whole images whose split is "test"
# The split ("train", "val", "test") of one S1S2-Water whole image, from its metadata file
def split_of(meta: str) -> str:
    with open(meta) as f:
        return str(json.load(f)["properties"]["split"])


def test_images(dataset: str) -> set[str]:
    if dataset == "sen1floods11": # each line is "<image>.tif,<label>.tif"
        lines = (RAW / "sen1floods11/v1.1/splits/flood_handlabeled/flood_test_data.csv").read_text().split()
        return {line.split(",")[0].removesuffix(".tif") for line in lines}
    if dataset == "geoid_flood":
        return {f.name for f in (INPUTS / dataset).iterdir()}
    test_whole_images = {Path(f).parent.name for f in glob.glob(str(RAW / "s1s2_water/*/sentinel12_*_meta.json")) if split_of(f) == "test"}
    return {f.name for f in (INPUTS / dataset).iterdir() if event_of(dataset, f.name) in test_whole_images}


# Share of pixels with data, water share, agreement of the label with the SAR
def measure(folder: Path) -> dict[str, Any]:
    gt = np.asarray(Image.open(folder / "ground_truth.png"))
    vh = np.asarray(Image.open(folder / "VH.png")).astype(float)
    valid = gt != NO_DATA
    is_water = (gt == WATER)[valid]
    return {"valid": valid.mean(), "water": is_water.mean() if valid.any() else 0,
            "auc": agreement(-box_mean(vh, 5)[valid], is_water), "h": gt.shape[0], "w": gt.shape[1]}


# N images at random: one per event first, then a second per event, and so on
def choose(dataset: str, passed: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    rng = random.Random(SEED)
    by_event: collections.defaultdict[str, list[tuple[str, dict[str, Any]]]] = collections.defaultdict(list)
    for item in passed:
        by_event[event_of(dataset, item[0])].append(item)
    events = sorted(by_event)
    for event in events:
        rng.shuffle(by_event[event])
    picks: list[tuple[str, dict[str, Any]]] = []
    for round_ in range(N):
        rng.shuffle(events)
        for event in events:
            if len(picks) < N and round_ < len(by_event[event]):
                picks.append(by_event[event][round_])
    return picks


# Replaces data_selected/test/<dataset>/ with copies of the picked images (files in COPIED that exist), only for looking at
def copy_selected(dataset: str, image_ids: list[str]) -> None:
    shutil.rmtree(COPIES / dataset, ignore_errors=True)
    for image_id in image_ids:
        src, dst = INPUTS / dataset / image_id, COPIES / dataset / image_id
        dst.mkdir(parents=True)
        for name in COPIED:
            if (src / name).exists():
                shutil.copy2(src / name, dst / name)


def main(only: str | None = None) -> None:
    SELECTED.parent.mkdir(exist_ok=True)
    rows: list[list[Any]] = []
    for dataset in ([only] if only else DATASETS):
        in_test = test_images(dataset)
        passed: list[tuple[str, dict[str, Any]]] = []
        for folder in sorted((INPUTS / dataset).iterdir()):
            if folder.name in in_test:
                m = measure(folder)
                if m["valid"] >= MIN_VALID:
                    passed.append((folder.name, m))
        picks = choose(dataset, passed)
        copy_selected(dataset, [i for i, _ in picks])
        print(f"{dataset}: {len(in_test)} test images, {len(passed)} with 95% SAR data and label, {len(picks)} selected from {len({event_of(dataset, i) for i, _ in picks})} events")
        rows += [[dataset, i, m["h"], m["w"], round(m["water"], 3), "" if m["auc"] is None else round(m["auc"], 3)] for i, m in picks]
    if only: # keep the rows of the other datasets, in the DATASETS order (load_samples and the runs follow the file's order)
        with open(SELECTED, newline="") as f:
            rows = [r for r in list(csv.reader(f))[1:] if r[0] != only] + rows
        rows.sort(key=lambda r: DATASETS.index(r[0])) # stable: each dataset keeps its own order
    with open(SELECTED, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "image", "height", "width", "water_share", "sar_agreement_auc"])
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
