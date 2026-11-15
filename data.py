# Where everything is: the test images and their labels, and the saved runs
#   runs/<model>/<method>[_optical_rgb]/<dataset>/<image>/
#       run.json                      what the run was made from: fingerprints of the input, label, prompts and start, the model,
#                                     the mask thresholds, n (see made_with, check)
#       input.png, ground_truth.png   what the model was shown, and the label it is scored on
#       step_N_output.png             the model's picture (water painted in the band's colour, masks.PAINT_COLOR)
#       step_N_mask.png               the mask taken from it (white = water), this is what gets scored
#       step_N_critique.txt           what the critic wrote, for the critic methods
#       scores.csv                    one row per step (step 0 = the zero-shot start of the loop methods), with the model version
#       failures.csv                  zero_shot and oracle_generator: every call that failed (they are retried, the score is the mean of the rest)
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
import numpy as np
from PIL import Image
import masks
from masks import NO_DATA, PAINT_COLOR, WATER, extract_water_mask, mask_image, misalignment, score

ROOT = Path(__file__).resolve().parent # the project folder
INPUTS = ROOT / "datasets_processing" / "datasets_converted" # <dataset>/<image>/{VH,optical_rgb,ground_truth*}.png
RUNS = ROOT / "runs"
RESULTS = ROOT / "results" # tables written by analyze.py
SELECTED = ROOT / "data_selection" / "data_selected" / "selected_test.csv" # the 60 test images


DATASETS = ["sen1floods11", "s1s2_water", "geoid_flood"]
# VH dB window of each dataset (lowest, highest dB), mapped to gray 0..255 in VH.png (datasets_processing/graphs)
# From the SAR alone, no labels: the 1st and 99th percentile of all VH pixels of the dataset's test images, rounded out
# (datasets_processing/vh_windows.py). A gray level is 0.11 to 0.15 dB, and not the same dB in every dataset
VH_WINDOW_DB = {"sen1floods11": (-36, -9), "s1s2_water": (-49, -11), "geoid_flood": (-37, -7)}

OPTICAL = "optical_rgb" # the band name of the optical pictures
BANDS = ("VH", OPTICAL)
# The label of the optical runs: GEOID-Flood's optical picture is from before the flood, so permanent water only.
# S1S2-Water has its own water mask for the Sentinel-2 image. Sen1Floods11 has one label, made from Sentinel-2
OPTICAL_LABEL = {"geoid_flood": "ground_truth_permanent_water.png", "s1s2_water": "ground_truth_s2.png"}
DRY = 0.001 # an image with less water than this share of its pixels counts as "no water" in analyze.py (IoU is a lottery there)

# Methods whose steps are independent calls of the same prompt: their result is the mean over the calls
CALL_METHODS = ("zero_shot", "oracle_generator")


# False for the S1S2-Water whole images whose S1 file is not Int16 (images 31 and 59 are uint16, only 31 is a test image)
# The README gives Int16 dB x 100, the unit of the uint16 files is not given (authors' GitHub issue #15), so they are not used
def s1s2_sar_is_db(s1_img_tif):
    import tifffile
    with tifffile.TiffFile(s1_img_tif) as t:
        return t.pages[0].dtype == np.int16


# Flood event of an image: Sen1Floods11 the event, GEOID-Flood the flood area (EMSR857-1-13 => EMSR857-1), S1S2-Water the whole image
# The unit select_images.py picks per
def event_of(dataset, image_id):
    if dataset == "sen1floods11":
        return image_id.split("_")[0]
    if dataset == "geoid_flood":
        return image_id.split("_")[1].rsplit("-", 1)[0]
    return image_id.split("_")[1]


# Flood of an image, the unit of the statistics: like event_of, but all GEOID-Flood areas of one Copernicus activation are one flood
def flood_of(dataset, image_id):
    event = event_of(dataset, image_id)
    return event.split("-")[0] if dataset == "geoid_flood" else event


@dataclass(frozen=True)
class Sample:
    dataset: str
    image_id: str

    @property
    def folder(self):
        return INPUTS / self.dataset / self.image_id

    # The picture the model sees, as RGB because the models want 3 channels
    def image(self, band="VH"):
        return Image.open(self.folder / f"{band}.png").convert("RGB")

    # The label the band is scored on: 255 water, 0 land, 128 no data
    def ground_truth(self, band="VH"):
        name = OPTICAL_LABEL.get(self.dataset, "ground_truth.png") if band == OPTICAL else "ground_truth.png"
        return np.asarray(Image.open(self.folder / name).convert("L"))

    # Share of the scored pixels that are water
    def water_share(self, band="VH"):
        gt = self.ground_truth(band)
        valid = gt != NO_DATA
        return float((gt[valid] == WATER).mean()) if valid.any() else 0.0


# The selected test images, optionally only one dataset, one image, or the first `limit` of each dataset
def load_samples(dataset=None, image_id=None, limit=None):
    with open(SELECTED, newline="") as f:
        rows = list(csv.DictReader(f))
    samples, count = [], {}
    for row in rows:
        if (dataset and row["dataset"] != dataset) or (image_id and row["image"] != image_id):
            continue
        if limit and count.get(row["dataset"], 0) >= limit:
            continue
        count[row["dataset"]] = count.get(row["dataset"], 0) + 1
        samples.append(Sample(row["dataset"], row["image"]))
    if not samples:
        raise SystemExit(f"no selected image matches dataset={dataset} image={image_id}")
    return samples


# ---------------------------------------------------------------- saved runs

class StaleRun(Exception):
    pass


# Short fingerprint of a picture's pixels, so a run can tell if what it was made from has changed
def fingerprint(picture):
    pixels = np.ascontiguousarray(np.asarray(picture))
    return hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()[:16]


def run_dir(method, band, sample, model=None):
    import llm
    folder = method if band == "VH" else f"{method}_{band}"
    return RUNS / (model or llm.model_name()) / folder / sample.dataset / sample.image_id


# Rows of a scores.csv, empty if there is none
def read_rows(folder):
    path = folder / "scores.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# The row that is a method's result, for the methods that are not in CALL_METHODS
#   voting: its only step. The oracle crop and paste method rolls a worse step back, so it ends on its best step. The others: the last step
def result_row(method, rows):
    if method.startswith("generator_vs_oracle_critic_with_crop_and_paste"):
        return max(rows, key=lambda r: float(r["iou"]))
    return rows[0] if method.startswith("voting") else rows[-1]


# What a run depends on now: the input, the label, the paint colour
@cache
def current_inputs(sample, band):
    return {"input": fingerprint(sample.image(band)), "truth": fingerprint(sample.ground_truth(band)), "color": PAINT_COLOR[band]}


# How a run is made: the model, the two mask thresholds, a fingerprint of the exact prompts (methods.prompt_fingerprint), and the
# settings that can change THIS run's result (so changing a crop setting does not make a zero-shot run stale)
def made_with(method, band, sample, model=None):
    import llm
    import methods
    model = model or llm.model_name()
    settings = {}
    if method != "voting": # voting makes no call
        settings.update(max_side=llm.MAX_SIDE, max_aspect_change=llm.MAX_ASPECT_CHANGE)
        if model.startswith("claude-"): # only Claude answers with outlines (any Claude model, not only the default)
            settings["outline_note"] = hashlib.sha256(llm.OUTLINE_NOTE.encode()).hexdigest()[:16]
    if "crop_and_paste" in method:
        settings.update(crop_margin=methods.CROP_MARGIN, crop_min_side=methods.MIN_SIDE, crop_send_side=methods.SEND_SIDE)
    return {"model": model, "thresholds": list(masks.THRESHOLDS[masks.PAINT_COLOR[band]]),
            "prompts": methods.prompt_fingerprint(method, band, sample.dataset), "settings": settings}


# Versions of the packages a run used: recorded in run.json for the paper, not compared (an upgrade alone does not make a run stale)
def library_versions():
    from importlib.metadata import PackageNotFoundError, version
    names = ["numpy", "pillow", "langchain-core", "langchain-google-genai", "langchain-openai", "langchain-anthropic"]
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


# Fingerprints of the zero-shot picture the loop methods start from, and of the zero-shot masks voting counts
def zero_shot_start(band, sample, model=None):
    path = run_dir("zero_shot", band, sample, model) / "step_1_output.png"
    return fingerprint(Image.open(path).convert("RGB")) if path.exists() else None


def zero_shot_votes(band, sample, model=None):
    folder = run_dir("zero_shot", band, sample, model)
    return [fingerprint(Image.open(folder / f"step_{r['step']}_mask.png")) for r in read_rows(folder)]


# Why a saved run no longer matches what it would be made from today, or None if it does
# A run without run.json, or whose run.json lacks a key (made by older code), counts as stale: what it was made with is unknown
def check(folder, sample, band, method, model=None, ignore=()):
    path = folder / "run.json"
    if not path.exists():
        return "it has no run.json (made by older code)"
    made = json.loads(path.read_text())
    if "n" not in made: # every method records it (calls, cycles, or the number of votes)
        return "its run.json does not record n (made by older code)"
    for key, now in {**current_inputs(sample, band), **made_with(method, band, sample, model)}.items():
        if key in ignore:
            continue
        if key not in made:
            return f"its run.json does not record the {key} (made by older code)"
        if made[key] != now:
            return f"its {key} changed since the run"
    if "start" in made and made["start"] != zero_shot_start(band, sample, model):
        return "zero-shot call 1, its start, changed since the run"
    if "votes" in made and made["votes"] != zero_shot_votes(band, sample, model):
        return "the zero-shot calls it counts changed since the run"
    return None


# The mask of one step (read from the model's picture, or given) and its scores, rounded as saved in scores.csv, with the shift of
# the picture against the input (blank without a picture, or when almost all of it is painted and the shift cannot be measured)
def measured(input_picture, gt, color, painted=None, mask=None):
    shift = ""
    if painted is not None:
        mask = extract_water_mask(input_picture, painted, color=color)
        shift = misalignment(input_picture, painted, color)
        shift = "" if np.isnan(shift) else round(shift, 1)
    scores = {k: round(v, 4) if isinstance(v, float) else v for k, v in score(gt, mask).items()}
    return mask, {**scores, "shift_px": shift}


def write_rows(folder, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row)) # older rows can miss a column (n_both, shift_px)
    with open(folder / "scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


# Reads the saved pictures of a zero_shot or oracle_generator run again with the mask reader in use (masks.THRESHOLDS): masks,
# scores and shifts are made again, run.json records the thresholds. No call, no cost. Each of their calls stands alone, so this is
# what the run would have scored. Not for loop methods: their later steps depended on the masks the critic saw, run them again
# Refused if the run is stale for any other reason than the thresholds
def reread(method, band, sample, model=None):
    if method not in CALL_METHODS:
        raise ValueError(f"{method}: only zero_shot and oracle_generator can be read again, a loop method must be run again")
    folder = run_dir(method, band, sample, model)
    rows = read_rows(folder)
    if not rows:
        raise FileNotFoundError(f"no saved run in {folder}")
    if problem := check(folder, sample, band, method, model, ignore=("thresholds",)):
        raise StaleRun(f"cannot be read again, it is stale for another reason: {problem}")
    # Everything is read and scored first: a missing or broken picture stops it before anything is written
    picture, gt, color = sample.image(band), sample.ground_truth(band), PAINT_COLOR[band]
    masks_now = []
    for row in rows:
        painted = Image.open(folder / f"step_{row['step']}_output.png")
        painted.load()
        mask, scores = measured(picture, gt, color, painted)
        masks_now.append(mask)
        row.update(scores)
    for row, mask in zip(rows, masks_now):
        mask_image(mask).save(folder / f"step_{row['step']}_mask.png")
    write_rows(folder, rows)
    # run.json last: until it records the new thresholds the run counts as stale, so a stop in between is never mixed in unnoticed
    path = folder / "run.json"
    made = json.loads(path.read_text())
    path.write_text(json.dumps({**made, "thresholds": made_with(method, band, sample, model)["thresholds"]}, indent=1))
    return rows


# Saves what a method does on one image and scores every step
#   resume=True keeps the saved steps (refused if the run no longer matches its inputs). Otherwise the old steps are deleted
#   depends: what else the run is made from (start, votes), kept in run.json for check()
class Run:
    def __init__(self, method, band, sample, resume=False, depends=None):
        import llm
        self.llm = llm
        self.dir = run_dir(method, band, sample)
        self.input, self.gt, self.color = sample.image(band), sample.ground_truth(band), PAINT_COLOR[band]
        self.rows = read_rows(self.dir) if resume else []
        if self.rows and (problem := check(self.dir, sample, band, method)):
            raise StaleRun(f"the saved steps cannot be continued: {problem}. Run again with --redo")
        if not resume and self.dir.exists():
            for old in [*self.dir.glob("step_*"), self.dir / "scores.csv", self.dir / "failures.csv"]:
                old.unlink(missing_ok=True)
        self.dir.mkdir(parents=True, exist_ok=True)
        made = {**current_inputs(sample, band), **made_with(method, band, sample), **(depends or {}), "libraries": library_versions()}
        (self.dir / "run.json").write_text(json.dumps(made, indent=1))
        self.input.save(self.dir / "input.png")
        Image.fromarray(self.gt).save(self.dir / "ground_truth.png")

    # Saves and scores one step: give the model's picture (`painted`) or a finished `mask`
    def add(self, step, painted=None, mask=None, text=None, note=""):
        if painted is not None:
            painted.save(self.dir / f"step_{step}_output.png")
        mask, scores = measured(self.input, self.gt, self.color, painted, mask)
        mask_image(mask).save(self.dir / f"step_{step}_mask.png")
        if text is not None:
            (self.dir / f"step_{step}_critique.txt").write_text(text)
        shift = scores["shift_px"]
        self.rows.append({"step": step, **scores, "model_version": self.llm.last_model_version, "reply": self.llm.last_reply, "note": note})
        reply = self.llm.last_reply
        self.llm.last_model_version = self.llm.last_reply = "" # so a step without a call (a start, a vote, a failed call) does not inherit them
        print(f"    step {step}: IoU {scores['iou']:.3f}  (precision {scores['precision']:.2f}, recall {scores['recall']:.2f})"
              + (f"  shift {shift} px" if shift else "") + (f"  reply {reply}" if reply else ""))
        write_rows(self.dir, self.rows) # after every step, so a crash keeps what is done

    # Saves an extra picture
    def save(self, name, picture):
        picture.save(self.dir / name)

    # Adds a failed call to failures.csv (call methods: the call is retried later, so it leaves no row in scores.csv)
    def log_failure(self, call, error):
        path = self.dir / "failures.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["call", "time", "error"])
            writer.writerow([call, datetime.now().isoformat(timespec="seconds"), f"{type(error).__name__}: {error}"])


# Number of failed calls a run logged (failures.csv), 0 if none
def failed_calls(folder):
    path = folder / "failures.csv"
    if not path.exists():
        return 0
    with open(path, newline="") as f:
        return len(list(csv.DictReader(f)))


# The n a run was started for (run.json): calls of a call method, cycles of a loop method. None if not recorded
def planned_n(folder):
    path = folder / "run.json"
    return json.loads(path.read_text()).get("n") if path.exists() else None


# Number of saved steps a finished run has: the call methods n calls, voting 1, the loop methods step 0 plus n cycles
def steps_wanted(method, n):
    return n if method in CALL_METHODS else 1 if method == "voting" else n + 1


# Whether a run is finished, and why not or why it is left alone: (finished, message or None)
#   A run that no longer matches its inputs is left alone (it would cost calls to redo), except voting, which is free
#   A loop run with another number of cycles than --n is left alone too: its result would be a different method
def status(method, band, sample, n):
    folder = run_dir(method, band, sample)
    rows = read_rows(folder)
    if not rows:
        return False, None
    problem = check(folder, sample, band, method)
    if problem:
        return (False, f"stale ({problem}), made again") if method == "voting" else (True, f"stale ({problem}), skipped: use --redo")
    have, wanted = len(rows), steps_wanted(method, n)
    if method in CALL_METHODS or method == "voting":
        return have >= wanted, None
    made_for = planned_n(folder) # always there: check() calls a run.json without n stale
    if made_for != n: # a finished or stopped run of another length: redoing it would pay for every call again
        return True, f"was run with --n {made_for}, not {n}, skipped: use --redo to run it with {n}"
    return have == wanted, None # a stopped run with this n starts again
