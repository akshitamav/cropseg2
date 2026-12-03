# Everything that reads the saved runs. No model is called, no API key or LangChain is needed
# To run:  python analyze.py <what> [--model M] [--band VH|optical_rgb]
#   summary     mean and pooled water IoU of every method per dataset, paired against zero-shot   => results/summary.csv
#   paired      loop methods and voting against zero-shot: 95% interval by flood and sign test
#   thresholds  how the zero-shot and oracle_generator scores move with the two mask thresholds => results/threshold_sensitivity.csv
#   baseline    no-model baselines on the SAR pictures: Otsu and fixed dB thresholds              => results/baseline.csv
#   gallery     every method side by side per image, with every score                            => results_gallery/
# Only runs that still match their inputs are read (data.check), the others are counted and named
import argparse
import csv
import math
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from llm import MODELS
import data
from data import (CALL_METHODS, DATASETS, DRY, OPTICAL, ROOT, VH_WINDOW_DB, Row, Sample, check, flood_of, load_samples,
                  failed_calls, planned_n, read_rows, result_row, run_dir)
from masks import PAINT_COLOR, Thresholds, box_mean, extract_water_mask, ground_truth_picture, overlay, score, thresholds_for
from methods import LOOP_METHODS, METHODS

RESULTS: Path = data.RESULTS # the folder the tables go to (selftest.py points it elsewhere)


# ---------------------------------------------------------------- reading the runs

# The result of one method on one image
class Result:
    def __init__(self, method: str, sample: Sample, rows: list[Row], folder: Path) -> None:
        self.sample, self.rows = sample, rows
        self.start: float | None
        self.noop: float | None
        self.refused: float | None
        ious = [float(r["iou"]) for r in rows]
        if method in CALL_METHODS: # every call is a new draw, so the mean is the fair number, and all calls are pooled
            self.iou, self.used, self.start, self.n = float(np.mean(ious)), rows, None, len(rows)
        else:
            self.used = [result_row(method, rows)]
            self.iou, self.start = float(self.used[0]["iou"]), ious[0]
            self.n = (planned_n(folder) or 0) if method == "voting" else len(rows) - 1 # votes (run.json), or cycles
            self.start = None if method == "voting" else self.start
        self.best = max(ious) # picked with the ground truth, a ceiling
        loop = method not in CALL_METHODS and method != "voting"
        notes = [r.get("note", "") for r in rows[1:]] if loop else [] # the loop steps: how many changed nothing, and why
        self.noop = sum("nothing changed" in t for t in notes) / len(notes) if notes else None
        self.refused = sum("refused" in t for t in notes) / len(notes) if notes else None
        # failed model calls: call methods log them in failures.csv, loop methods note them on the step
        self.failed = failed_calls(folder) if method in CALL_METHODS else sum("call failed" in t for t in notes)

# Why a run is not finished, or None: a run that stopped part way is not a result
#   call methods: fewer calls than the n it was started for; loop methods: another number of cycles than its n
def unfinished(method: str, folder: Path, rows: list[Row]) -> str | None:
    if method == "voting":
        return None
    planned = planned_n(folder) # always there: check() calls a run.json without n stale
    assert planned is not None, f"{folder}: run.json has no n"
    if method in CALL_METHODS:
        return f"has {len(rows)} of its {planned} calls" if len(rows) < planned else None
    return f"has {len(rows) - 1} of its {planned} cycles" if len(rows) - 1 != planned else None


# {method: {sample: Result}} of one model and band, and the runs left out because they are stale
# Runs that stopped part way are left out too, and named
def load_results(model: str, band: str) -> dict[str, dict[Sample, Result]]:
    results: dict[str, dict[Sample, Result]] = {}
    stale: list[str] = []
    for method in METHODS:
        label = data.method_label(model, method)
        for sample in load_samples():
            folder = run_dir(method, band, sample, label)
            rows = read_rows(folder)
            if not rows:
                continue
            if problem := check(folder, sample, band, method, label) or unfinished(method, folder, rows):
                stale.append(f"{method} {sample.image_id}: {problem}")
                continue
            results.setdefault(method, {})[sample] = Result(method, sample, rows, folder)
    for line in stale:
        print(f"  left out: {line}")
    return results


# Water in both and water in either of a scores.csv row. Rows from before n_both: worked out from the rounded IoU
def overlap(row: Row) -> tuple[int, int]:
    n_pred, n_truth, iou = int(row["n_pred"]), int(row["n_truth"]), float(row["iou"])
    both = int(row["n_both"]) if row.get("n_both") not in (None, "") else round(iou * (n_pred + n_truth) / (1 + iou))
    return both, n_pred + n_truth - both


def pooled(rows: list[Row]) -> float:
    pairs = [overlap(r) for r in rows]
    both, either = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    return both / either if either else 1.0


def mean(values: Iterable[float | None], digits: int = 3) -> str:
    kept = [v for v in values if v is not None]
    return f"{np.mean(kept):.{digits}f}" if kept else "-"


def models_and_bands(args: argparse.Namespace) -> list[tuple[str, str]]:
    # all real models; the fake model's test runs only when asked for (--model fake), so they never end up in a table
    runs = data.RUNS # read now, not at import: a redirected data.RUNS (selftest.py) is followed
    if args.model:
        models = [args.model]
    else:
        names = sorted(p.name for p in runs.iterdir() if p.is_dir() and p.name.split("@")[0] != "fake") if runs.exists() else []
        # a generator-only label is covered by its critic runs (they read it too): do not list it twice
        covered = {name.split("@", 1)[0] for name in names if "@" in name}
        models = [name for name in names if "@" in name or name not in covered]
    return [(m, b) for m in models for b in ([args.band] if args.band else ("VH", OPTICAL))]


# ---------------------------------------------------------------- summary

# Per model, band, dataset and method, on the SAME images: those that every method listed has finished (paired by image)
#   images  the images in common. own = the images this method has (more than images: another method is behind)
#   n       calls or cycles ("mixed" = runs with different --n, do not compare them)
#   start   the loop methods' step 0 (zero-shot call 1). result = the method's result (call methods: the mean over the calls)
#   best    the best step, picked with the ground truth (a ceiling). pooled = IoU of all pixels of all images added up
#   wet     mean IoU over the images with at least DRY water: on the others one stray pixel moves IoU between 0 and 1
#   vs_zero mean of (result - zero-shot). For voting: voting minus the mean single call
#   noop    share of the loop steps that changed nothing (a failed call, an unreadable or refused box); refused = refused boxes only
#   failed  failed model calls over the images (call methods: failures.csv, retried; loop methods: steps noted "call failed")
#   dry     on the images with less than DRY water: mean share of the image painted as water (0 = right)
def summary(args: argparse.Namespace) -> None:
    out: list[list[Any]] = []
    header = ["model", "band", "dataset", "method", "images", "own", "n", "start", "result", "best", "pooled", "wet", "vs_zero",
              "noop", "refused", "failed", "dry"]
    for model, band in models_and_bands(args):
        results = load_results(model, band)
        for dataset in DATASETS:
            mine = {m: {s: x for s, x in by.items() if s.dataset == dataset} for m, by in results.items()}
            mine = {m: by for m, by in mine.items() if by}
            if not mine:
                continue
            common = set.intersection(*(set(by) for by in mine.values()))
            behind = [m for m, by in mine.items() if len(by) == min(len(b) for b in mine.values())]
            left = sorted(x.image_id for x in load_samples(dataset) if x not in common) # also those no method has: named, not just counted
            if left:
                print(f"  {model} {band} {dataset}: compared on the {len(common)} images all methods have; fewest: {', '.join(behind)}; "
                      f"left out ({len(left)}): {', '.join(left)}")
            zero = mine.get("zero_shot", {})
            for method, by in mine.items():
                r = [by[s] for s in sorted(common, key=lambda s: s.image_id)]
                if not r:
                    continue
                ns = {x.n for x in r}
                wet = [x.iou for x in r if x.sample.water_share(band) >= DRY]
                dry = [np.mean([float(u["painted_share"]) for u in x.used]) for x in r if x.sample.water_share(band) < DRY]
                pairs = [x.iou - zero[x.sample].iou for x in r] if zero and method != "zero_shot" else []
                out.append([model, band, dataset, method, len(r), len(by), "mixed" if len(ns) > 1 else (ns.pop() or "-"),
                            mean([x.start for x in r]), mean([x.iou for x in r]), mean([x.best for x in r]),
                            f"{pooled([u for x in r for u in x.used]):.3f}", mean(wet), mean(pairs) if pairs else "-",
                            mean([x.noop for x in r], 2), mean([x.refused for x in r], 2), sum(x.failed for x in r), mean(dry)])
    if not out:
        raise SystemExit("no results yet, run something with run.py first")
    widths = [max(len(str(row[i])) for row in [header, *out]) + 2 for i in range(len(header))]
    for row in [header, *out]:
        print("".join(f"{str(v):<{w}}" for v, w in zip(row, widths)))
    print(f"\nwet / dry: at least / less than {DRY:.1%} of the scored pixels are water. 'mixed' n: rerun with one --n before comparing")
    write_csv(RESULTS / "summary.csv", header, out)


def write_csv(path: Path, header: list[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"saved {path}")


# ---------------------------------------------------------------- paired tests

# Mean of a - b over the images, its 95% bootstrap interval and a two-sided sign test
# Images of one flood are not independent (data.flood_of), so each bootstrap draw takes whole floods, with replacement.
# The sign test counts single images, so its p is too small when a flood has several images. No correction for the number of tests
def paired_test(name: str, a: Sequence[float], b: Sequence[float], samples: list[Sample]) -> None:
    d = np.asarray(a) - np.asarray(b)
    floods = [(s.dataset, flood_of(s.dataset, s.image_id)) for s in samples]
    keys = sorted(set(floods))
    sums = np.array([d[[f == k for f in floods]].sum() for k in keys])
    counts = np.array([floods.count(k) for k in keys])
    draws = np.random.default_rng(0).integers(0, len(keys), size=(10000, len(keys)))
    lo, hi = np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
    better, worse = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    n = better + worse
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2 ** n) if n else 1
    print(f"  {name:<46} {d.mean():+.3f}  95% by flood [{lo:+.3f}, {hi:+.3f}]  better {better} worse {worse}  sign p={p:.3f}")


# Results picked with the ground truth (the oracle crop and paste method ends on its best step): a ceiling. Every comparison of
# one is printed as a number only, without an interval or a test. The other oracle methods are not picked with the truth: their
# result is their last step, so testing them answers a real question (does feedback that knows the answer help?)
PICKED_WITH_TRUTH = ("generator_vs_oracle_critic_with_crop_and_paste",)
# Sensitivity check, fixed before any run (2026-11-12): the main test keeps every image, because leaving out images where calls
# failed would leave out the hard ones. Each loop method's tests are repeated without the images where at least this share of the
# loop steps had a failed model call, and printed next to the main result
FAILED_SHARE_LIMIT = 0.5


def compare(name: str, a: Sequence[float], b: Sequence[float], samples: list[Sample], test: bool) -> None:
    if test:
        paired_test(name, a, b, samples)
    else:
        print(f"  {name:<46} {np.mean(np.subtract(a, b)):+.3f}  (picked with the truth: a ceiling, no test)")


def started(result: Result) -> float:
    assert result.start is not None, "a loop method has its step 0"
    return result.start


def paired(args: argparse.Namespace) -> None:
    for model, band in models_and_bands(args):
        results = load_results(model, band)
        zero = results.get("zero_shot", {})
        print(f"\n===== {model} {band}")
        for method in ["voting", *LOOP_METHODS]:
            mine = results.get(method, {})
            samples = [s for s in load_samples() if s in mine and s in zero]
            if len(samples) < 2:
                print(f"\n{method}: {len(samples)} image(s) with both this method and zero-shot, skipped")
                continue
            test = not method.startswith(PICKED_WITH_TRUTH)
            res = [mine[s].iou for s in samples]
            zs = [zero[s].iou for s in samples]
            floods = len({(s.dataset, flood_of(s.dataset, s.image_id)) for s in samples})
            print(f"\n{method} ({len(samples)} images, {floods} floods): zero-shot {np.mean(zs):.3f}  result {np.mean(res):.3f}")
            compare("result minus zero-shot (mean of the calls)", res, zs, samples, test)
            if method == "voting":
                continue
            compare("result minus its own start (zero-shot call 1)", res, [started(mine[s]) for s in samples], samples, test)
            voted = [s for s in samples if s in results.get("voting", {})]
            if len(voted) >= 2:
                compare(f"result minus majority vote ({len(voted)} images)", [mine[s].iou for s in voted],
                        [results["voting"][s].iou for s in voted], voted, test)
            compare("best step minus zero-shot (uses the truth)", [mine[s].best for s in samples], zs, samples, False)
            failed = [mine[s].failed for s in samples]
            print(f"  failed model calls: {sum(failed)} loop steps, on {sum(f > 0 for f in failed)} of {len(samples)} images")
            kept = [s for s in samples if mine[s].failed < FAILED_SHARE_LIMIT * mine[s].n]
            if len(kept) < len(samples) and len(kept) >= 2:
                compare(f"sensitivity: minus zero-shot, without {len(samples) - len(kept)} image(s) where >= {FAILED_SHARE_LIMIT:.0%} "
                        "of steps failed", [mine[s].iou for s in kept], [zero[s].iou for s in kept], kept, test)
            for dataset in DATASETS:
                ix = [i for i, s in enumerate(samples) if s.dataset == dataset]
                if ix:
                    print(f"    {dataset:<14} result minus zero-shot {np.mean([res[i] - zs[i] for i in ix]):+.3f} ({len(ix)} images)")


# ---------------------------------------------------------------- threshold sensitivity

# (bluer_by, blue_by) of one model and paint colour: one threshold moved at a time around the one in use (masks.THRESHOLDS), the other kept,
# so the one in use is always in. Blue has no channel rule (blue_by None), so only bluer_by moves
def settings(model: str, color: str) -> Sequence[Thresholds]:
    bluer_by, blue_by = thresholds_for(model, color)
    if blue_by is None:
        return [(bluer_by + d, None) for d in (-5, 0, 5, 10, 15)]
    return [(bluer_by + d, blue_by) for d in (-10, -5, 0, 5, 10)] + [(bluer_by, blue_by + d) for d in (-5, 5)]


# Only zero_shot and oracle_generator: their calls do not depend on earlier masks. In a loop method the critic saw masks made at
# the thresholds in use on every step, so masking its last picture again at other thresholds is not what that loop would have done.
# Report this table, do not pick thresholds from it: it is the test set
def thresholds(args: argparse.Namespace) -> None:
    out: list[list[Any]] = []
    mismatches, compared = 0, 0
    for model, band in models_and_bands(args):
        used = thresholds_for(model, PAINT_COLOR[band])
        if used not in settings(model, PAINT_COLOR[band]): # else the check below would compare nothing and say 0
            raise SystemExit(f"the {model} {band} sweep must include the thresholds the runs use, {used}")
        results = load_results(model, band)
        for method in CALL_METHODS:
            for sample, r in results.get(method, {}).items():
                folder = run_dir(method, band, sample, data.method_label(model, method))
                original = Image.open(folder / "input.png").convert("RGB")
                gt = sample.ground_truth(band)
                color = PAINT_COLOR[band]
                painted = [Image.open(folder / f"step_{row['step']}_output.png") for row in r.rows]
                for setting in settings(model, color):
                    scores = [score(gt, extract_water_mask(original, p, color, setting)) for p in painted]
                    if setting == used:
                        mismatches += sum(abs(s["iou"] - float(row["iou"])) > 1e-3 for s, row in zip(scores, r.rows))
                        compared += len(scores)
                    out.append([model, band, method, sample.dataset, *setting, sample.image_id, np.mean([s["iou"] for s in scores])])
    if not out:
        raise SystemExit("no zero_shot or oracle_generator runs yet")
    header = ["model", "band", "method", "dataset", "bluer_by", "blue_by", "images", "mean_iou"]
    table: dict[tuple[Any, ...], list[float]] = {}
    for model, band, method, dataset, a, b, _, iou in out:
        table.setdefault((model, band, method, dataset, a, b), []).append(iou)
    rows = [[*k, len(v), round(float(np.mean(v)), 4)] for k, v in sorted(table.items())]
    for row in rows:
        print("  ".join(str(v) for v in row) + ("   <= used in the runs" if tuple(row[4:6]) == thresholds_for(row[0], PAINT_COLOR[row[1]]) else ""))
    write_csv(RESULTS / "threshold_sensitivity.csv", header, rows)
    print(f"check: {mismatches} of {compared} saved scores differ from the scores at the thresholds in use (should be 0)")


# ---------------------------------------------------------------- no-model baselines

FIXED_DB = (-18, -20, -22, -24) # from the range used in the literature, all shown, none picked or tuned on the test images


# Otsu threshold: the gray level that best splits the pixels into a dark and a bright group (class 0 = levels <= the threshold)
def otsu(values: NDArray[np.int_]) -> int:
    hist = np.bincount(values, minlength=256).astype(float)
    n, weight, total = hist.sum(), np.cumsum(hist), np.cumsum(hist * np.arange(256))
    between = (total[-1] * weight - total * n) ** 2 / np.maximum(weight * (n - weight), 1e-9)
    return int(np.argmax(between))


# Scores of every baseline on one VH picture (masks.score). The thresholds use only the picture, the label only scores
# Black = no SAR data or water darker than the window: Otsu picks its threshold without the black pixels, all baselines call black water
# smoothed: mean over 5 x 5 pixels with SAR data first, so speckle does not make single dark pixels
def baseline_scores(sample: Sample, smoothed: bool) -> dict[str, dict[str, Any]]:
    pic = np.asarray(sample.image("VH").convert("L")).astype(float)
    has_sar = pic > 0
    if smoothed:
        pic = np.where(has_sar, box_mean(pic * has_sar, 5) / np.maximum(box_mean(has_sar.astype(float), 5), 1e-9), 0)
    gt, gray = sample.ground_truth(), pic.round().astype(int)
    scores = {"otsu": score(gt, gray <= otsu(gray[has_sar]))}
    low, high = VH_WINDOW_DB[sample.dataset] # VH.png maps low..high dB to 0..255
    for db in FIXED_DB:
        scores[f"vh_{db}dB"] = score(gt, pic < (db - low) / (high - low) * 255)
    return scores


# Per dataset: mean IoU, pooled IoU and the mean IoU on the images with at least DRY water, as in summary
def baseline(args: argparse.Namespace) -> None:
    samples = load_samples()
    results = {(s, smoothed): baseline_scores(s, smoothed) for s in samples for smoothed in (False, True)}
    names = list(next(iter(results.values())))
    out: list[list[Any]] = []
    for name in names:
        for smoothed in (False, True):
            for dataset in DATASETS:
                mine = [(s, results[(s, smoothed)][name]) for s in samples if s.dataset == dataset]
                both, either = sum(r["n_both"] for _, r in mine), sum(r["n_pred"] + r["n_truth"] - r["n_both"] for _, r in mine)
                wet = [r["iou"] for s, r in mine if s.water_share() >= DRY]
                out.append([name, smoothed, dataset, len(mine), round(float(np.mean([r["iou"] for _, r in mine])), 3),
                            round(both / either if either else 1.0, 3), round(float(np.mean(wet)), 3) if wet else "-"])
    header = ["baseline", "smoothed", "dataset", "images", "mean", "pooled", "wet"]
    for row in [header, *out]:
        print("".join(f"{str(v):<14}" for v in row))
    write_csv(RESULTS / "baseline.csv", header, out)


# ---------------------------------------------------------------- gallery

GALLERY = ROOT / "results_gallery"
CAPTIONS: dict[str, str] = {
    "zero_shot": "Zero-shot, call 1 shown, IoU = mean of {n} calls",
    "voting": "Majority vote of the zero-shot calls",
    "self_refine": "Self-refine: the model fixes its own attempt ({n} rounds)",
    "generator_vs_critic": "Critic writes feedback, generator repaints ({n} rounds)",
    "generator_vs_critic_with_crop_and_paste": "Critic names a box, crop repainted and pasted ({n} rounds)",
    "generator_vs_oracle_critic": "Oracle critic sees the truth, writes one fix ({n} rounds, ceiling)",
    "generator_vs_oracle_critic_with_crop_and_paste": "Oracle critic names a box, crop pasted, best step ({n} rounds, ceiling)",
    "oracle_generator": "Generator shown the true mask, call 1 shown, IoU = mean of {n} calls (ceiling)",
}
PANEL, CAPTION, COLUMNS = 300, 66, 5
GALLERY_README = """results_gallery/<band>/<dataset>/<image>/
  00_side_by_side.png   start here: the input, the label, and what each method found, IoU under each
  01_input.png          what the model was shown
  02_label.png          the label it is scored on. White = water, black = land, gray = no data (not counted)
  03_ and up            the water each method found, in our colour on the input
  scores.txt            IoU, precision and recall of every method
scores.csv: every image and method with all scores. scores_table.md: the water IoU of each method per image
Methods with "oracle" see the truth, so they are ceilings and cannot be used on a new image. The raw steps are in runs/
"""


def montage(panels: list[tuple[Image.Image, str]]) -> Image.Image:
    font = ImageFont.load_default(size=13)
    pictures = [p.resize((PANEL, round(PANEL * p.height / p.width)), Image.Resampling.LANCZOS) for p, _ in panels]
    cell = max(p.height for p in pictures) + CAPTION
    sheet = Image.new("RGB", (COLUMNS * PANEL, -(-len(panels) // COLUMNS) * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (picture, (_, caption)) in enumerate(zip(pictures, panels)):
        x, y = (i % COLUMNS) * PANEL, (i // COLUMNS) * cell
        sheet.paste(picture, (x, y))
        lines, line = [], ""
        for word in caption.split():
            if draw.textlength(f"{line} {word}", font=font) > PANEL - 8 and line:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        for j, text in enumerate([*lines, line][:4]):
            draw.text((x + 4, y + picture.height + 3 + j * 15), text, fill="black", font=font)
    return sheet


def gallery(args: argparse.Namespace) -> None:
    model = args.model or MODELS["gemini"]
    for band in [args.band] if args.band else ("VH", OPTICAL):
        shutil.rmtree(GALLERY / band, ignore_errors=True) # only the band being rebuilt
        results = load_results(model, band)
        if not results:
            continue
        table: list[dict[str, Any]] = []
        found = [m for m in METHODS if m in results]
        for sample in load_samples():
            folder = GALLERY / band / sample.dataset / sample.image_id
            folder.mkdir(parents=True)
            picture, truth = sample.image(band), ground_truth_picture(sample.ground_truth(band))
            picture.save(folder / "01_input.png")
            truth.save(folder / "02_label.png")
            panels = [(picture, f"Input ({band})"), (truth, "Label (white = water, gray = no data)")]
            lines = [f"{sample.dataset} / {sample.image_id} / {band}", ""]
            for number, method in enumerate(found, 3):
                r = results[method].get(sample)
                if r is None:
                    continue
                step = r.rows[0]["step"] if method in CALL_METHODS else r.used[0]["step"]
                n = len(r.rows) if method in CALL_METHODS else r.n
                caption = CAPTIONS[method].format(n=n)
                mask = np.asarray(Image.open(run_dir(method, band, sample, data.method_label(model, method)) / f"step_{step}_mask.png")) > 127
                shown = overlay(picture, mask, PAINT_COLOR[band])
                shown.save(folder / f"{number:02d}_{method}.png")
                panels.append((shown, f"{caption}. IoU {r.iou:.2f}"))
                keys = [k for k in r.rows[0] if k not in ("step", "note", "shift_px", "model_version", "reply")] # numeric columns only
                values = {k: np.nanmean([float(u[k]) for u in r.used if u.get(k) not in (None, "")] or [np.nan]) for k in keys}
                lines.append(f"{number:02d}  {method:<48} IoU {r.iou:.3f}  precision {values['precision']:.3f}  recall {values['recall']:.3f}")
                table.append({"band": band, "dataset": sample.dataset, "image": sample.image_id, "method": method, "n": n,
                              **{k: round(float(v), 4) for k, v in values.items()}, "iou": round(r.iou, 4)})
            montage(panels).save(folder / "00_side_by_side.png")
            (folder / "scores.txt").write_text("\n".join(lines) + "\n")
        columns = list(dict.fromkeys(k for row in table for k in row))
        with open(GALLERY / band / "scores.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(table)
        iou = {(r["image"], r["method"]): r["iou"] for r in table}
        md = ["| dataset | image | " + " | ".join(found) + " |", "|---|---|" + "---|" * len(found)]
        md += [f"| {s.dataset} | {s.image_id} | " + " | ".join(f"{iou[(s.image_id, m)]:.3f}" if (s.image_id, m) in iou else "-"
                                                              for m in found) + " |" for s in load_samples()]
        (GALLERY / band / "scores_table.md").write_text("\n".join(md) + "\n")
    if GALLERY.exists():
        (GALLERY / "README.txt").write_text(GALLERY_README)
        print(f"written to {GALLERY}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables and pictures from the saved runs, no model calls")
    parser.add_argument("what", choices=["summary", "paired", "thresholds", "baseline", "gallery"])
    parser.add_argument("--model", help="the model folder in runs/ (default: all models except fake; gallery: the default Gemini model)")
    parser.add_argument("--band", choices=["VH", OPTICAL], help="default: both")
    args = parser.parse_args()
    {"summary": summary, "paired": paired, "thresholds": thresholds, "baseline": baseline, "gallery": gallery}[args.what](args)


if __name__ == "__main__":
    main()
