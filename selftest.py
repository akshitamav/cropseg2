# Checks the code before money is spent. No model is called; runs/ and results/ are not touched (everything goes to a temp folder)
# To run:  python selftest.py        prints one line per check and stops at the first that fails
# Each check is a bug that was found once, so it stays found. The fake model (llm.py) misbehaves on purpose
import base64
import contextlib
import csv
import io
import json
import os
import re
import shutil
import sys
import tempfile
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from PIL import Image
import analyze
import data
import llm
import run
import masks
from masks import extract_water_mask, overlay
import methods
import prompts
from methods import METHODS, LOOP_METHODS, optical_prompt, parse_critique, self_refine
from prompts import GENERATOR_PROMPT, ZERO_SHOT_PROMPT

N = 3 # cycles and calls in the end-to-end runs
READER = {color: masks.thresholds_for("gemini-nano-banana-2.1", color) for color in ("blue", "magenta")} # the reader the pilot and calibration used
passed = 0


def check(name: str, ok: object, detail: object = "") -> None:
    global passed
    if not ok:
        raise SystemExit(f"FAIL  {name}  {detail}" + (f"\n(the runs are in {temp})" if "temp" in globals() else ""))
    passed += 1
    print(f"ok    {name}")


def quiet[T](call: Callable[..., T], *args: Any) -> tuple[T, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = call(*args)
    return result, out.getvalue()


def printed(call: Callable[..., object], *args: Any) -> str: # the printed text only
    return quiet(call, *args)[1]


def box(text: str) -> tuple[int, int, int, int] | str:
    parsed, why = parse_critique(text, 512, 512)
    if parsed:
        return parsed[1]
    assert why is not None
    return why


# ---------------------------------------------------------------- the box parser
check("box: x1=.. form", box("Action: ADD\nBoundingBox: x1=10, y1=20, x2=30, y2=40") == (10, 20, 30, 40))
check("box: Gemini's [ymin, xmin, ymax, xmax] order", box("Action: ADD\nBoundingBox: [ymin, xmin, ymax, xmax] = [50, 300, 120, 480]") == (300, 50, 480, 120))
check("box: [y1, x1, y2, x2] order", box("Action: ADD\nBoundingBox: [y1, x1, y2, x2] = [50, 300, 120, 480]") == (300, 50, 480, 120))
check("box: (x1, y1) = (..) form", box("**Action:** ADD\n**BoundingBox:** (x1, y1) = (5, 6), (x2, y2) = (70, 80)") == (5, 6, 70, 80))
check("box: decimals and braces", box("Action: ADD\nBoundingBox: x1={120.5}, y1=40, x2=300, y2=200") == (120, 40, 300, 200))
check("box: last action and box win", parse_critique("Action: ADD BoundingBox: x1=1, y1=1, x2=9, y2=9\n\nAction: REMOVE\nBoundingBox: x1=10, y1=10, x2=90, y2=90", 512, 512)[0] == ("REMOVE", (10, 10, 90, 90)))
check("box: the template line 'ADD or REMOVE' is not an action", parse_critique("Action: ADD or REMOVE\nBoundingBox: x1=1, y1=2, x2=50, y2=60", 512, 512)[0] is None)
check("box: numbers in the region text do not count", box("Action: ADD\nRegion: about 30 pixels wide\nBoundingBox: x1=10, y1=20, x2=30, y2=40") == (10, 20, 30, 40))
check("box: outside the image is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=600, x2=400, y2=900"))
check("box: no box is not read", "could not" in box("The segmentation looks fine."))
check("box: numbers without coordinate names are refused (x/y order unknown)", "without coordinate names" in box("Action: ADD\nRegion: the 3 dark ponds near the road\nBox: [100, 120, 200, 220]"))
check("box: a sentence after a complete box does not spoil it", box("Action: ADD\nBoundingBox: x1=10, y1=20, x2=60, y2=80\nThis is the river, about 3 km long and 2 x 40 px wide.") == (10, 20, 60, 80))
check("box: 'box' in prose after a valid box does not throw the box away", box("Action: ADD\nBoundingBox: x1=10, y1=20, x2=60, y2=80\nThis box covers the lake.") == (10, 20, 60, 80))
check("box: prose with numbers after a valid box does not throw the box away", box("Action: ADD\nBoundingBox: x1=10, y1=20, x2=60, y2=80\nThis box covers 3 ponds.") == (10, 20, 60, 80))
check("box: 'ImageSize: 1000x1000' is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=200, x2=450, y2=500\nImageSize: 1000x1000"))
check("box: 'ImageSize: 1024 by 1024' is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=200, x2=450, y2=500\nImageSize: 1024 by 1024"))
check("box: an 'ImageSize: 1000 x 1000' line is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=200, x2=450, y2=500\nImageSize: 1000 x 1000"))

# ---------------------------------------------------------------- Claude's outlines: anything malformed is a failed call, not a crash
real_ask = llm.ask_as_is
for answer in ['{"polygons": [[["a","b"],["c","d"],["e","f"]]]}', '{"polygons": [[[1,2,3],[4,5,6],[7,8,9]]]}', '{"polygons": null}', "no JSON at all",
               '{"polygons": [[[1e30, 1], [40, 1], [40, 40]]]}', '{"polygons": [[[NaN, 1], [40, 1], [40, 40]]]}', '{"polygons": [[[Infinity, 1], [40, 1], [40, 40]]]}',
               '{"polygons": [[[true, 1], [40, 1], [40, 40]]]}', '{"polygons": [[[1, 1], [40, 1], [40, 40]]], "holes": {}}',
               '{"polygons": [[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]]}']:
    llm.ask_as_is = lambda prompt, images, model=None, a=answer: a  # type: ignore[misc] # swapped on purpose for this check
    try:
        llm.paint_with_outlines("x", [Image.new("RGB", (64, 64))])
        outcome = "accepted"
    except llm.CallFailed:
        outcome = "CallFailed"
    except Exception as e:
        outcome = f"crash {type(e).__name__}"
    check(f"outlines: {answer[:40]!r} is a failed call", outcome == "CallFailed", outcome)
llm.ask_as_is = lambda prompt, images, model=None: '{"polygons": [[["1", "1"], [40, 1], [40, 40], [1, 40]]], "holes": null}' # numbers as strings are read
painted = llm.paint_with_outlines("x", [Image.new("RGB", (64, 64))])
check("outlines: a good answer is drawn", extract_water_mask(Image.new("RGB", (64, 64)), painted, "blue", READER["blue"]).sum() > 1000)
llm.ask_as_is = real_ask
check("box: Gemini's box_2d (0..1000) is refused", "refused" in box('Action: ADD\nBoundingBox: {"box_2d": [120, 300, 240, 480]}'))
check("box: an ImageSize other than the image's is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=200, x2=450, y2=500\nImageSize: width=1000, height=1000"))
check("box: the right ImageSize is accepted", box("Action: ADD\nBoundingBox: x1=10, y1=20, x2=60, y2=80\nImageSize: width=512, height=512") == (10, 20, 60, 80))
check("box: 'from x .. to .., y .. to ..' form", box("Action: ADD\nBoundingBox: from x 10 to 60, y 20 to 80") == (10, 20, 60, 80))
check("box: x, y, width, height form", box("Action: ADD\nBoundingBox: x=10, y=20, width=50, height=60") == (10, 20, 60, 80))
check("box: a box before the action", parse_critique("BoundingBox: x1=10, y1=20, x2=60, y2=80\nAction: REMOVE", 512, 512)[0] == ("REMOVE", (10, 20, 60, 80)))
check("box: a number at the end of a sentence", box("Action: ADD\nBoundingBox: x1=10, y1=20, x2=60, y2=80.") == (10, 20, 60, 80))
check("box: an unreadable last box is refused, not swapped for an earlier draft box",
      isinstance(box("Draft:\nBoundingBox: x1=10, y1=20, x2=60, y2=80\nFinal:\nAction: REMOVE\nBoundingBox: [300, 310, 400, 420]"), str))
check("box: an unreadable last box after an Action line is refused",
      isinstance(box("BoundingBox: x1=10, y1=20, x2=60, y2=80\nAction: REMOVE\nBoundingBox: {\"box_2d\": [120, 300, 240, 480]}"), str))
check("box: 'ImageSize: width: 1000 px, height: 1000 px' is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=200, x2=450, y2=500\nImageSize: width: 1000 px, height: 1000 px"))
check("box: 'ImageSize: W=1000, H=1000' is refused", "refused" in box("Action: ADD\nBoundingBox: x1=100, y1=200, x2=450, y2=500\nImageSize: W=1000, H=1000"))
check("box: a thousands comma is refused, not read as a smaller number", "thousands" in box("Action: ADD\nBoundingBox: x1=1,000, y1=20, x2=60, y2=80"))
check("box: numbers with px are read", box("Action: ADD\nBoundingBox: x1=10px, y1=20px, x2=60px, y2=80px\nImageSize: width: 512 px, height: 512 px") == (10, 20, 60, 80))
check("box: a thousands comma in the region sentence does not spoil the box", box("Action: ADD\nRegion: a lake of 1,000 m\nBoundingBox: x1=10, y1=20, x2=60, y2=80") == (10, 20, 60, 80))
check("box: unnamed numbers without a box word are not read", isinstance(box("Action: ADD\nThe area 10, 20, 60, 80 is missed."), str))

# ---------------------------------------------------------------- only model failures become "nothing changed"
try:
    methods.tried(lambda: 1 / 0)
    swallowed = True
except ZeroDivisionError:
    swallowed = False
check("tried: a bug in our code raises, it is not turned into a no-op step", not swallowed)
check("tried: a failed model call is a no-op step", methods.tried(lambda: (_ for _ in ()).throw(llm.CallFailed("x")))[1] is not None)

# ---------------------------------------------------------------- masks
gray = np.arange(256, dtype=np.uint8)[None, :].repeat(4, 0)
ramp = Image.fromarray(np.stack([gray] * 3, -1))
for color in ("blue", "magenta"):
    read = extract_water_mask(ramp, overlay(ramp, np.ones(gray.shape, bool), color), color, READER[color])
    check(f"mask: our {color} overlay is read back at every gray level", read.all(), f"{(~read[0]).sum()} levels missed")
    check(f"mask: an unpainted picture has no {color} water", not extract_water_mask(ramp, ramp, color, READER[color]).any())
try:
    extract_water_mask(ramp, ramp.resize((512, 8)), "blue", READER["blue"])
    outcome = "read"
except AssertionError:
    outcome = "refused"
check("mask: a picture of another size than the input is refused, not resized quietly (llm.paint resizes, and says so)", outcome == "refused", outcome)

optical = [s.image(data.OPTICAL) for s in data.load_samples()]
missed = [int((~extract_water_mask(o, overlay(o, np.ones(o.size[::-1], bool), "magenta"), "magenta", READER["magenta"])).sum()) for o in optical]
check(f"mask: magenta overlay read back on every pixel of the {len(optical)} optical pictures", sum(missed) == 0, f"{sum(missed)} pixels missed")

# Paint the way Gemini does on the gray SAR pictures, sent back as a JPEG: a blend of the gray and a fixed blue, fitted to its replies
# on the 10 calibration pictures (not test pictures, 2026-11-13). The reader must find it, and find nothing where nothing was painted
def gemini_paint(picture: Image.Image, region: NDArray[np.bool_], alpha: float, blue: tuple[int, int, int]) -> Image.Image:
    a = np.asarray(picture.convert("RGB")).astype(float)
    a[region] = (1 - alpha) * a[region] + alpha * np.array(blue)
    buffer = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buffer, format="JPEG", quality=75)
    return Image.open(buffer).convert("RGB")
yy, xx = np.mgrid[:512, :512]
disk = (yy - 256) ** 2 + (xx - 256) ** 2 < 100 ** 2
outside = (yy - 256) ** 2 + (xx - 256) ** 2 > 120 ** 2 # away from the JPEG ringing at the edge
for name, alpha, blue in (("blue, 211 -> (114, 153, 210)", 0.5, (17, 95, 209)), ("dark navy, 60 -> (48, 71, 101)", 0.5, (36, 82, 142)),
                          ("faint steel blue, about 24 bluer", 0.25, (40, 90, 160))):
    found, false = [], []
    for sample in data.load_samples()[::6]: # 10 test pictures, any of them
        img = sample.image("VH")
        read = extract_water_mask(img, gemini_paint(img, disk, alpha, blue), "blue", READER["blue"])
        found.append(read[disk].mean())
        false.append(read[outside].mean())
    check(f"mask: Gemini-style paint ({name}), JPEG: at least 95% found, at most 0.1% read where nothing was painted",
          min(found) >= 0.95 and max(false) <= 0.001, f"found {min(found):.3f}, false {max(false):.4f}")

# ---------------------------------------------------------------- one reader per model: an uncalibrated model is refused before any call
try:
    masks.thresholds_for("gemini-3.1-flash-image", "blue")
    outcome = "a reader"
except ValueError as e:
    outcome = "refused" if "calibrate_reader.py --model gemini-3.1-flash-image" in str(e) else f"refused, but: {e}"
check("reader: a model that was never calibrated has no reader (it is not scored with another model's cutoff)", outcome == "refused", outcome)
check("reader: the calibrated model keeps the cutoff of the pilot", READER["blue"] == (10, None) and READER["magenta"] == (25, 10))
masks.THRESHOLDS["only-blue"] = {"blue": (10, None)} # a painter calibrated for SAR but not yet given an optical reader
try:
    masks.thresholds_for("only-blue", "magenta")
    outcome = "a reader"
except ValueError as e:
    outcome = "refused" if "no magenta reader" in str(e) else f"refused, but: {e}"
check("reader: a model with only a blue reader is refused for magenta, instead of a KeyError", outcome == "refused", outcome)
del masks.THRESHOLDS["only-blue"]
calibrated = {m: json.loads((data.ROOT / "runs_calibration" / llm.model_folder(m) / "result.json").read_text())["cutoff"]
              for m in masks.THRESHOLDS if m != "fake"}
check("reader: every model's blue cutoff is the one calibrate_reader.py measured for it (runs_calibration/<model>/result.json)",
      all(masks.THRESHOLDS[m]["blue"] == (cutoff, None) for m, cutoff in calibrated.items()), f"{calibrated}")

# ---------------------------------------------------------------- optical prompts
llm.rewrite = optical_prompt("sen1floods11")
critique = "The radar shadow is fine, but the dark blue lake at top-left was missed."
sent = llm.prompt_of(GENERATOR_PROMPT, {"critique": critique})
check("optical: the critic's words are sent as written", critique in sent)
# The generator prompts (the ones that make a picture) say what the image is, not what to look for in it (D-069)
generators = [ZERO_SHOT_PROMPT, prompts.ORACLE_GENERATOR_PROMPT, prompts.SELF_REFINE_PROMPT, GENERATOR_PROMPT, prompts.FIX_PROMPT, prompts.CROP_PROMPT]
HINT = re.compile(r"\b(dark|bright|smooth|rough|looks?|appears?|appearance|texture|shiny)\b", re.I) # words that say what water or land looks like
check("prompts: the generator prompts are those the methods send, and every one asks for a picture of the same size",
      all(p in [q for prompt_list in methods.PROMPTS.values() for q in prompt_list] for p in generators) and all("Return the image at the same size." in p for p in generators))
check("prompts: no generator prompt says what water (or land) looks like in the image", not [p for p in generators if HINT.search(p)],
      [m.group(0) for p in generators for m in HINT.finditer(p)])
check("prompts: ... also not in the optical versions, which only name the kind of picture",
      not [p for d in data.DATASETS for p in generators if HINT.search(optical_prompt(d)(p))])
check("optical: no prompt keeps the SAR rule 'dark areas missed, bright areas marked'",
      not any("bright areas" in optical_prompt(d)(p) for d in data.DATASETS for m in METHODS for p in methods.PROMPTS[m]))
check("optical: the template's SAR words and blue are swapped", "SAR" not in sent.replace(critique, "") and "magenta overlay" in sent)
llm.rewrite = None

# ---------------------------------------------------------------- end to end with the misbehaving fake, in a temp folder
temp = Path(tempfile.mkdtemp(prefix="selftest_"))
data.RUNS, analyze.RESULTS, analyze.GALLERY = temp / "runs", temp / "results", temp / "gallery"
llm.use("fake")
samples = data.load_samples(limit=2) # 2 per dataset, so a method missing one image shows in the summary
logs = ""
for band in data.BANDS:
    for method in METHODS:
        failed, log = quiet(run.run_all, method, samples, band, N) # one go: a failed call is retried, not a reason to run again
        logs += log
        check(f"run: {method} {band} finishes every image in one go", not failed, log[-400:])
runs = [data.run_dir(m, b, s) for m in LOOP_METHODS for b in data.BANDS for s in samples]
notes = " ".join(r["note"] for folder in runs for r in data.read_rows(folder))
check("run: every loop run has step 0 plus n cycles", all(len(data.read_rows(f)) == N + 1 for f in runs))
check("run: a failed call is a step that changes nothing", "call failed" in notes)
check("run: a refused box is a step that changes nothing", "refused" in notes)
check("run: a model picture of another size or shape is resized, not refused, and the output says so",
      "another shape" not in notes and re.search(r"the model's picture is \d+x\d+, resized to", logs))
log = printed(run.run_all, "self_refine", samples, "VH", N)
check("run: finished runs are skipped", log.count("done, skipped") == len(samples))
logged = sum(data.failed_calls(data.run_dir(m, b, s)) for m in data.CALL_METHODS for b in data.BANDS for s in samples)
made = len(data.CALL_METHODS) * len(data.BANDS) * len(samples) * N
check("run: failed zero-shot and oracle-generator calls are written to failures.csv and retried, every image has its n calls",
      logged > 0 and all(len(data.read_rows(data.run_dir(m, b, s))) == N for m in data.CALL_METHODS for b in data.BANDS for s in samples),
      f"{logged} failed of {logged + made} calls")
replies = {r.get("reply") for m in METHODS for b in data.BANDS for s in samples for r in data.read_rows(data.run_dir(m, b, s))
           if r["step"] != "0" and "nothing changed" not in r["note"] and m != "voting"}
check("run: each painted step records the reply's format and size", replies and all(re.fullmatch(r"fake RGB \d+x\d+", x or "") for x in replies), f"{replies}")
starts = {r.get("reply") for f in runs for r in data.read_rows(f) if r["step"] == "0"}
check("run: a loop's start records the reply of the zero-shot call it copies", all(re.fullmatch(r"fake RGB \d+x\d+", x or "") for x in starts), f"{starts}")
starts = {r.get("model_version") for f in runs for r in data.read_rows(f) if r["step"] == "0"}
painted_versions = {r.get("model_version") for f in runs for r in data.read_rows(f) if r["step"] != "0" and "nothing changed" not in r["note"]}
check("run: a step records the version of its own call; a loop's start records the zero-shot call it copies", starts == {"fake"} and painted_versions == {"fake"},
      f"starts {starts}, painted steps {painted_versions}")

# ---------------------------------------------------------------- run.json from before n was kept, and other lengths
folder = data.run_dir("self_refine", "VH", samples[0])
made = json.loads((folder / "run.json").read_text())
(folder / "run.json").write_text(json.dumps({k: v for k, v in made.items() if k != "n"}))
check("status: a run.json without n (older code) is stale and left alone", "does not record n" in (data.status("self_refine", "VH", samples[0], N)[1] or ""))
check("status: a run asked with another n is left alone", data.status("self_refine", "VH", samples[0], N + 2)[0])
(folder / "run.json").write_text(json.dumps(made))

# ---------------------------------------------------------------- a run that stopped part way is not a result
rows = data.read_rows(folder)
with open(folder / "scores.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows[:2])
results, log = quiet(analyze.load_results, "fake", "VH")
check("analyze: a stopped run is left out and named", samples[0] not in results["self_refine"] and "1 of its 3 cycles" in log)
check("run: a stopped run is made again", not data.status("self_refine", "VH", samples[0], N)[0])

# ---------------------------------------------------------------- summary compares on the same images, paired skips ceilings
log = printed(analyze.summary, Namespace(model="fake", band="VH"))
with open(analyze.RESULTS / "summary.csv", newline="") as f:
    table = list(csv.DictReader(f))
first = [r for r in table if r["dataset"] == samples[0].dataset]
check("summary: every method on the same images", len({r["images"] for r in first}) == 1 and "compared on the" in log)
never_run = [x.image_id for x in data.load_samples(samples[0].dataset) if x not in samples] # images no method has
check("summary: the images left out are named, also those no method has", samples[0].image_id in log and all(i in log for i in never_run))
log = printed(analyze.paired, Namespace(model="fake", band="VH"))
part = log.split("generator_vs_oracle_critic_with_crop_and_paste (")[1]
check("paired: no interval or test for a result picked with the truth", "95%" not in part and "no test" in part)
check("paired: failed model calls are shown next to each loop method", log.count("failed model calls:") >= 2)

# ---------------------------------------------------------------- provenance: a run made with other prompts, thresholds or model is stale
folder = data.run_dir("zero_shot", "VH", samples[1])
check("provenance: an unchanged run is not stale", data.check(folder, samples[1], "VH", "zero_shot") is None)
saved_prompts = methods.PROMPTS["zero_shot"]
methods.PROMPTS["zero_shot"] = [saved_prompts[0] + " Use a darker blue."]
check("provenance: a changed prompt makes the run stale", "prompts changed" in (data.check(folder, samples[1], "VH", "zero_shot") or ""))
methods.PROMPTS["zero_shot"] = saved_prompts
real_thresholds = dict(masks.THRESHOLDS["fake"])
masks.THRESHOLDS["fake"]["blue"] = (masks.THRESHOLDS["fake"]["blue"][0] + 1, None)
check("provenance: changed mask thresholds make the run stale", "thresholds changed" in (data.check(folder, samples[1], "VH", "zero_shot") or ""))
rows_before = data.read_rows(folder)
reread_rows = data.reread("zero_shot", "VH", samples[1])
fresh = [masks.score(samples[1].ground_truth("VH"), extract_water_mask(samples[1].image("VH"), Image.open(folder / f"step_{r['step']}_output.png"), "blue", masks.thresholds_for("fake", "blue")))["iou"]
         for r in reread_rows]
check("reread: the saved pictures are read again with the new reader, the run is no longer stale, the calls are kept",
      data.check(folder, samples[1], "VH", "zero_shot") is None and len(reread_rows) == len(rows_before)
      and all(abs(float(r["iou"]) - f) < 1e-3 for r, f in zip(reread_rows, fresh))
      and [r["model_version"] for r in reread_rows] == [r["model_version"] for r in rows_before])
masks.THRESHOLDS["fake"].update(real_thresholds)
data.reread("zero_shot", "VH", samples[1]) # back to the thresholds in use
try:
    data.reread("self_refine", "VH", samples[1])
    outcome = "read again"
except ValueError:
    outcome = "refused"
check("reread: a loop method is refused (its later steps depended on the masks), it must be run again", outcome == "refused", outcome)
# Stale for the thresholds AND a prompt: refused, and nothing written (run.json keeps the old thresholds, so it stays stale)
masks.THRESHOLDS["fake"]["blue"] = (masks.THRESHOLDS["fake"]["blue"][0] + 1, None)
saved_prompts = methods.PROMPTS["zero_shot"]
methods.PROMPTS["zero_shot"] = [saved_prompts[0] + " Changed."]
before = {name: (folder / name).read_bytes() for name in ("run.json", "scores.csv", "step_1_mask.png")}
try:
    data.reread("zero_shot", "VH", samples[1])
    outcome = "read again"
except data.StaleRun:
    outcome = "refused"
methods.PROMPTS["zero_shot"] = saved_prompts
check("reread: a run stale for another reason (a changed prompt) is refused and nothing is written",
      outcome == "refused" and all((folder / name).read_bytes() == b for name, b in before.items()), outcome)
# A missing picture part way: stops before anything is written, and the run stays stale (old and new scores are never mixed)
hidden = folder / f"step_{len(data.read_rows(folder))}_output.png"
hidden.rename(hidden.with_suffix(".hidden"))
try:
    data.reread("zero_shot", "VH", samples[1])
    outcome = "read again"
except FileNotFoundError:
    outcome = "stopped"
hidden.with_suffix(".hidden").rename(hidden)
check("reread: a missing picture stops it before anything is written, and the run stays stale",
      outcome == "stopped" and all((folder / name).read_bytes() == b for name, b in before.items())
      and "thresholds changed" in (data.check(folder, samples[1], "VH", "zero_shot") or ""), outcome)
masks.THRESHOLDS["fake"].update(real_thresholds)
made = json.loads((folder / "run.json").read_text())
(folder / "run.json").write_text(json.dumps({k: v for k, v in made.items() if k != "prompts"}))
check("provenance: a run.json without the prompts is stale", "does not record the prompts" in (data.check(folder, samples[1], "VH", "zero_shot") or ""))
(folder / "run.json").write_text(json.dumps(made))
(folder / "run.json").unlink()
check("provenance: a run without run.json is stale", "no run.json" in (data.check(folder, samples[1], "VH", "zero_shot") or ""))
(folder / "run.json").write_text(json.dumps(made))
check("provenance: run.json records the library versions", "langchain-core" in made.get("libraries", {}))

# ---------------------------------------------------------------- an unfinished zero-shot run is not a result
rows = data.read_rows(folder)
with open(folder / "scores.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows[:2])
results, log = quiet(analyze.load_results, "fake", "VH")
check("analyze: a zero-shot run with fewer calls than its n is left out and named",
      samples[1] not in results["zero_shot"] and f"has 2 of its {N} calls" in log)

# ---------------------------------------------------------------- a model without a calibrated reader stops before its first call
llm.use("fake", "uncalibrated-model")
try:
    data.Run("zero_shot", "VH", samples[0])
    outcome = "ran"
except ValueError:
    outcome = "refused"
check("reader: a run of an uncalibrated model is refused before any call, and leaves no folder", outcome == "refused" and not (data.RUNS / "uncalibrated-model").exists(), outcome)
real_argv, sys.argv = sys.argv, ["run.py", "zero_shot", "--provider", "fake", "--model", "uncalibrated-model", "--limit", "1"]
try:
    quiet(run.main)
    outcome = "ran"
except SystemExit as e:
    outcome = "refused" if "no mask reader" in str(e) else f"stopped: {e}"
sys.argv = real_argv
llm.use("fake", "fake")
check("reader: run.py stops with the reason before making any call (fake provider here, so a failure costs nothing)", outcome == "refused" and not (data.RUNS / "uncalibrated-model").exists(), outcome)

# ---------------------------------------------------------------- a bug in our code fails the image, and is not logged as a model failure
real_paint = llm.paint
llm.paint = lambda *args, **kwargs: 1 / 0  # type: ignore[assignment] # swapped on purpose for this check
failed, log = quiet(run.run_all, "self_refine", samples[:1], "VH", N + 1, True) # another n, so --redo makes it again
llm.paint = real_paint
check("run: a bug in a loop step fails the image loudly", failed == [samples[0].image_id] and "ZeroDivisionError" in log)

# ---------------------------------------------------------------- the model's pictures are used as they came back
shown: list[NDArray[np.uint8]] = [] # the attempt self_refine is shown on each call


def recording(template: str, images: list[Image.Image], size: tuple[int, int], **fill: str) -> Image.Image:
    shown.append(np.asarray(images[1]))
    return real_paint(template, images, size, **fill)
llm.paint = recording
quiet(run.run_all, "self_refine", samples[:1], "VH", N + 2, True)
llm.paint = real_paint
folder = data.run_dir("self_refine", "VH", samples[0])
saved = [np.asarray(Image.open(f)) for f in folder.glob("step_*_output.png")]
check("self_refine: is shown its own last picture as it came back, not a redrawing of its mask",
      shown and all(any(np.array_equal(x, y) for y in saved) for x in shown), f"{len(shown)} calls")
img = samples[0].image("VH")
attempt = overlay(img, np.asarray(img.convert("L")) < 60, "blue")
llm.paint = lambda template, images, size, **fill: Image.new("RGB", size, (1, 2, 3)) # a tile no rule would keep
pasted = []
for action in ("ADD", "REMOVE"):
    after, note = methods.apply_fix(Namespace(input=img, save=lambda *args: None), 1, attempt, f"Action: {action}\nBoundingBox: x1=100, y1=120, x2=150, y2=160")  # type: ignore[arg-type] # a stand-in with the two attributes apply_fix uses
    pasted.append(np.asarray(after))
llm.paint = real_paint
x0, y0, x1, y1 = methods.crop_box((100, 120, 150, 160), *img.size)
outside = np.ones(img.size[::-1], bool)
outside[y0:y1, x0:x1] = False
check("crop and paste: the model's tile is pasted as it came back (ADD or REMOVE alike), the rest of the picture is untouched",
      all((a[y0:y1, x0:x1] == (1, 2, 3)).all() and np.array_equal(a[outside], np.asarray(attempt)[outside]) for a in pasted))
folder = data.run_dir("zero_shot", "VH", samples[2])
failed_before = data.failed_calls(folder)
real_picture, llm.fake_picture = llm.fake_picture, lambda images, size: 1 / 0  # type: ignore[assignment,return-value] # swapped on purpose for this check
failed, log = quiet(run.run_all, "zero_shot", samples[2:3], "VH", N + 1)
llm.fake_picture = real_picture
check("run: a bug during a zero-shot call is not logged in failures.csv", failed and data.failed_calls(folder) == failed_before)

# ---------------------------------------------------------------- run order and voting need a finished zero-shot
other = next(x for x in data.load_samples() if x not in samples)
failed, log = quiet(run.run_all, "self_refine", [other], "VH", N)
check("run: a loop method without zero-shot call 1 fails and asks for zero_shot first", failed and "run zero_shot first" in log)
quiet(run.run_all, "zero_shot", [other], "VH", N)
folder = data.run_dir("zero_shot", "VH", other)
made = json.loads((folder / "run.json").read_text())
(folder / "run.json").write_text(json.dumps({**made, "n": N + 2}))
failed, log = quiet(run.run_all, "voting", [other], "VH", N + 2)
check("run: voting refuses a zero-shot run that has fewer calls than its n", failed and "finish it first" in log)
(folder / "run.json").write_text(json.dumps(made))
failed, log = quiet(run.run_all, "voting", [other], "VH", N - 1)
check("run: voting refuses to count another number of votes than zero-shot's n", failed and "use the same --n" in log)
quiet(run.run_all, "voting", [other], "VH", N)
check("run: voting records its number of votes, and the analysis shows it",
      data.planned_n(data.run_dir("voting", "VH", other)) == N and quiet(analyze.load_results, "fake", "VH")[0]["voting"][other].n == N)

# ---------------------------------------------------------------- crop and shape settings are part of a run's provenance
folder = data.run_dir("generator_vs_critic_with_crop_and_paste", "VH", samples[0])
methods.CROP_MARGIN += 1
check("provenance: changed crop settings make a crop-and-paste run stale", "settings changed" in (data.check(folder, samples[0], "VH", "generator_vs_critic_with_crop_and_paste") or ""))
zero = data.run_dir("zero_shot", "VH", samples[0])
check("provenance: changed crop settings do not make a zero-shot run stale", data.check(zero, samples[0], "VH", "zero_shot") is None)
methods.CROP_MARGIN -= 1
real_note, prompts.OUTLINE_NOTE = prompts.OUTLINE_NOTE, prompts.OUTLINE_NOTE + " Changed."
check("provenance: a changed Claude outline note does not make other models' runs stale", data.check(zero, samples[0], "VH", "zero_shot") is None)
prompts.OUTLINE_NOTE = real_note
check("provenance: a non-default Claude model is checked like the default one (outline note recorded and compared)",
      "outline_note" in data.run_settings("zero_shot", "claude-sonnet-5-5") and "outline_note" not in data.run_settings("zero_shot", "gemini-3.1-flash-image"))

# ---------------------------------------------------------------- gallery builds, and rebuilding one band keeps the other
quiet(analyze.gallery, Namespace(model="fake", band=None))
quiet(analyze.gallery, Namespace(model="fake", band=data.OPTICAL))
folder = data.run_dir("zero_shot", "VH", samples[0])
rows = data.read_rows(folder)
rows[0]["precision"] = "" # a blank cell, as in rows from older code
with open(folder / "scores.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
log = printed(analyze.gallery, Namespace(model="fake", band="VH"))
check("gallery: a blank cell does not crash it", "written to" in log)
check("gallery: builds both bands, and rebuilding one keeps the other",
      (analyze.GALLERY / "VH" / "scores.csv").exists() and (analyze.GALLERY / data.OPTICAL / "scores.csv").exists())

# ---------------------------------------------------------------- one hard image is given up; two in a row stop the run
real_picture, llm.fake_picture = llm.fake_picture, lambda images, size: (_ for _ in ()).throw(llm.CallFailed("down"))
try:
    failed, log = quiet(run.run_all, "self_refine", samples[:1], "VH", 10, True)
    check("run: an image with 5 failed calls in a row is given up, and the run goes on", failed == [samples[0].image_id] and "GIVEN UP" in log)
    quiet(run.run_all, "self_refine", samples[:3], "VH", 10, True)
    stopped = False
except SystemExit:
    stopped = True
check(f"run: {run.MODEL_DOWN_IMAGES} loop images in a row given up stop the run (an outage)", stopped)
try:
    unused = [x for x in data.load_samples() if x not in samples and x != other][:3] # images no other check needs
    quiet(run.run_all, "zero_shot", unused, "VH", N)
    stopped = False
except SystemExit:
    stopped = True
llm.fake_picture = real_picture
check(f"run: an outage also stops zero_shot ({run.MODEL_DOWN_IMAGES} images in a row given up)", stopped)
check(f"run: all {llm.MAX_FAILS_IN_A_ROW} failed calls of a given-up zero-shot image are in failures.csv, the last one too",
      data.failed_calls(data.run_dir("zero_shot", "VH", unused[0])) == llm.MAX_FAILS_IN_A_ROW,
      f"{data.failed_calls(data.run_dir('zero_shot', 'VH', unused[0]))} logged")

# ---------------------------------------------------------------- an import error during a call is ours, not the model's
class Broken:
    def invoke(self, messages: object) -> None:
        raise ImportError("no module named something")
real_chat, real_provider = llm.chat_model, llm.provider
llm.chat_model, llm.provider = (lambda *args: Broken()), "gemini"  # type: ignore[assignment] # swapped on purpose for this check
try:
    llm.send("x", [], draws=False)
    outcome = "no error"
except llm.CallFailed:
    outcome = "CallFailed"
except ImportError:
    outcome = "ImportError"
llm.chat_model, llm.provider = real_chat, real_provider
check("llm: an import error is not turned into a failed model call", outcome == "ImportError", outcome)
import httpx
for error, wanted in ((TypeError("bad message format"), "TypeError"), (AttributeError("no such field"), "AttributeError"),
                      (httpx.ConnectError("connection refused"), "CallFailed")):
    class Raising:
        def invoke(self, messages: object, error: Exception = error) -> None:
            raise error
    llm.chat_model, llm.provider = (lambda *args: Raising()), "gemini"  # type: ignore[assignment] # swapped on purpose for this check
    try:
        llm.send("x", [], draws=False)
        outcome = "no error"
    except llm.CallFailed:
        outcome = "CallFailed"
    except (TypeError, AttributeError) as e:
        outcome = type(e).__name__
    check(f"llm: a {type(error).__name__} during a call is {'a failed call' if wanted == 'CallFailed' else 'a crash (our bug), not a failed call'}",
          outcome == wanted, outcome)
llm.chat_model, llm.provider = real_chat, real_provider

# ---------------------------------------------------------------- a cut-off picture is a failed call; the reply's format is recorded
class Reply: # what a provider sends back, with the picture as LangChain's standard image block
    def __init__(self, raw: bytes) -> None:
        self.content = [{"type": "image", "base64": base64.b64encode(raw).decode()}]
        self.additional_kwargs: dict[str, Any] = {}
def reply_of(picture: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    picture.save(buffer, format=fmt)
    return buffer.getvalue()
picture = samples[0].image("VH")
real_send, real_provider = llm.send, llm.provider
llm.provider = "gemini"
for fmt in ("PNG", "JPEG"):
    raw = reply_of(picture, fmt)
    llm.send = lambda *args, **kwargs: Reply(raw[:len(raw) // 2])  # type: ignore[assignment] # swapped on purpose for this check
    try:
        llm.draw("x", [picture], picture.size)
        outcome = "no error"
    except llm.CallFailed:
        outcome = "CallFailed"
    check(f"llm: a cut-off {fmt} picture is a failed call, not a crash", outcome == "CallFailed", outcome)
    llm.send = lambda *args, **kwargs: Reply(raw)  # type: ignore[assignment] # swapped on purpose for this check
    llm.draw("x", [picture], picture.size)
    check(f"llm: a {fmt} reply is recorded as such", llm.last_reply == f"{fmt} RGB {picture.width}x{picture.height}", llm.last_reply)
llm.send = lambda *args, **kwargs: Reply(reply_of(picture.resize((2 * picture.width, 2 * picture.height)), "PNG"))  # type: ignore[assignment] # swapped on purpose for this check
got, log = quiet(llm.draw, "x", [picture], picture.size)
check("llm: a reply of another size is resized to the input's, and the output says so",
      got.size == picture.size and f"resized to {picture.width}x{picture.height}" in log, log)
llm.send = lambda *args, **kwargs: Reply(reply_of(picture, "PNG"))  # type: ignore[assignment] # swapped on purpose for this check
got, log = quiet(llm.draw, "x", [picture], picture.size)
check("llm: a reply of the input's size is used exactly as sent, and nothing is printed", np.array_equal(np.asarray(got), np.asarray(picture)) and not log, log)
llm.send, llm.provider, llm.last_reply = real_send, real_provider, ""

# ---------------------------------------------------------------- OpenRouter: two roles, the two endpoints, reply shapes
llm.use("openrouter")
check("openrouter: FLUX.2 Klein paints and DeepSeek writes the critiques by default",
      llm.model_name() == "black-forest-labs/flux.2-klein-4b" and llm.critic_name() == "deepseek/deepseek-v4.1-flash-1017",
      f"{llm.model_name()} / {llm.critic_name()}")
check("openrouter: one safe folder name per model; a critic run names both, so two critics never overwrite each other",
      data.run_label("zero_shot") == "black-forest-labs__flux.2-klein-4b"
      and data.run_label("generator_vs_critic") == "black-forest-labs__flux.2-klein-4b@deepseek__deepseek-v4.1-flash-1017",
      data.run_label("generator_vs_critic"))
check("openrouter: the aspect ratio is the allowed one closest to the picture",
      llm.aspect_ratio((512, 512)) == "1:1" and llm.aspect_ratio((400, 300)) == "4:3", llm.aspect_ratio((400, 300)))
check("openrouter: analysis reads a generator-only method from the generator folder of a critic run",
      data.method_label("gen@critic", "zero_shot") == "gen" and data.method_label("gen@critic", "generator_vs_critic") == "gen@critic")

saved_key, saved_post, saved_waits = os.environ.get("OPENROUTER_API_KEY"), httpx.post, llm.RATE_WAITS
os.environ["OPENROUTER_API_KEY"] = "selftest"
real_json = llm.openrouter_json
calls: list[tuple[str, dict[str, Any]]] = []
painted = overlay(picture, np.asarray(picture.convert("L")) < 100, "blue")
truth_picture = masks.ground_truth_picture(samples[0].ground_truth("VH"))
def image_reply(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    calls.append((url, payload))
    return {"data": [{"b64_json": base64.b64encode(reply_of(painted, "PNG")).decode()}], "model": payload["model"]}
llm.openrouter_json = image_reply # swapped on purpose for this check: no call is made
got, log = quiet(llm.paint, "paint this", [picture, truth_picture], picture.size)
url, payload = calls[-1]
check("openrouter: a paint call asks /images for PNG base64, 1:1, with every input picture as a reference",
      url == llm.OPENROUTER_IMAGES and payload["model"] == llm.model_name() and payload["output_format"] == "png"
      and payload["response_format"] == "b64_json" and payload["aspect_ratio"] == "1:1"
      and len(payload["input_references"]) == 2
      and payload["input_references"][0]["image_url"]["url"].startswith("data:image/png;base64,"), payload)
check("openrouter: the painted picture comes back at the input's size and its format and model are recorded",
      np.array_equal(np.asarray(got), np.asarray(painted)) and not log
      and llm.last_reply == f"PNG RGB {picture.width}x{picture.height}" and llm.last_model_version == llm.model_name(),
      f"{llm.last_reply} / {llm.last_model_version} / {log}")

def text_reply(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    calls.append((url, payload))
    return {"choices": [{"message": {"content": [{"type": "text", "text": "Action: ADD\nBoundingBox: x1=1, y1=2, x2=3, y2=4"}]}}],
            "model": payload["model"]}
llm.openrouter_json = text_reply # swapped on purpose for this check
answer = llm.ask("judge this", [picture])
url, payload = calls[-1]
check("openrouter: a critique asks /chat/completions of the text model, with the picture and then the prompt",
      answer.startswith("Action: ADD") and url == llm.OPENROUTER_CHAT
      and payload["model"] == llm.critic_name() == "deepseek/deepseek-v4.1-flash-1017"
      and payload["messages"][0]["content"][0]["type"] == "image_url"
      and payload["messages"][0]["content"][-1] == {"type": "text", "text": "judge this"}, payload)
llm.openrouter_json = real_json
llm.use("openrouter", "black-forest-labs/flux-3-image")
calls.clear()
llm.openrouter_json = image_reply # same fake reply, records the payload
llm.paint("paint this", [picture], picture.size)
_, flux3_payload = calls[-1]
check("openrouter: FLUX 3 Image gets its 768 px setting and no unsupported output_format",
      flux3_payload["resolution"] == "768" and "output_format" not in flux3_payload and flux3_payload["model"] == "black-forest-labs/flux-3-image",
      flux3_payload)
llm.openrouter_json = real_json
llm.use("openrouter")

class ORResponse: # an OpenRouter error reply, without the network
    def __init__(self, status: int, body: str) -> None:
        self.status_code, self.text, self.reason_phrase = status, body, "error"
        self.request = httpx.Request("POST", llm.OPENROUTER_IMAGES)
    def json(self) -> dict[str, Any]:
        return {}
httpx.post = lambda *args, **kwargs: ORResponse(402, '{"error":{"message":"Insufficient credits"}}')  # type: ignore[assignment] # no network
try:
    llm.openrouter_json(llm.OPENROUTER_IMAGES, {})
    outcome = "no error"
except llm.OutOfCredits:
    outcome = "OutOfCredits"
except Exception as e:
    outcome = type(e).__name__
check("openrouter: HTTP 402 stops the run as out of credits (a failed generation is not retried as a model failure)", outcome == "OutOfCredits", outcome)
httpx.post = lambda *args, **kwargs: ORResponse(403, '{"error":{"message":"Key limit exceeded (weekly limit)."}}')  # type: ignore[assignment] # no network
try:
    llm.openrouter_json(llm.OPENROUTER_IMAGES, {})
    outcome = "no error"
except llm.OutOfCredits:
    outcome = "OutOfCredits"
except Exception as e:
    outcome = type(e).__name__
check("openrouter: HTTP 403 with a key or spend limit stops the run instead of retrying every image", outcome == "OutOfCredits", outcome)
llm.RATE_WAITS = (0, 0, 0, 0) # no 30 s pause in the test
httpx.post = lambda *args, **kwargs: ORResponse(429, '{"error":{"message":"Rate limit exceeded"}}')  # type: ignore[assignment] # no network
try:
    llm.retrying(lambda: llm.openrouter_json(llm.OPENROUTER_IMAGES, {}))
    outcome = "no error"
except llm.CallFailed:
    outcome = "CallFailed (after the waits)"
check("openrouter: an HTTP 429 is waited out, then becomes a failed model call", outcome == "CallFailed (after the waits)", outcome)
httpx.post = saved_post
os.environ["OPENROUTER_API_KEY"] = ""
try:
    llm.openrouter_key()
    outcome = "no error"
except RuntimeError:
    outcome = "RuntimeError"
check("openrouter: a missing key is a configuration crash, not a failed model call", outcome == "RuntimeError", outcome)
if saved_key is None:
    os.environ.pop("OPENROUTER_API_KEY", None)
else:
    os.environ["OPENROUTER_API_KEY"] = saved_key
llm.RATE_WAITS = saved_waits
llm.use("fake")

# ---------------------------------------------------------------- the other analysis commands run
log = printed(analyze.thresholds, Namespace(model="fake", band=None))
check("analyze: thresholds runs and writes its table", (analyze.RESULTS / "threshold_sensitivity.csv").exists())
check("analyze: the sweep re-scores the saved pictures at the default thresholds and finds every saved score",
      all(masks.thresholds_for("fake", c) in analyze.settings("fake", c) for c in ("blue", "magenta")) and re.search(r"check: 0 of [1-9]\d* saved scores differ", log), log[-200:])
(data.RUNS / "some-model").mkdir() # exists only in the redirected runs folder
listed = analyze.models_and_bands(Namespace(model=None, band=None))
check("analyze: lists the models of the runs folder in use (data.RUNS, read when called)", ("some-model", "VH") in listed, f"{listed}")
check("analyze: the fake model's runs are left out unless asked for",
      all(m != "fake" for m, _ in listed) and ("fake", "VH") in analyze.models_and_bands(Namespace(model="fake", band=None)))
(data.RUNS / "some-model").rmdir()
quiet(analyze.baseline, Namespace(model=None, band=None))
with open(analyze.RESULTS / "baseline.csv", newline="") as baseline_file:
    fresh_baseline = list(csv.reader(baseline_file))
with open(data.ROOT / "results" / "baseline.csv", newline="") as baseline_file:
    saved_baseline = list(csv.reader(baseline_file))
check("analyze: baseline reproduces results/baseline.csv exactly", fresh_baseline == saved_baseline)

# ---------------------------------------------------------------- an outage stops the run instead of filling it with no-op steps
real_picture, llm.fake_picture = llm.fake_picture, lambda images, size: (_ for _ in ()).throw(llm.CallFailed("down"))
try:
    quiet(self_refine, samples[1], "VH", 10, True)
    stopped = False
except llm.ServiceDown:
    stopped = True
llm.fake_picture = real_picture
check(f"llm: {llm.MAX_FAILS_IN_A_ROW} failed calls in a row stop the run", stopped)

# ---------------------------------------------------------------- --redo remakes only stale runs; runs left alone give exit status 1
again = samples[1]
folder = data.run_dir("zero_shot", data.OPTICAL, again)
first_call = (folder / "step_1_output.png").stat().st_mtime_ns
failed, log = quiet(run.run_all, "zero_shot", [again], data.OPTICAL, N, True)
check("run: --redo leaves a finished, up-to-date run alone (no paid call made again)",
      not failed and "done, skipped" in log and (folder / "step_1_output.png").stat().st_mtime_ns == first_call, log[-300:])
made = json.loads((folder / "run.json").read_text())
(folder / "run.json").write_text(json.dumps({**made, "thresholds": [0, 0]}))
failed, log = quiet(run.run_all, "zero_shot", [again], data.OPTICAL, N)
check("run: an image left alone as stale counts as not done (exit status 1)", failed == [again.image_id] and "use --redo" in log)
failed, log = quiet(run.run_all, "zero_shot", [again], data.OPTICAL, N, True)
check("run: --redo makes a stale run again", not failed and data.status("zero_shot", data.OPTICAL, again, N) == (True, None), log[-300:])
rows = data.read_rows(folder)
with open(folder / "scores.csv", "w", newline="") as f: # as if the --redo run stopped after 2 calls
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows[:2])
first_call = (folder / "step_1_output.png").stat().st_mtime_ns
failed, log = quiet(run.run_all, "zero_shot", [again], data.OPTICAL, N, True)
check("run: repeating a stopped --redo command goes on where it stopped, it does not start over",
      not failed and len(data.read_rows(folder)) == N and (folder / "step_1_output.png").stat().st_mtime_ns == first_call, log[-300:])

# ---------------------------------------------------------------- a run whose critic differs names both models, and check() reads them back
llm.use("fake", critic_model="fake-critic")
probe = samples[0]
probe_label = data.run_label("generator_vs_critic")
check("provenance: a generator-only run does not record the critic; a critic run does",
      data.made_with("zero_shot", "VH", probe)["critic"] == "fake"
      and data.made_with("generator_vs_critic", "VH", probe)["critic"] == "fake-critic")
data.Run("generator_vs_critic", "VH", probe, depends={"n": N})
probe_dir = data.run_dir("generator_vs_critic", "VH", probe)
check("provenance: a critic run lives under a folder that names the generator and the critic", probe_dir.parents[2].name == probe_label,
      f"{probe_dir.parents[2].name} vs {probe_label}")
check("provenance: check() reads both models back from run.json and finds the run current",
      data.check(probe_dir, probe, "VH", "generator_vs_critic", probe_label) is None,
      data.check(probe_dir, probe, "VH", "generator_vs_critic", probe_label))
quiet(methods.generator_vs_critic, probe, "VH", 1)
merged, _ = quiet(analyze.load_results, probe_label, "VH")
check("analyze: a critic run label also reads its generator-only runs, so zero_shot and the loop are compared",
      "zero_shot" in merged and probe in merged["zero_shot"]
      and "generator_vs_critic" in merged and probe in merged["generator_vs_critic"],
      f"{sorted(merged)}")
llm.use("fake", critic_model="fake")

shutil.rmtree(temp) # kept when a check fails, to look at
print(f"\nall {passed} checks passed")
