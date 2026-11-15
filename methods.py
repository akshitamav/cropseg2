# The eight methods. Each has run(sample, band, n, redo) and saves its steps with data.Run
# "generator" = the model that paints the water, "critic" = the model that judges an attempt, "oracle" = uses the ground truth
# (a ceiling, it cannot run on a new image). Every critic, and self_refine, sees the last attempt as its mask drawn in our
# colour on the input (masks.overlay), i.e. exactly what is scored, not the generator's own picture
# The prompts say "blue": for the optical pictures run.py swaps it for magenta and the SAR words for optical ones
import hashlib
import re
import numpy as np
from PIL import Image
import llm
from data import OPTICAL, Run, StaleRun, check, fingerprint, planned_n, read_rows, run_dir
from masks import extract_water_mask, ground_truth_picture, mask_image, mask_overlay, overlay, score


# How each dataset's optical picture looks (bands in datasets_processing/export_optical.py): (picture, water)
PICTURE = {
    "sen1floods11": ("false-colour SWIR-NIR-red", "dark blue or black"),
    "s1s2_water": ("false-colour SWIR-NIR-green", "dark blue or black"),
    "geoid_flood": ("true-colour", "dark blue, green, brown or black"),
}


# The prompts of this file for the optical picture of a dataset: water is painted magenta (water can be blue in the picture),
# and the SAR words become the optical ones. Stops if a SAR word is left
def optical_prompt(dataset):
    picture, water = PICTURE[dataset]
    swaps = [
        ("(radar backscatter, water looks dark and smooth)", f"({picture}, water looks {water})"),
        ("(water looks dark and smooth)", f"({picture}, water looks {water})"),
        ("water looks dark and smooth", f"water looks {water}"),
        ("Water appears dark and smooth.", f"Water appears {water}."),
        ("a SAR (radar) satellite image", f"an optical (Sentinel-2, {picture}) satellite image"),
        ("a satellite radar (SAR) image", f"an optical (Sentinel-2, {picture}) satellite image"),
        ("SAR (radar) satellite image", f"optical (Sentinel-2, {picture}) satellite image"),
        ("SAR satellite image", "optical satellite image"),
        ("SAR scene", "optical scene"),
        ("SAR image", "optical image"),
        ("SAR picture", "optical picture"),
        # the SAR critic's rule (water dark, land bright) does not hold in the optical pictures: true-colour water can be green or brown
        ("which dark areas were missed, which bright areas were incorrectly marked",
         "which water areas were missed, which areas that are not water were incorrectly marked"),
    ]

    def rewrite(prompt):
        prompt = re.sub(r"\bblue\b", "magenta", prompt) # first, the water descriptions below say blue on purpose
        for old, new in swaps:
            prompt = prompt.replace(old, new)
        assert not re.search(r"\bSAR\b|radar|backscatter", prompt, re.I), f"a SAR word is left in the prompt: {prompt}"
        return prompt
    return rewrite


# ---------------------------------------------------------------- zero_shot, voting, oracle_generator

# The same water hint and size request as every other painting prompt, so that a loop and zero-shot differ only by the loop
ZERO_SHOT_PROMPT = ("This is a SAR (radar) satellite image. Water appears dark and smooth. Highlight any water with a blue overlay. "
                    "Return the image at the same size.")


# zero_shot: n independent calls of one prompt, saved calls are kept (redo starts over). The baseline of every other method
def zero_shot(sample, band, n, redo=False):
    run = Run("zero_shot", band, sample, resume=not redo, depends={"n": n})
    for call in range(len(run.rows) + 1, n + 1):
        run.add(call, painted=retried(run, call, lambda: llm.paint(ZERO_SHOT_PROMPT, [run.input], run.input.size)))


# One call of a call method. A failed model call (llm.CallFailed) is written to failures.csv, so the failure rate can be reported, and
# the call is made again: the image gets its n calls, and one failed call does not give up the image. llm.MAX_FAILS_IN_A_ROW failed
# calls in a row do (llm.ServiceDown, also written). Any other error is a bug in our code: it is not logged as a model failure
def retried(run, call, make):
    while True:
        try:
            return make()
        except llm.CallFailed as e:
            run.log_failure(call, e)
        except llm.ServiceDown as e:
            run.log_failure(call, e)
            raise


# The start of every loop method = zero-shot call 1 of the same image. zero_shot must be run first: making call 1 here would leave a
# one-call zero-shot run that looks finished (its n would be 1), and the loops would be compared against a single call
def first_attempt(sample, band):
    folder = run_dir("zero_shot", band, sample)
    if not (folder / "step_1_output.png").exists():
        raise RuntimeError("no zero-shot call 1 for this image: run zero_shot first, it is the start of every loop method")
    if problem := check(folder, sample, band, "zero_shot"):
        raise StaleRun(f"its zero-shot start is stale ({problem}): run zero_shot with --redo first")
    return Image.open(folder / "step_1_output.png").convert("RGB")


# voting: no calls. A pixel is water if more than half of the saved zero-shot calls say so (a tie is land)
def voting(sample, band, n, redo=False):
    folder = run_dir("zero_shot", band, sample)
    rows = read_rows(folder)
    if not rows:
        raise RuntimeError("no zero-shot calls found, run zero_shot first")
    if problem := check(folder, sample, band, "zero_shot"):
        raise StaleRun(f"the zero-shot calls are stale ({problem}): run zero_shot with --redo first")
    planned = planned_n(folder)
    if planned != n:
        raise RuntimeError(f"zero_shot was run with --n {planned}, voting was asked for {n} votes: use the same --n")
    if len(rows) != n:
        raise RuntimeError(f"zero_shot has {len(rows)} of its {n} calls: finish it first, the vote counts every call")
    if n < 3:
        raise RuntimeError(f"a majority needs at least 3 votes, zero_shot has {n}")
    masks = [Image.open(folder / f"step_{r['step']}_mask.png") for r in rows]
    votes = np.stack([np.asarray(m) > 127 for m in masks])
    run = Run("voting", band, sample, depends={"n": n, "votes": [fingerprint(m) for m in masks]})
    run.add(1, mask=votes.mean(axis=0) > 0.5, note=f"majority of {len(rows)} zero-shot calls")


ORACLE_GENERATOR_PROMPT = (
    "I am showing you two images of the same area. The first is a SAR (radar) satellite image. "
    "The second is the true water mask for it (white = water, black = not water, gray = unknown). "
    "Produce a new version of the first image with a blue overlay on exactly the pixels that are white in the second image. "
    "Do not add blue anywhere else. Return the image at the same size."
)


# oracle_generator: the generator is shown the true mask and only has to paint it, n independent calls
#   IoU near 1: the generator draws what it is shown, so what the oracle critic methods lose is in the words
#   IoU far from 1: even a perfect instruction is not drawn well, the generator is the limit
def oracle_generator(sample, band, n, redo=False):
    run = Run("oracle_generator", band, sample, resume=not redo, depends={"n": n})
    truth = ground_truth_picture(run.gt)
    for call in range(len(run.rows) + 1, n + 1):
        run.add(call, painted=retried(run, call, lambda: llm.paint(ORACLE_GENERATOR_PROMPT, [run.input, truth], run.input.size)))


# ---------------------------------------------------------------- loop methods: step 0 is zero-shot call 1, then n cycles

# One call inside a loop. A failed model call (llm.CallFailed: no picture, a re-framed picture, an API error) becomes a step that
# changes nothing, noted in scores.csv: failing the whole image would drop exactly the images the model struggles with.
# Only CallFailed is caught: a bug in our own code crashes the image loudly, and llm.StopRun stops the run
def tried(call):
    try:
        return call(), None
    except llm.CallFailed as e:
        return None, f"call failed ({str(e)[:100]}), nothing changed"


# Saves a step that kept the current picture
def unchanged(run, step, current, note, text=None):
    run.add(step, mask=extract_water_mask(run.input, current, color=run.color), text=text, note=note)


def start_loop(method, sample, band, n):
    current = first_attempt(sample, band)
    run = Run(method, band, sample, depends={"start": fingerprint(current), "n": n})
    first = read_rows(run_dir("zero_shot", band, sample))[0] # step 0 is that call's picture
    llm.last_model_version, llm.last_reply = first.get("model_version", ""), first.get("reply", "")
    run.add(0, painted=current, note="zero-shot start")
    return run, current


SELF_REFINE_PROMPT = (
    "I am showing you two images. The first is the original SAR satellite image "
    "(radar backscatter, water looks dark and smooth). The second is a previous "
    "attempt at marking water pixels with a blue overlay. "
    "Produce an improved version: paint missed water areas blue and remove blue "
    "from areas that aren't water. Return the image at the same size."
)


# self_refine: the model sees the input and its last attempt and makes a better one, n times
def self_refine(sample, band, n, redo=False):
    run, current = start_loop("self_refine", sample, band, n)
    for step in range(1, n + 1):
        new, failed = tried(lambda: llm.paint(SELF_REFINE_PROMPT, [run.input, mask_overlay(run.input, current, run.color)], run.input.size))
        if failed:
            unchanged(run, step, current, failed)
        else:
            current = new
            run.add(step, painted=current)


CRITIC_PROMPT = (
    "You are reviewing a water segmentation on a SAR (radar) satellite image. "
    "The first image is the original SAR scene, water looks dark and smooth. "
    "The second image is the current attempt with a blue overlay on predicted water. "
    "Write a short spatial critique (under 150 words): which dark areas were missed, "
    "which bright areas were incorrectly marked blue, and where exactly (top-left, center, etc.)."
)

GENERATOR_PROMPT = (
    "This is a SAR (radar) satellite image. Water appears dark and smooth. "
    "A reviewer looked at a previous segmentation and said:\n{critique}\n"
    "Produce a new version of this image with a blue overlay on all water pixels, "
    "fixing the issues the reviewer described. Return the image at the same size."
)


# generator_vs_critic: each cycle the critic writes a critique, the generator paints again from the words only
# (not the attempt): can written feedback alone steer it
def generator_vs_critic(sample, band, n, redo=False):
    run, current = start_loop("generator_vs_critic", sample, band, n)
    for cycle in range(1, n + 1):
        critique, failed = tried(lambda: llm.ask(CRITIC_PROMPT, [run.input, mask_overlay(run.input, current, run.color)]))
        if not failed:
            new, failed = tried(lambda: llm.paint(GENERATOR_PROMPT, [run.input], run.input.size, critique=critique))
        if failed:
            unchanged(run, cycle, current, failed, critique)
        else:
            current = new
            run.add(cycle, painted=current, text=critique)


ORACLE_CRITIC_PROMPT = (
    "You are reviewing a water segmentation on a SAR (radar) satellite image. "
    "You have three images: the original SAR scene, the current segmentation attempt "
    "(blue overlay = predicted water), and the ground truth mask (white = actual water, black = not water, gray = unknown).\n\n"
    "Your job is to identify the SINGLE most impactful correction to make. "
    "Do not list everything wrong, pick just one region to fix this cycle.\n\n"
    "Describe the correction in this exact format:\n"
    "  Action: ADD or REMOVE\n"
    "  Region: one sentence describing what the area looks like in the SAR image\n"
    "  BoundingBox: x1={}, y1={}, x2={}, y2={} (pixel coordinates, origin top-left)\n"
    "  ImageSize: width={}, height={}\n\n"
    "The bounding box must be tight around the region to correct. "
    "Do not suggest global changes. Do not list multiple regions."
)

# The same critic without the ground truth, for the crop and paste method that can run on a new image
BOX_CRITIC_PROMPT = ORACLE_CRITIC_PROMPT.replace(
    "You have three images: the original SAR scene, the current segmentation attempt "
    "(blue overlay = predicted water), and the ground truth mask (white = actual water, black = not water, gray = unknown).",
    "You have two images: the original SAR scene (water looks dark and smooth) and the current segmentation attempt "
    "(blue overlay = predicted water).")
assert "ground truth" not in BOX_CRITIC_PROMPT.lower(), "the oracle prompt changed, the critic would see the label"

FIX_PROMPT = (
    "This is a SAR (radar) satellite image. Water appears dark and smooth.\n\n"
    "A reviewer looked at a previous segmentation and asks for this one correction:\n{fix}\n\n"
    "Produce a new version of this image with a blue overlay covering all water pixels, applying that correction. "
    "Use the action and bounding box to decide where to add or remove blue. Return the image at the same size."
)


# The image size in words, otherwise the critic makes up its own coordinates
def size_note(w, h):
    return (f"\n\nThe image is exactly {w} pixels wide and {h} pixels tall. "
            f"All bounding box coordinates must be within [0, {w}] for x and [0, {h}] for y. "
            f"Use ImageSize: width={w}, height={h}.")


# One fix from a box critic, `shown` = the attempt drawn in our colour on the input. truth=None: the critic without the ground truth
def ask_box_critic(image, shown, truth=None):
    if truth is None:
        return llm.ask(BOX_CRITIC_PROMPT + size_note(*image.size), [image, shown])
    return llm.ask(ORACLE_CRITIC_PROMPT + size_note(*image.size), [image, shown, ground_truth_picture(truth)])


# generator_vs_oracle_critic: like generator_vs_critic, but the critic also sees the ground truth and names ONE fix with a box
# (several fixes at once contradicted each other in earlier runs). The generator only gets the words
def generator_vs_oracle_critic(sample, band, n, redo=False):
    run, current = start_loop("generator_vs_oracle_critic", sample, band, n)
    for cycle in range(1, n + 1):
        fix, failed = tried(lambda: ask_box_critic(run.input, mask_overlay(run.input, current, run.color), run.gt))
        if not failed:
            new, failed = tried(lambda: llm.paint(FIX_PROMPT, [run.input], run.input.size, fix=fix))
        if failed:
            unchanged(run, cycle, current, failed, fix)
        else:
            current = new
            run.add(cycle, painted=current, text=fix)


# ---------------------------------------------------------------- crop and paste
# The model redraws the whole picture on every call, so fixing one corner changes the rest. Here our code does the merging:
#   1. the critic names one box and ADD or REMOVE
#   2. a square around the box is cropped out and painted again (square: image models answer in a few fixed shapes, a long thin
#      crop came back re-framed and failed; the square also gives the model context around a thin box)
#   3. only the box plus a margin is pasted into the mask: ADD can only turn pixels on, REMOVE can only turn them off
#   4. oracle only: if the IoU got worse than the best so far, the next cycle starts from the best mask (rollback)

CROP_MARGIN = 8 # extra pixels around the box, so the edge of the water is in the paste
MIN_SIDE = 64 # the smallest crop sent, the model needs something to look at
SEND_SIDE = 512 # crops are enlarged to this before sending, models do better with a bigger picture

CROP_PROMPT = (
    "This is a small crop of a SAR (radar) satellite image. Water appears dark and smooth. "
    "Produce a new version of this crop with a blue overlay covering all water pixels. "
    "Leave non-water pixels unchanged. Return the image at the same size."
)

# Reading the critic's box. Rules (decided 2026-11-12, see README, Methods, "The box reader"):
#   - The LAST action and the LAST box in the reply count (a draft can come first; the box may come before or after the action).
#     "Box" in prose ("this box covers the lake") is not a box: only a box word followed by numbers counts
#   - A number goes to the coordinate named for it, in the order the names are written: x1=338 ..., [x1, y1, x2, y2] = [...],
#     (x1, y1) = (...), Gemini's [ymin, xmin, ymax, xmax] = [...]; x=, y=, width=, height=; "from x a to b, y c to d"
#   - Reading stops at the first complete box, so a sentence after it cannot spoil it
#   - Refused, never guessed: numbers without coordinate names (their x/y order is unknown: the prompt asks for x1=.., and Gemini's own
#     habit is [ymin, xmin, ...]), box_2d (Gemini's 0..1000 format), a box outside the image, a reply whose ImageSize is not the image's
#     size (other units), anything else unreadable. A refused box is a step that changes nothing; analyze.py reports the rate
#   - Not catchable: a 0..1000 box whose numbers all fall inside the image. A high refusal rate is the warning sign
NUMBER = r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)" # a number standing alone: not the 2 of box_2d or the 1 of x1
LABELS = {"x1": "x1", "xmin": "x1", "x_min": "x1", "y1": "y1", "ymin": "y1", "y_min": "y1",
          "x2": "x2", "xmax": "x2", "x_max": "x2", "y2": "y2", "ymax": "y2", "y_max": "y2",
          "x": "x", "y": "y", "width": "width", "height": "height"}
TOKEN = re.compile(rf"\b(x_?min|y_?min|x_?max|y_?max|[xy][12]|[xy]|width|height)\b|({NUMBER})", re.I)
ACTION = re.compile(r"Action\W*(ADD|REMOVE)\b(?!\s+or\b)", re.I)
BOX_WORD = re.compile(r"bounding\s*box|\bbbox\b|\bbox_2d\b|\bbox\b", re.I)
BOX_END = re.compile(r"image\s*size|action\W|region\W", re.I)
FROM_TO = re.compile(rf"from\s+x\W*({NUMBER})\W+to\W*({NUMBER})\W+(?:and\s+)?y\W*({NUMBER})\W+to\W*({NUMBER})", re.I)
# "ImageSize: width=512, height=512", "W=512, H=512", "512 x 512", "512x512", "512 by 512" ("px" is taken out first)
IMAGE_SIZE = re.compile(r"image\s*size\W*(?:w(?:idth)?\W*)?(\d+(?:\.\d+)?)\s*(?:[x×]|by|\W+)\s*(?:h(?:eight)?\W*)?(\d+(?:\.\d+)?)", re.I)
THOUSANDS = re.compile(r"\d,\d{3}(?!\d)") # "1,000": a thousands comma, or numbers with no space after the comma


# One box: the text after a box word (keyword) or, with no box word anywhere, the whole reply (keyword None)
# keyword only matters for box_2d now; unnamed numbers are refused wherever they stand
# => ((x1, y1, x2, y2) as floats, None) or (None, why it cannot be read)
def read_box(part, keyword):
    if keyword and keyword.lower() == "box_2d":
        return None, "box_2d is Gemini's own 0..1000 format, not pixels: refused"
    if THOUSANDS.search(part): # "x1=1,000" would be read as 1, and "(100,200)" cannot be told from it
        return None, "the box has a number with a thousands comma (or no space after a comma): refused"
    if match := FROM_TO.search(part):
        a, b, c, d = (float(v) for v in match.groups())
        return (a, c, b, d), None
    named, waiting, unnamed = {}, [], 0
    for label, number in TOKEN.findall(part):
        if label:
            waiting.append(LABELS[label.lower()])
        elif waiting:
            name = waiting.pop(0)
            if name in named:
                return None, f"the box names {name} twice"
            named[name] = float(number)
            if set(named) == {"x1", "y1", "x2", "y2"}:
                return tuple(named[k] for k in ("x1", "y1", "x2", "y2")), None
            if set(named) == {"x", "y", "width", "height"}:
                return (named["x"], named["y"], named["x"] + named["width"], named["y"] + named["height"]), None
        else:
            unnamed += 1
    if not named and unnamed >= 4:
        return None, "the box has numbers without coordinate names (x/y order unknown): refused"
    return None, "could not read the critic's box"


# The critic's text => (("ADD" or "REMOVE", (x1, y1, x2, y2)), None), or (None, why it cannot be used)
def parse_critique(text, w, h):
    text = re.sub(r"(\d)\s*px\b", r"\1", text, flags=re.I) # "x1=10px", "1000 px": pixels are what the prompt asks for
    actions = list(ACTION.finditer(text))
    if not actions:
        return None, "could not read the critic's action"
    sizes = IMAGE_SIZE.findall(text)
    if sizes and tuple(float(v) for v in sizes[-1]) != (w, h):
        return None, f"the critic's image size {sizes[-1][0]} x {sizes[-1][1]} is not {w} x {h} (other units): refused"
    def after(word): # the text a box word introduces: up to the next ImageSize, Action or Region
        stop = BOX_END.search(text, word.end())
        return text[word.end():stop.start() if stop else len(text)]
    words = list(BOX_WORD.finditer(text))
    # The box is the last box word with at least 4 numbers after it ("this box covers 3 ponds" is prose). If it cannot be read,
    # the critique is refused: an earlier box may be a draft, and pairing it with the last action would apply the wrong fix
    words = [word for word in words if len(re.findall(NUMBER, after(word))) >= 4] or words[-1:]
    if words:
        box, why = read_box(after(words[-1]), words[-1].group(0))
    else:
        box, why = read_box(text, None)
    if box is None:
        return None, why
    x1, x2 = sorted((box[0], box[2]))
    y1, y2 = sorted((box[1], box[3]))
    if x1 < -2 or y1 < -2 or x2 > w + 2 or y2 > h + 2:
        return None, f"box ({x1:g}, {y1:g}, {x2:g}, {y2:g}) is outside the {w} x {h} image, refused"
    box = (max(round(x1), 0), max(round(y1), 0), min(round(x2), w), min(round(y2), h))
    if box[2] - box[0] < 1 or box[3] - box[1] < 1:
        return None, f"box {box} is empty"
    return (actions[-1].group(1).upper(), box), None


# (paste box, crop box): the box plus the margin inside the image, and the smallest square that holds it (at least MIN_SIDE),
# moved, not cut, to stay inside the image. If the image is too narrow for the square, the crop is the paste box
def crop_boxes(box, w, h):
    paste = (max(box[0] - CROP_MARGIN, 0), max(box[1] - CROP_MARGIN, 0), min(box[2] + CROP_MARGIN, w), min(box[3] + CROP_MARGIN, h))
    side = max(paste[2] - paste[0], paste[3] - paste[1], MIN_SIDE)
    if side > min(w, h):
        return paste, paste
    x0 = min(max((paste[0] + paste[2] - side) // 2, 0), w - side)
    y0 = min(max((paste[1] + paste[3] - side) // 2, 0), h - side)
    return paste, (x0, y0, x0 + side, y0 + side)


# Water mask of one crop, at the crop's size
def water_in_crop(crop, color):
    sent = crop.resize((SEND_SIDE, round(SEND_SIDE * crop.height / crop.width)), Image.BICUBIC)
    painted = llm.paint(CROP_PROMPT, [sent], sent.size)
    mask = extract_water_mask(sent, painted, color=color)
    return np.asarray(mask_image(mask).resize(crop.size, Image.NEAREST)) > 127


# One fix: reads the critic's box, paints its crop again, pastes it into the mask. Returns the new mask and a note for scores.csv
# The mask stays as it was if the box cannot be read, or if the crop came back unusable (counted as a step that changed nothing,
# not as a failed image: failing the image would leave out exactly the images with thin water)
def apply_fix(run, step, current, words):
    image = run.input
    parsed, why = parse_critique(words, *image.size)
    if parsed is None:
        return current, f"{why}, nothing changed"
    action, box = parsed
    paste, crop_box = crop_boxes(box, *image.size)
    crop = image.crop(crop_box)
    run.save(f"step_{step}_crop.png", crop)
    crop_mask, failed = tried(lambda: water_in_crop(crop, run.color))
    if failed:
        return current, f"{action} box={box}: crop {failed}"
    px0, py0, px1, py1 = paste
    cx, cy = crop_box[0], crop_box[1]
    new = crop_mask[py0 - cy:py1 - cy, px0 - cx:px1 - cx]
    current = current.copy()
    region = current[py0:py1, px0:px1]
    current[py0:py1, px0:px1] = (region | new) if action == "ADD" else (region & new)
    return current, f"{action} box={box} paste={paste} crop={crop_box}"


# generator_vs_critic_with_crop_and_paste: the critic sees only the input and the current mask, no rollback (it needs the score)
def generator_vs_critic_with_crop_and_paste(sample, band, n, redo=False):
    run, first = start_loop("generator_vs_critic_with_crop_and_paste", sample, band, n)
    current = extract_water_mask(run.input, first, color=run.color)
    for step in range(1, n + 1):
        words, failed = tried(lambda: ask_box_critic(run.input, overlay(run.input, current, run.color)))
        current, note = (current, failed) if failed else apply_fix(run, step, current, words)
        run.add(step, mask=current, text=words, note=note)


# generator_vs_oracle_critic_with_crop_and_paste: the critic sees the ground truth, and a worse step is rolled back.
# Every edit is saved and scored, even a worse one. Its result is its best step (data.result_row), never below its start
def generator_vs_oracle_critic_with_crop_and_paste(sample, band, n, redo=False):
    run, first = start_loop("generator_vs_oracle_critic_with_crop_and_paste", sample, band, n)
    current = extract_water_mask(run.input, first, color=run.color)
    best, best_iou = current.copy(), score(run.gt, current)["iou"]
    for step in range(1, n + 1):
        words, failed = tried(lambda: ask_box_critic(run.input, overlay(run.input, current, run.color), run.gt))
        current, note = (current, failed) if failed else apply_fix(run, step, current, words)
        iou = score(run.gt, current)["iou"]
        run.add(step, mask=current, text=words, note=note + (" -> worse, rolled back" if iou < best_iou else ""))
        if iou > best_iou:
            best, best_iou = current.copy(), iou
        elif iou < best_iou:
            current = best.copy()


METHODS = {f.__name__: f for f in (zero_shot, voting, self_refine, generator_vs_critic, generator_vs_critic_with_crop_and_paste,
                                    generator_vs_oracle_critic, generator_vs_oracle_critic_with_crop_and_paste, oracle_generator)}
LOOP_METHODS = [m for m in METHODS if m not in ("zero_shot", "voting", "oracle_generator")]

# The prompts each method sends, for the fingerprint in run.json (data.check: a run made with other prompts is stale)
PROMPTS = {
    "zero_shot": [ZERO_SHOT_PROMPT], "voting": [], "self_refine": [SELF_REFINE_PROMPT],
    "generator_vs_critic": [CRITIC_PROMPT, GENERATOR_PROMPT],
    "generator_vs_critic_with_crop_and_paste": [BOX_CRITIC_PROMPT, size_note("W", "H"), CROP_PROMPT],
    "generator_vs_oracle_critic": [ORACLE_CRITIC_PROMPT, size_note("W", "H"), FIX_PROMPT],
    "generator_vs_oracle_critic_with_crop_and_paste": [ORACLE_CRITIC_PROMPT, size_note("W", "H"), CROP_PROMPT],
    "oracle_generator": [ORACLE_GENERATOR_PROMPT],
}


# Fingerprint of the exact prompt text a method sends for one band and dataset (optical: after the word swap).
# The critic's own words, filled in at run time, are not part of it
def prompt_fingerprint(method, band, dataset):
    rewrite = optical_prompt(dataset) if band == OPTICAL else (lambda prompt: prompt)
    return hashlib.sha256("\n".join(rewrite(p) for p in PROMPTS[method]).encode()).hexdigest()[:16]
