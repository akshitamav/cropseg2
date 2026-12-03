# The eight methods. Each has run(sample, band, n, redo) and saves its steps with data.Run
# "generator" = the model that paints the water, "critic" = the model that judges an attempt, "oracle" = uses the ground truth
# (a ceiling, it cannot run on a new image). Every critic, and self_refine, sees the generator's last picture as it came back
# The prompts are in prompts.py. They say "blue": for the optical pictures run.py swaps it for magenta and the SAR words for optical ones
import hashlib
import re
from collections.abc import Callable
from typing import Protocol
import numpy as np
from PIL import Image
from llm import CallFailed, LLM, ServiceDown, model_folder
from data import OPTICAL, Run, Sample, StaleRun, check, fingerprint, planned_n, read_rows, run_dir
from masks import Labels, extract_water_mask, ground_truth_picture, score
from prompts import (BOX_CRITIC_PROMPT, CRITIC_PROMPT, CROP_PROMPT, FIX_PROMPT, GENERATOR_PROMPT, OPTICAL_PICTURE, ORACLE_CRITIC_PROMPT,
                     ORACLE_GENERATOR_PROMPT, SELF_REFINE_PROMPT, SIZE_NOTE, ZERO_SHOT_PROMPT, optical_swaps)


# The prompts of this file for the optical picture of a dataset: water is painted magenta (water can be blue in the picture),
# and the SAR words become the optical ones (prompts.optical_swaps). Stops if a SAR word is left
def optical_prompt(dataset: str) -> Callable[[str], str]:
    swaps = optical_swaps(*OPTICAL_PICTURE[dataset])

    def rewrite(prompt: str) -> str:
        prompt = re.sub(r"\bblue\b", "magenta", prompt) # first, the water descriptions say blue on purpose
        for old, new in swaps:
            prompt = prompt.replace(old, new)
        assert not re.search(r"\bSAR\b|radar|backscatter", prompt, re.I), f"a SAR word is left in the prompt: {prompt}"
        return prompt
    return rewrite


# ---------------------------------------------------------------- zero_shot, voting, oracle_generator

# zero_shot: n independent calls of one prompt, saved calls are kept (redo starts over). The baseline of every other method
def zero_shot(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run = Run("zero_shot", band, sample, llm, resume=not redo, depends={"n": n})
    for call in range(len(run.rows) + 1, n + 1):
        run.add(call, painted=retried(run, call, lambda: llm.paint(ZERO_SHOT_PROMPT, [run.input], run.input.size)))


# One call of a call method. A failed model call (llm.CallFailed) is written to failures.csv, so the failure rate can be reported, and
# the call is made again: the image gets its n calls, and one failed call does not give up the image. llm.MAX_FAILS_IN_A_ROW failed
# calls in a row do (llm.ServiceDown, also written). Any other error is a bug in our code: it is not logged as a model failure
def retried[T](run: Run, call: int, make: Callable[[], T]) -> T:
    while True:
        try:
            return make()
        except CallFailed as e:
            run.log_failure(call, e)
        except ServiceDown as e:
            run.log_failure(call, e)
            raise


# The start of every loop method = zero-shot call 1 of the same image. zero_shot must be run first: making call 1 here would leave a
# one-call zero-shot run that looks finished (its n would be 1), and the loops would be compared against a single call
def first_attempt(llm: LLM, sample: Sample, band: str) -> Image.Image:
    folder = run_dir("zero_shot", band, sample, model_folder(llm.model))
    if not (folder / "step_1_output.png").exists():
        raise RuntimeError("no zero-shot call 1 for this image: run zero_shot first, it is the start of every loop method")
    if problem := check(folder, sample, band, "zero_shot", model_folder(llm.model)):
        raise StaleRun(f"its zero-shot start is stale ({problem}): run zero_shot with --redo first")
    return Image.open(folder / "step_1_output.png").convert("RGB")


# voting: no calls. A pixel is water if more than half of the saved zero-shot calls say so (a tie is land)
def voting(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    folder = run_dir("zero_shot", band, sample, model_folder(llm.model))
    rows = read_rows(folder)
    if not rows:
        raise RuntimeError("no zero-shot calls found, run zero_shot first")
    if problem := check(folder, sample, band, "zero_shot", model_folder(llm.model)):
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
    run = Run("voting", band, sample, llm, depends={"n": n, "votes": [fingerprint(m) for m in masks]})
    run.add(1, mask=votes.mean(axis=0) > 0.5, note=f"majority of {len(rows)} zero-shot calls")


# oracle_generator: the generator is shown the true mask and only has to paint it, n independent calls
#   IoU near 1: the generator draws what it is shown, so what the oracle critic methods lose is in the words
#   IoU far from 1: even a perfect instruction is not drawn well, the generator is the limit
def oracle_generator(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run = Run("oracle_generator", band, sample, llm, resume=not redo, depends={"n": n})
    truth = ground_truth_picture(run.gt)
    for call in range(len(run.rows) + 1, n + 1):
        run.add(call, painted=retried(run, call, lambda: llm.paint(ORACLE_GENERATOR_PROMPT, [run.input, truth], run.input.size)))


# ---------------------------------------------------------------- loop methods: step 0 is zero-shot call 1, then n cycles

# One call inside a loop. A failed model call (llm.CallFailed: no picture, an unreadable picture, an API error) becomes a step that
# changes nothing, noted in scores.csv: failing the whole image would drop exactly the images the model struggles with.
# Only CallFailed is caught: a bug in our own code crashes the image loudly, and llm.StopRun stops the run
def tried[T](call: Callable[[], T]) -> tuple[T | None, str | None]:
    try:
        return call(), None
    except CallFailed as e:
        return None, f"call failed ({str(e)[:100]}), nothing changed"


# Saves a step that kept the current picture
def unchanged(run: Run, step: int, current: Image.Image, note: str, text: str | None = None) -> None:
    run.add(step, mask=extract_water_mask(run.input, current, run.color, run.thresholds), text=text, note=note)


def start_loop(llm: LLM, method: str, sample: Sample, band: str, n: int) -> tuple[Run, Image.Image]:
    current = first_attempt(llm, sample, band)
    run = Run(method, band, sample, llm, depends={"start": fingerprint(current), "n": n})
    first = read_rows(run_dir("zero_shot", band, sample, model_folder(llm.model)))[0] # step 0 is that call's picture
    llm.last_model_version, llm.last_reply = first.get("model_version", ""), first.get("reply", "")
    run.add(0, painted=current, note="zero-shot start")
    return run, current


# self_refine: the model sees the input and its last attempt and makes a better one, n times
def self_refine(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run, current = start_loop(llm, "self_refine", sample, band, n)
    for step in range(1, n + 1):
        new, failed = tried(lambda: llm.paint(SELF_REFINE_PROMPT, [run.input, current], run.input.size))
        if failed:
            unchanged(run, step, current, failed)
        else:
            assert new is not None # no error, so there is a picture
            current = new
            run.add(step, painted=current)


# generator_vs_critic: each cycle the critic writes a critique, the generator paints again from the words only
# (not the attempt): can written feedback alone steer it
def generator_vs_critic(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run, current = start_loop(llm, "generator_vs_critic", sample, band, n)
    for cycle in range(1, n + 1):
        critique, failed = tried(lambda: llm.ask(CRITIC_PROMPT, [run.input, current]))
        if not failed:
            assert critique is not None # no error, so there is a critique
            new, failed = tried(lambda: llm.paint(GENERATOR_PROMPT, [run.input], run.input.size, critique=critique))
        if failed:
            unchanged(run, cycle, current, failed, critique)
        else:
            assert new is not None
            current = new
            run.add(cycle, painted=current, text=critique)


# One fix from a box critic, `shown` = the generator's last picture. truth=None: the critic without the ground truth
def ask_box_critic(llm: LLM, image: Image.Image, shown: Image.Image, truth: Labels | None = None) -> str:
    if truth is None:
        return llm.ask(BOX_CRITIC_PROMPT + SIZE_NOTE.format(w=image.width, h=image.height), [image, shown])
    return llm.ask(ORACLE_CRITIC_PROMPT + SIZE_NOTE.format(w=image.width, h=image.height), [image, shown, ground_truth_picture(truth)])


# generator_vs_oracle_critic: like generator_vs_critic, but the critic also sees the ground truth and names ONE fix with a box
# (several fixes at once contradicted each other in earlier runs). The generator only gets the words
def generator_vs_oracle_critic(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run, current = start_loop(llm, "generator_vs_oracle_critic", sample, band, n)
    for cycle in range(1, n + 1):
        fix, failed = tried(lambda: ask_box_critic(llm, run.input, current, run.gt))
        if not failed:
            assert fix is not None
            new, failed = tried(lambda: llm.paint(FIX_PROMPT, [run.input], run.input.size, fix=fix))
        if failed:
            unchanged(run, cycle, current, failed, fix)
        else:
            assert new is not None
            current = new
            run.add(cycle, painted=current, text=fix)


# ---------------------------------------------------------------- crop and paste
# The model redraws the whole picture on every call, so fixing one corner changes the rest. Here only one tile is redrawn:
#   1. the critic names one box (and ADD or REMOVE, which is recorded but not used: the tile is pasted as the model painted it)
#   2. a square around the box is cropped out of the input and painted again (square: image models answer in a few fixed shapes,
#      a long thin crop came back re-framed; the square also gives the model context around a thin box)
#   3. the model's painted tile, resized back to the crop's size (llm.paint says so in the output), is pasted into the current
#      picture as it is. The mask is read from the stitched picture, like any other model picture
#   4. oracle only: if the IoU got worse than the best so far, the next cycle starts from the best picture (rollback)

CROP_MARGIN = 8 # extra pixels around the box before it is made square, so the edge of the water is in the crop
MIN_SIDE = 64 # the smallest crop sent, the model needs something to look at
SEND_SIDE = 512 # crops are enlarged to this before sending, models do better with a bigger picture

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
LABELS: dict[str, str] = {"x1": "x1", "xmin": "x1", "x_min": "x1", "y1": "y1", "ymin": "y1", "y_min": "y1",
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
def read_box(part: str, keyword: str | None) -> tuple[tuple[float, float, float, float] | None, str | None]:
    if keyword and keyword.lower() == "box_2d":
        return None, "box_2d is Gemini's own 0..1000 format, not pixels: refused"
    if THOUSANDS.search(part): # "x1=1,000" would be read as 1, and "(100,200)" cannot be told from it
        return None, "the box has a number with a thousands comma (or no space after a comma): refused"
    if match := FROM_TO.search(part):
        a, b, c, d = (float(v) for v in match.groups())
        return (a, c, b, d), None
    named: dict[str, float] = {}
    waiting: list[str] = []
    unnamed = 0
    for label, number in TOKEN.findall(part):
        if label:
            waiting.append(LABELS[label.lower()])
        elif waiting:
            name = waiting.pop(0)
            if name in named:
                return None, f"the box names {name} twice"
            named[name] = float(number)
            if set(named) == {"x1", "y1", "x2", "y2"}:
                return (named["x1"], named["y1"], named["x2"], named["y2"]), None
            if set(named) == {"x", "y", "width", "height"}:
                return (named["x"], named["y"], named["x"] + named["width"], named["y"] + named["height"]), None
        else:
            unnamed += 1
    if not named and unnamed >= 4:
        return None, "the box has numbers without coordinate names (x/y order unknown): refused"
    return None, "could not read the critic's box"


# The critic's text => (("ADD" or "REMOVE", (x1, y1, x2, y2)), None), or (None, why it cannot be used)
def parse_critique(text: str, w: int, h: int) -> tuple[tuple[str, tuple[int, int, int, int]] | None, str | None]:
    text = re.sub(r"(\d)\s*px\b", r"\1", text, flags=re.I) # "x1=10px", "1000 px": pixels are what the prompt asks for
    actions = list(ACTION.finditer(text))
    if not actions:
        return None, "could not read the critic's action"
    sizes = IMAGE_SIZE.findall(text)
    if sizes and tuple(float(v) for v in sizes[-1]) != (w, h):
        return None, f"the critic's image size {sizes[-1][0]} x {sizes[-1][1]} is not {w} x {h} (other units): refused"
    def after(word: re.Match[str]) -> str: # the text a box word introduces: up to the next ImageSize, Action or Region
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


# The crop box: the smallest square that holds the box plus the margin (at least MIN_SIDE), moved, not cut, to stay inside the
# image. If the image is too narrow for the square, the box plus the margin
def crop_box(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    grown = (max(box[0] - CROP_MARGIN, 0), max(box[1] - CROP_MARGIN, 0), min(box[2] + CROP_MARGIN, w), min(box[3] + CROP_MARGIN, h))
    side = max(grown[2] - grown[0], grown[3] - grown[1], MIN_SIDE)
    if side > min(w, h):
        return grown
    x0 = min(max((grown[0] + grown[2] - side) // 2, 0), w - side)
    y0 = min(max((grown[1] + grown[3] - side) // 2, 0), h - side)
    return (x0, y0, x0 + side, y0 + side)


# The model's painted tile of one crop, at the crop's size. The crop is enlarged to SEND_SIDE before it is sent (models do better
# with a bigger picture); llm.paint resizes the reply back to the crop's size and says so
def paint_crop(llm: LLM, crop: Image.Image) -> Image.Image:
    sent = crop.resize((SEND_SIDE, round(SEND_SIDE * crop.height / crop.width)), Image.Resampling.BICUBIC)
    return llm.paint(CROP_PROMPT, [sent], crop.size)


# One fix: reads the critic's box, paints its crop again, pastes the tile into the picture. Returns the new picture and a note
# for scores.csv. The picture stays as it was if the box cannot be read, or if the crop call failed (counted as a step that changed
# nothing, not as a failed image: failing the image would leave out exactly the images with thin water)
def apply_fix(run: Run, step: int, current: Image.Image, words: str) -> tuple[Image.Image, str]:
    image = run.input
    parsed, why = parse_critique(words, *image.size)
    if parsed is None:
        return current, f"{why}, nothing changed"
    action, box = parsed
    square = crop_box(box, *image.size)
    crop = image.crop(square)
    run.save(f"step_{step}_crop.png", crop)
    tile, failed = tried(lambda: paint_crop(run.llm, crop))
    if failed or tile is None:
        return current, f"{action} box={box}: crop {failed}"
    current = current.copy()
    current.paste(tile, square[:2])
    return current, f"{action} box={box} crop={square}"


# generator_vs_critic_with_crop_and_paste: the critic sees only the input and the current picture, no rollback (it needs the score)
def generator_vs_critic_with_crop_and_paste(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run, current = start_loop(llm, "generator_vs_critic_with_crop_and_paste", sample, band, n)
    for step in range(1, n + 1):
        words, failed = tried(lambda: ask_box_critic(llm, run.input, current))
        if failed:
            note = failed
        else:
            assert words is not None
            current, note = apply_fix(run, step, current, words)
        run.add(step, painted=current, text=words, note=note)


# generator_vs_oracle_critic_with_crop_and_paste: the critic sees the ground truth, and a worse step is rolled back.
# Every edit is saved and scored, even a worse one. Its result is its best step (data.result_row), never below its start
def generator_vs_oracle_critic_with_crop_and_paste(llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None:
    run, current = start_loop(llm, "generator_vs_oracle_critic_with_crop_and_paste", sample, band, n)

    def iou_of(picture: Image.Image) -> float:
        return float(score(run.gt, extract_water_mask(run.input, picture, run.color, run.thresholds))["iou"])
    best, best_iou = current, iou_of(current)
    for step in range(1, n + 1):
        words, failed = tried(lambda: ask_box_critic(llm, run.input, current, run.gt))
        if failed:
            note = failed
        else:
            assert words is not None
            current, note = apply_fix(run, step, current, words)
        iou = iou_of(current)
        run.add(step, painted=current, text=words, note=note + (" -> worse, rolled back" if iou < best_iou else ""))
        if iou > best_iou:
            best, best_iou = current, iou
        elif iou < best_iou:
            current = best



class Method(Protocol): # every method above
    def __call__(self, llm: LLM, sample: Sample, band: str, n: int, redo: bool = False) -> None: ...


METHODS: dict[str, Method] = {f.__name__: f for f in (zero_shot, voting, self_refine, generator_vs_critic, generator_vs_critic_with_crop_and_paste,
                                    generator_vs_oracle_critic, generator_vs_oracle_critic_with_crop_and_paste, oracle_generator)}
LOOP_METHODS = [m for m in METHODS if m not in ("zero_shot", "voting", "oracle_generator")]

# The prompts each method sends, for the fingerprint in run.json (data.check: a run made with other prompts is stale)
PROMPTS: dict[str, list[str]] = {
    "zero_shot": [ZERO_SHOT_PROMPT], "voting": [], "self_refine": [SELF_REFINE_PROMPT],
    "generator_vs_critic": [CRITIC_PROMPT, GENERATOR_PROMPT],
    "generator_vs_critic_with_crop_and_paste": [BOX_CRITIC_PROMPT, SIZE_NOTE.format(w="W", h="H"), CROP_PROMPT],
    "generator_vs_oracle_critic": [ORACLE_CRITIC_PROMPT, SIZE_NOTE.format(w="W", h="H"), FIX_PROMPT],
    "generator_vs_oracle_critic_with_crop_and_paste": [ORACLE_CRITIC_PROMPT, SIZE_NOTE.format(w="W", h="H"), CROP_PROMPT],
    "oracle_generator": [ORACLE_GENERATOR_PROMPT],
}


# Fingerprint of the exact prompt text a method sends for one band and dataset (optical: after the word swap).
# The critic's own words, filled in at run time, are not part of it
def prompt_fingerprint(method: str, band: str, dataset: str) -> str:
    rewrite = optical_prompt(dataset) if band == OPTICAL else (lambda prompt: prompt)
    return hashlib.sha256("\n".join(rewrite(p) for p in PROMPTS[method]).encode()).hexdigest()[:16]
