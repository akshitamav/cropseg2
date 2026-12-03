# Everything about masks: from the model's picture to a mask, drawing masks, scoring them
from collections.abc import Sequence
from typing import Any
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

Mask = NDArray[np.bool_] # True = water, one value per pixel
Labels = NDArray[np.uint8] # a ground truth: WATER, NO_DATA or 0 (land) per pixel
Thresholds = tuple[int, int | None] # (bluer_by, blue_by)
Shape = Sequence[Sequence[float]] # one polygon: a list of [x, y]

WATER, NO_DATA = 255, 128 # gray levels in ground_truth.png, anything else is land, NO_DATA is not scored

# The colour the model is asked to paint the water in, per band: (channels that go up, the other channels, our RGB of it)
#   SAR is gray, so blue stands out. On the optical pictures water is often blue already (false colour, true colour),
#   so blue cannot be told apart from the picture there: they use magenta, which no water or land has
COLORS: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, int, int]]] = {"blue": ((2,), (0, 1), (0, 80, 255)), "magenta": ((0, 2), (1,), (255, 0, 255))}
PAINT_COLOR: dict[str, str] = {"VH": "blue", "optical_rgb": "magenta"}


# Water = the pixels that moved towards the paint colour (hue = mean of its channels minus the mean of the others,
# integer means, so blue is exactly the old blue minus the mean of red and green)
#   bluer_by: the hue went up by at least this much
#   blue_by: each of the colour's channels went up by at least this much, or to the top (255) when it was already within blue_by
#   of it. None = no such rule
# Blue (the gray SAR pictures): any colour in the reply is paint, dark or bright. Gemini paints by lowering red and green and
#   leaving blue about the same, so the channel rule missed its paint (pilot 2026-11-13: 76 of ~5,000 painted pixels on one reply).
#   bluer_by = 10 from calibrate_reader.py: JPEG colour noise on 10 replies outside the test set is 5 (99.9th percentile)
# Magenta (optical): set by hand on blue before any run, not yet calibrated for any model
# One reader per MODEL: each model paints its own blue and adds its own JPEG noise, so the cutoff of one model is not used for another.
#   A model is added here only after calibrate_reader.py --model <name> measured it (the number printed there is the blue bluer_by)
# analyze.py thresholds shows how much the scores move with them; they are kept in every run.json, so a change makes old runs stale
THRESHOLDS: dict[str, dict[str, Thresholds]] = { # model => paint colour => (bluer_by, blue_by)
    "gemini-nano-banana-2.1": {"blue": (10, None), "magenta": (25, 10)}, # noise 5.0, cutoff 10 (runs_calibration/<model>/result.json)
    "gemini-3.1-flash-lite-image": {"blue": (10, None), "magenta": (25, 10)}, # noise 9.0, cutoff 10: the same value, a thinner margin
    "black-forest-labs/flux.2-klein-4b": {"blue": (15, None), "magenta": (25, 10)}, # noise 13.0, cutoff 15 (2026-11-30); magenta hand-set
    "black-forest-labs/flux-3-image": {"blue": (10, None), "magenta": (25, 10)}, # noise 1.0, cutoff 10 (2026-12-01, 10 replies, 768 px)
    "black-forest-labs/flux-3-image-klein": {"blue": (10, None), "magenta": (25, 10)}, # noise 5.0, cutoff 10 (2026-12-02, 10 replies, 1024 px)
    "fake": {"blue": (10, None), "magenta": (25, 10)}, # paints with overlay() below, which is read back at 10
}


# The reader of a model and paint colour. Stops for a model that was not calibrated, so its scores are never made with another model's cutoff
def thresholds_for(model: str, color: str) -> Thresholds:
    if model not in THRESHOLDS:
        raise ValueError(f"no mask reader for {model}: run calibrate_reader.py --model {model} (add --provider for a non-Gemini model) "
                         f"on non-test pictures, then add its cutoff to masks.THRESHOLDS")
    if color not in THRESHOLDS[model]:
        raise ValueError(f"{model} has no {color} reader in masks.THRESHOLDS: calibrate_reader.py measures blue; add the "
                         f"{color} entry by hand (magenta is not calibrated for any model)")
    return THRESHOLDS[model][color]


def extract_water_mask(original: Image.Image, painted: Image.Image, color: str, thresholds: Thresholds) -> Mask:
    bluer_by, blue_by = thresholds
    assert painted.size == original.size, f"picture {painted.size} and input {original.size} differ: llm.paint resizes, and says so"
    before = np.asarray(original.convert("RGB"), dtype=np.int16) # int16 so differences can be negative
    after = np.asarray(painted.convert("RGB"), dtype=np.int16)
    up, other, _ = COLORS[color]

    def hue(a: NDArray[np.int16]) -> NDArray[np.int16]:
        return a[:, :, list(up)].sum(axis=2) // len(up) - a[:, :, list(other)].sum(axis=2) // len(other)

    toward = hue(after) - hue(before) >= bluer_by
    if blue_by is None:
        return toward
    need = np.minimum(blue_by, 255 - before[:, :, list(up)])
    more = np.all(after[:, :, list(up)] - before[:, :, list(up)] >= need, axis=2)
    return toward & more


# Mean of every k x k square of the picture, smooths the speckle (analyze.py baseline and select_images.py use it)
def box_mean(a: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    padded = np.pad(a, k // 2, mode="edge")
    return np.mean([padded[i:i + a.shape[0], j:j + a.shape[1]] for i in range(k) for j in range(k)], axis=0)

# Paints a mask onto an image in the colour we ask the models for: 40% original, 60% colour, and the colour's own channels at
# least 10 above the original (or at 255), so that extract_water_mask reads every painted pixel back, near-white ones too
def overlay(image: Image.Image, mask: Mask, color: str = "blue") -> Image.Image:
    up, _, rgb = COLORS[color]
    pixels = np.asarray(image.convert("RGB")).astype(float)
    painted = 0.4 * pixels[mask] + 0.6 * np.array(rgb)
    for c in up:
        painted[:, c] = np.maximum(painted[:, c], np.minimum(pixels[mask][:, c] + 10, 255))
    pixels[mask] = painted
    return Image.fromarray(np.round(pixels).astype(np.uint8))

# Fills the polygons (lists of [x, y]) and cuts the holes out again, returns a True/False mask of this size
def polygons_to_mask(polygons: Sequence[Shape], holes: Sequence[Shape], size: tuple[int, int]) -> Mask:
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for color, shapes in ((255, polygons), (0, holes)): # polygons first, then holes on top
        for shape in shapes:
            if len(shape) >= 3: # fewer than 3 points is not an area
                draw.polygon([tuple(point) for point in shape], fill=color)
    return np.asarray(canvas) > 127

# A mask as a black and white picture (white = water)
def mask_image(mask: Mask) -> Image.Image:
    return Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))

# The ground truth as a picture for the oracle critic (white = water, black = land, gray = no data)
def ground_truth_picture(gt: Labels) -> Image.Image:
    rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    rgb[gt == WATER] = 255
    rgb[gt == NO_DATA] = 128
    return Image.fromarray(rgb)

# Scores a mask against the ground truth, no-data pixels are left out
#   iou = water in both / water in either, precision = share of the guess that is water, recall = share of the water found
#   iou_land, mean_iou = the same for land and the mean of both, accuracy = share of right pixels
#   area_ratio = painted water / labeled water (NaN if the label has no water), false_alarm = share of the land painted, painted_share = share of the image painted
def score(gt: Labels, mask: Mask) -> dict[str, Any]:
    assert gt.shape == mask.shape, f"mask {mask.shape} and ground truth {gt.shape} are not the same size"
    valid = gt != NO_DATA
    truth = (gt == WATER) & valid
    guess = mask & valid
    both = int((truth & guess).sum())
    either = int((truth | guess).sum())
    n_truth, n_guess = int(truth.sum()), int(guess.sum())
    iou = both / either if either else 1.0 # no water in either = perfect
    precision = both / n_guess if n_guess else (1.0 if n_truth == 0 else 0.0)
    recall = both / n_truth if n_truth else (1.0 if n_guess == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    land_truth, land_guess = valid & ~truth, valid & ~guess # the same for the land class
    land_union = int((land_truth | land_guess).sum())
    land_iou = int((land_truth & land_guess).sum()) / land_union if land_union else 1.0
    accuracy = (int((truth == guess)[valid].sum()) / int(valid.sum())) if valid.any() else 1.0
    n_land = int((valid & ~truth).sum())
    area_ratio = n_guess / n_truth if n_truth else float("nan") # 1 = the same amount of water as the label, above 1 = paints too much. Not defined without water
    false_alarm = int((guess & ~truth).sum()) / max(n_land, 1) # share of the land that is marked as water
    painted_share = n_guess / max(int(valid.sum()), 1) # share of the whole image painted as water, for images without water
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1, "iou_land": land_iou,
            "mean_iou": (iou + land_iou) / 2, "accuracy": accuracy, "area_ratio": area_ratio, "false_alarm": false_alarm,
            "painted_share": painted_share, "n_pred": n_guess, "n_truth": n_truth, "n_both": both}
