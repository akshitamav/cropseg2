# Everything about masks: from the model's picture to a mask, drawing masks, scoring them
import numpy as np
from PIL import Image, ImageDraw

WATER, NO_DATA = 255, 128 # gray levels in ground_truth.png, anything else is land, NO_DATA is not scored

# The colour the model is asked to paint the water in, per band: (channels that go up, the other channels, our RGB of it)
#   SAR is gray, so blue stands out. On the optical pictures water is often blue already (false colour, true colour),
#   so blue cannot be told apart from the picture there: they use magenta, which no water or land has
COLORS = {"blue": ((2,), (0, 1), (0, 80, 255)), "magenta": ((0, 2), (1,), (255, 0, 255))}
PAINT_COLOR = {"VH": "blue", "optical_rgb": "magenta"}


# Water = the pixels that moved towards the paint colour (hue = mean of its channels minus the mean of the others,
# integer means, so blue is exactly the old blue minus the mean of red and green)
#   bluer_by: the hue went up by at least this much
#   blue_by: each of the colour's channels went up by at least this much, or to the top (255) when it was already within blue_by
#   of it. None = no such rule
# Blue (the gray SAR pictures): any colour in the reply is paint, dark or bright. Gemini paints by lowering red and green and
#   leaving blue about the same, so the channel rule missed its paint (pilot 2026-11-13: 76 of ~5,000 painted pixels on one reply).
#   bluer_by = 10 from calibrate_reader.py: JPEG colour noise on 10 replies outside the test set is 5 (99.9th percentile)
# Magenta (optical): set by hand on blue before any run, not yet calibrated
# analyze.py thresholds shows how much the scores move with them; both are kept in every run.json, so a change makes old runs stale
THRESHOLDS = {"blue": (10, None), "magenta": (25, 10)} # (bluer_by, blue_by)


def extract_water_mask(original, painted, color="blue", thresholds=None):
    bluer_by, blue_by = thresholds or THRESHOLDS[color]
    if painted.size != original.size:
        painted = painted.resize(original.size, Image.BILINEAR) # some calls come back at another size
    before = np.asarray(original.convert("RGB"), dtype=np.int16) # int16 so differences can be negative
    after = np.asarray(painted.convert("RGB"), dtype=np.int16)
    up, other, _ = COLORS[color]

    def hue(a):
        return a[:, :, list(up)].sum(axis=2) // len(up) - a[:, :, list(other)].sum(axis=2) // len(other)

    toward = hue(after) - hue(before) >= bluer_by
    if blue_by is None:
        return toward
    need = np.minimum(blue_by, 255 - before[:, :, list(up)])
    more = np.all(after[:, :, list(up)] - before[:, :, list(up)] >= need, axis=2)
    return toward & more


# How far the model's picture is shifted against the input, in pixels: the peak of the cross-correlation of the brightness,
# on the pixels that were not painted (painting changes the water, the land pins down the shift). 0 = lined up
# The masks are scored pixel by pixel, so a moved or re-framed picture scores low for the wrong reason. A diagnostic, not exact:
# selftest.py moves painted pictures (also blurred and JPEG-compressed) of the 60 test images by known amounts, all within 2 px
# A picture almost all painted has nothing left to line up on (3 test tiles that are 98-100% water gave false shifts of 85-235 px):
# below MIN_UNPAINTED of the pixels the shift is not measured, NaN (the test images are at 0-2% or at 34% and more)
# Black pixels (no data, or darker than the gray range, or the empty edge of a moved picture) have no texture and are left out
# The search goes up to MAX_SHIFT px each way, because a far peak is a false match (with the SAR reader at 10, a blurred 66%-water
# tile moved by 6 px read 155 px without the limit). A peak at the edge of the search is reported as MAX_SHIFT: "MAX_SHIFT or more".
# Tested (selftest.py, 2026-11-13) on the 60 SAR images moved by 0-21 px, exact, blurred and JPEG: 0 of 900 off by more than 2 px.
# Limit: a much larger shift can be missed. Moved by 85 px, 2 of 56 images read 0 (41 read MAX_SHIFT). All 28 real replies so far: 0
MIN_UNPAINTED = 0.1
MAX_SHIFT = 32

def misalignment(original, painted, color="blue"):
    if painted.size != original.size:
        painted = painted.resize(original.size, Image.BILINEAR)
    a, b = (np.asarray(p.convert("L"), dtype=float) for p in (original, painted))
    keep = ~extract_water_mask(original, painted, color=color) & (a > 0) & (b > 0)
    if keep.mean() < MIN_UNPAINTED:
        return float("nan")
    a, b = ((x - x[keep].mean()) * keep for x in (a, b))
    corr = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    k = np.fft.fft2(keep.astype(float))
    overlap = np.fft.ifft2(k * np.conj(k)).real # pixels kept in both at each shift, so the shared mask does not favour 0
    rows, cols = (np.fft.fftfreq(n, 1 / n).round().astype(int) for n in a.shape) # the shift of each row and column: 0, 1, .., -1
    near = (np.abs(rows)[:, None] <= MAX_SHIFT) & (np.abs(cols)[None, :] <= MAX_SHIFT)
    peak = np.unravel_index(np.argmax(np.where(near, corr / np.maximum(overlap, 1), -np.inf)), a.shape)
    dy, dx = rows[peak[0]], cols[peak[1]]
    if max(abs(dy), abs(dx)) >= MAX_SHIFT:
        return float(MAX_SHIFT) # at the edge of the search: this much or more
    return float(np.hypot(dy, dx))


# Mean of every k x k square of the picture, smooths the speckle (analyze.py baseline and select_images.py use it)
def box_mean(a, k):
    padded = np.pad(a, k // 2, mode="edge")
    return np.mean([padded[i:i + a.shape[0], j:j + a.shape[1]] for i in range(k) for j in range(k)], axis=0)

# Paints a mask onto an image in the colour we ask the models for: 40% original, 60% colour, and the colour's own channels at
# least 10 above the original (or at 255), so that extract_water_mask reads every painted pixel back, near-white ones too
def overlay(image, mask, color="blue"):
    up, _, rgb = COLORS[color]
    pixels = np.asarray(image.convert("RGB")).astype(float)
    painted = 0.4 * pixels[mask] + 0.6 * np.array(rgb)
    for c in up:
        painted[:, c] = np.maximum(painted[:, c], np.minimum(pixels[mask][:, c] + 10, 255))
    pixels[mask] = painted
    return Image.fromarray(np.round(pixels).astype(np.uint8))

# The model's picture as the critic sees it: the mask taken from it, painted on the input in our colour
# So the critic judges exactly what is scored, the same kind of picture as in the crop and paste methods
def mask_overlay(image, painted, color="blue"):
    return overlay(image, extract_water_mask(image, painted, color=color), color)

# Fills the polygons (lists of [x, y]) and cuts the holes out again, returns a True/False mask of this size
def polygons_to_mask(polygons, holes, size):
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for color, shapes in ((255, polygons), (0, holes)): # polygons first, then holes on top
        for shape in shapes:
            if len(shape) >= 3: # fewer than 3 points is not an area
                draw.polygon([tuple(point) for point in shape], fill=color)
    return np.asarray(canvas) > 127

# A mask as a black and white picture (white = water)
def mask_image(mask):
    return Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))

# The ground truth as a picture for the oracle critic (white = water, black = land, gray = no data)
def ground_truth_picture(gt):
    rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    rgb[gt == WATER] = 255
    rgb[gt == NO_DATA] = 128
    return Image.fromarray(rgb)

# Scores a mask against the ground truth, no-data pixels are left out
#   iou = water in both / water in either, precision = share of the guess that is water, recall = share of the water found
#   iou_land, mean_iou = the same for land and the mean of both, accuracy = share of right pixels
#   area_ratio = painted water / labeled water (NaN if the label has no water), false_alarm = share of the land painted, painted_share = share of the image painted
def score(gt, mask):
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
