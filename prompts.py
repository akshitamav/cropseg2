# Every prompt sent to a model, in one place. The text is fingerprinted into each run's run.json (methods.prompt_fingerprint),
# so any change to a prompt here makes the saved runs that sent it stale
# The prompts say SAR and blue: for the optical pictures run.py swaps in magenta and the optical words (methods.optical_prompt,
# with OPTICAL_PICTURE and optical_swaps below)

ALL_GENERATORS_FINAL_INSTRUCTION = (
    "Do not add blue anywhere that there is not an indication of water."
    "Return an image of exactly the dimensions that were provided as an input."
)


# zero_shot (and so the start of every loop method, which is zero-shot call 1): one picture in, the painted picture back.
# Also calibrate_reader.py, on the 10 calibration pictures. The same water hint and size request as every other painting prompt,
# so that a loop and zero-shot differ only by the loop
ZERO_SHOT_PROMPT = ("This is a SAR (radar) satellite image. Water appears dark and smooth. Highlight any water with a blue overlay. "
                    "Return the image at the same size.")

# oracle_generator: the input and the true mask in, the generator only has to paint the mask it is shown
ORACLE_GENERATOR_PROMPT = (
    "I am showing you two images of the same area. The first is a SAR (radar) satellite image. "
    "The second is the true water mask for it (white = water, black = not water, gray = unknown). "
    "Produce a new version of the first image with a blue overlay on exactly the pixels that are white in the second image. "
    "Do not add blue anywhere else. Return the image at the same size."
)

# self_refine: the input and the model's own last picture in, a better picture back
SELF_REFINE_PROMPT = (
    "I am showing you two images. The first is the original SAR satellite image "
    "(radar backscatter, water looks dark and smooth). The second is a previous "
    "attempt at marking water pixels with a blue overlay. "
    "Produce an improved version: paint missed water areas blue and remove blue "
    "from areas that aren't water. Return the image at the same size."
)

# generator_vs_critic, the critic: the input and the generator's last picture in, a written critique back
CRITIC_PROMPT = (
    "You are reviewing a water segmentation on a SAR (radar) satellite image. "
    "The first image is the original SAR scene, water looks dark and smooth. "
    "The second image is the current attempt with a blue overlay on predicted water. "
    "Write a short spatial critique (under 150 words): which dark areas were missed, "
    "which bright areas were incorrectly marked blue, and where exactly (top-left, center, etc.)."
)

# generator_vs_critic, the generator: the input and the critic's words ({critique}) in, a new painted picture back
GENERATOR_PROMPT = (
    "This is a SAR (radar) satellite image. Water appears dark and smooth. "
    "A reviewer looked at a previous segmentation and said:\n{critique}\n"
    "Produce a new version of this image with a blue overlay on all water pixels, "
    "fixing the issues the reviewer described. Return the image at the same size."
)

# generator_vs_oracle_critic and generator_vs_oracle_critic_with_crop_and_paste, the critic: the input, the last picture and the
# true mask in, ONE fix back (ADD or REMOVE and a box). Sent with SIZE_NOTE after it. The {} are written out as they are, not filled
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

# generator_vs_critic_with_crop_and_paste, the critic: the same critic without the ground truth (it can run on a new image).
# Sent with SIZE_NOTE after it
BOX_CRITIC_PROMPT = ORACLE_CRITIC_PROMPT.replace(
    "You have three images: the original SAR scene, the current segmentation attempt "
    "(blue overlay = predicted water), and the ground truth mask (white = actual water, black = not water, gray = unknown).",
    "You have two images: the original SAR scene (water looks dark and smooth) and the current segmentation attempt "
    "(blue overlay = predicted water).")
assert "ground truth" not in BOX_CRITIC_PROMPT.lower(), "the oracle prompt changed, the critic would see the label"

# Put after the box critics' prompts, {w} and {h} = the image's size in pixels, otherwise the critic makes up its own coordinates
SIZE_NOTE = ("\n\nThe image is exactly {w} pixels wide and {h} pixels tall. "
             "All bounding box coordinates must be within [0, {w}] for x and [0, {h}] for y. "
             "Use ImageSize: width={w}, height={h}.")

# generator_vs_oracle_critic, the generator: the input and the oracle critic's fix ({fix}) in, a new painted picture back
FIX_PROMPT = (
    "This is a SAR (radar) satellite image. Water appears dark and smooth.\n\n"
    "A reviewer looked at a previous segmentation and asks for this one correction:\n{fix}\n\n"
    "Produce a new version of this image with a blue overlay covering all water pixels, applying that correction. "
    "Use the action and bounding box to decide where to add or remove blue. Return the image at the same size."
)

# Both crop and paste methods: the square crop around the critic's box in (enlarged to methods.SEND_SIDE), the painted crop back
CROP_PROMPT = (
    "This is a small crop of a SAR (radar) satellite image. Water appears dark and smooth. "
    "Produce a new version of this crop with a blue overlay covering all water pixels. "
    "Leave non-water pixels unchanged. Return the image at the same size."
)

# Claude only (it cannot draw): put in front of every painting prompt above, so it answers with outlines of the water instead.
# {w} and {h} = the size of the first image as sent
OUTLINE_NOTE = (
    "You cannot draw images. Wherever the instructions below ask for an image with a coloured overlay, answer with the outline "
    "of the water instead. Reply with JSON only, in this form:\n"
    '{{"polygons": [[[x, y], [x, y], ...], ...], "holes": [[[x, y], ...], ...]}}\n'
    "One polygon per separate water area. 'holes' lists land inside water (use [] if none). The coordinates are for the "
    "FIRST image, which is {w} pixels wide and {h} pixels tall: x goes right, y goes down, the origin is the top-left corner.\n\n"
)


# The optical pictures: how each dataset's picture looks (bands in datasets_processing/export_optical.py): (picture, water)
OPTICAL_PICTURE: dict[str, tuple[str, str]] = {
    "sen1floods11": ("false-colour SWIR-NIR-red", "dark blue or black"),
    "s1s2_water": ("false-colour SWIR-NIR-green", "dark blue or black"),
    "geoid_flood": ("true-colour", "dark blue, green, brown or black"),
}

# The SAR words of the prompts above and the optical words that replace them, in this order (after blue -> magenta)
def optical_swaps(picture: str, water: str) -> list[tuple[str, str]]:
    return [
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
