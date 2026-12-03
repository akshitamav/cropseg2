# Measures how much colour noise the model's JPEG replies add, on 10 pictures that are NOT among the 60 test images,
# to set the cutoff of the SAR mask reader without looking at any test picture or score
# To run:  python calibrate_reader.py [--provider P] [--model M]   one zero-shot call per picture (10 calls), then the measurement
#   Each model is calibrated on its own (its paint and its JPEG noise differ): add the cutoff it prints to masks.THRESHOLDS
#          python calibrate_reader.py --measure-only      the measurement again on the saved replies, no calls
#   out:   runs_calibration/<model>/<dataset>__<image>/{input.png, output.png, reply.txt}, runs_calibration/<model>/result.json
# The pictures: each dataset's test split, >= 95% valid (as the 60), not one of the 60, random with seed 2027 (4 / 3 / 3), see draw()
# The rule, fixed before any call:
#   bluer = how much bluer the reply is than the input, per pixel (blue minus the mean of red and green, reply minus input)
#   certain paint = bluer >= 15; unpainted = more than 10 px from any certain paint
#   (revised 2026-11-13 after the first measurement, on these calibration pictures only: with 40, two replies painted in a faint
#   blue (bluer 15-38, in solid clumps) had no 'certain' pixel, so their paint was counted as noise and the cutoff came out at 40.
#   With 10, 15 or 20 the noise is 5-7 and the cutoff 10)
#   noise = the 99.9th percentile of bluer over all unpainted pixels; cutoff = noise rounded up to a multiple of 5, at least 10
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from llm import CallFailed, LLM, PROVIDERS, model_folder
from data import INPUTS, ROOT, Sample, load_samples
from masks import NO_DATA, Thresholds, box_mean, extract_water_mask
from prompts import ZERO_SHOT_PROMPT

SEED = 2027
PER_DATASET: tuple[tuple[str, int], ...] = (("sen1floods11", 4), ("s1s2_water", 3), ("geoid_flood", 3))
# The draw that picked them (2026-11-13), and its result: draw() must give exactly this list, so the calls are not repeated
PICTURES: list[tuple[str, str]] = [("sen1floods11", "India_79637_S1Hand"), ("sen1floods11", "USA_66511_S1Hand"), ("sen1floods11", "India_747992_S1Hand"),
            ("sen1floods11", "Ghana_1078550_S1Hand"), ("s1s2_water", "s1s2_82_y4096_x7680"), ("s1s2_water", "s1s2_53_y2560_x9216"),
            ("s1s2_water", "s1s2_57_y9216_x8704"), ("geoid_flood", "geoid_EMSR861-15-35_y512_x512"),
            ("geoid_flood", "geoid_EMSR864-3-13_y512_x0"), ("geoid_flood", "geoid_EMSR861-15-28_y0_x512")]
OLD_RULE: Thresholds = (25, 10) # the SAR reader before 2026-11-13 (masks.THRESHOLDS), recorded next to the cutoff for comparison
CERTAIN = 15 # bluer by this much is paint for sure (see the revision note above)
AWAY = 10 # px from any certain paint: unpainted
PERCENTILE = 99.9


def bluer(before: Image.Image, after: Image.Image) -> NDArray[np.int_]:
    a, b = (np.asarray(p.convert("RGB")).astype(int) for p in (before, after))

    def hue(x: NDArray[np.int_]) -> NDArray[np.int_]:
        return x[..., 2] - (x[..., 0] + x[..., 1]) // 2
    return hue(b) - hue(a)


# The test split, >= 95% valid, minus the 60 test images, in name order; random.Random(SEED).sample per dataset, in PER_DATASET order
def draw() -> list[tuple[str, str]]:
    sys.path.insert(0, str(ROOT / "data_selection"))
    from select_images import MIN_VALID, test_images
    test = {s.image_id for s in load_samples()}
    rng = random.Random(SEED)
    picks: list[tuple[str, str]] = []
    for dataset, k in PER_DATASET:
        in_split = test_images(dataset)
        pool = [f.name for f in sorted((INPUTS / dataset).iterdir()) if f.name in in_split and f.name not in test
                and (np.asarray(Image.open(f / "ground_truth.png")) != NO_DATA).mean() >= MIN_VALID]
        picks += [(dataset, i) for i in rng.sample(pool, k)]
    return picks


def make_calls(folder: Path, llm: LLM) -> None:
    for dataset, image_id in PICTURES:
        out = folder / f"{dataset}__{image_id}"
        if (out / "output.png").exists():
            print(f"  {dataset}/{image_id}: done, skipped")
            continue
        out.mkdir(parents=True, exist_ok=True)
        picture = Sample(dataset, image_id).image("VH")
        picture.save(out / "input.png")
        try:
            painted = llm.paint(ZERO_SHOT_PROMPT, [picture], picture.size)
        except CallFailed as e: # counted and reported, the measurement uses the replies that came
            (out / "failed.txt").write_text(f"{type(e).__name__}: {e}\n")
            print(f"  {dataset}/{image_id}: FAILED {e}")
            continue
        painted.save(out / "output.png")
        (out / "reply.txt").write_text(f"model_version {llm.last_model_version}\nreply {llm.last_reply}\n")
        print(f"  {dataset}/{image_id}: {llm.last_reply}")


def measure(folder: Path) -> None:
    unpainted: list[NDArray[np.int_]] = []
    rows: list[dict[str, Any]] = []
    for dataset, image_id in PICTURES:
        out = folder / f"{dataset}__{image_id}"
        if not (out / "output.png").exists():
            rows.append({"picture": f"{dataset}/{image_id}", "reply": "none"})
            continue
        before, after = Image.open(out / "input.png"), Image.open(out / "output.png")
        c = bluer(before, after)
        near = box_mean((c >= CERTAIN).astype(float), 2 * AWAY + 1) > 0
        unpainted.append(c[~near])
        rows.append({"picture": f"{dataset}/{image_id}", "certain_paint": int((c >= CERTAIN).sum()), "unpainted": int((~near).sum()),
                     "read_old_rule": int(extract_water_mask(before, after, "blue", OLD_RULE).sum())})
    if not unpainted:
        raise SystemExit("no replies to measure")
    noise = float(np.percentile(np.concatenate(unpainted), PERCENTILE))
    cutoff = max(10, 5 * math.ceil(noise / 5))
    for row in rows:
        out = folder / row["picture"].replace("/", "__")
        if "read_old_rule" in row:
            row["read_with_cutoff"] = int((bluer(Image.open(out / "input.png"), Image.open(out / "output.png")) >= cutoff).sum())
    result = {"rule": {"certain": CERTAIN, "away_px": AWAY, "percentile": PERCENTILE}, "noise": round(noise, 2), "cutoff": cutoff,
              "old_rule": list(OLD_RULE), "replies": sum("read_old_rule" in r for r in rows), "pictures": rows}
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    for row in rows:
        print(f"  {row['picture']:44} " + ("no reply" if "read_old_rule" not in row else
              f"certain paint {row['certain_paint']:6d}  old rule {row['read_old_rule']:6d}  read with cutoff {row['read_with_cutoff']:6d}"))
    print(f"noise ({PERCENTILE}th percentile of 'bluer' on unpainted pixels): {noise:.1f}  =>  cutoff {cutoff}  ({result['replies']} replies)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the colour noise of the model's replies on 10 non-test pictures")
    parser.add_argument("--provider", default="gemini", choices=PROVIDERS)
    parser.add_argument("--model", help="the image model to calibrate, e.g. gemini-3.1-flash-lite-image or "
                        "black-forest-labs/flux.2-klein-4b (--provider openrouter)")
    parser.add_argument("--measure-only", action="store_true", help="no calls, measure the saved replies again")
    args = parser.parse_args()
    test = {(s.dataset, s.image_id) for s in load_samples()}
    if overlap := test & set(PICTURES):
        raise SystemExit(f"calibration pictures that are test pictures: {overlap}")
    if draw() != PICTURES:
        raise SystemExit(f"the draw (seed {SEED}) no longer gives the recorded pictures: {draw()}")
    llm = LLM(args.provider, args.model)
    folder = ROOT / "runs_calibration" / model_folder(llm.model)
    if not args.measure_only:
        make_calls(folder, llm)
    measure(folder)


if __name__ == "__main__":
    main()
