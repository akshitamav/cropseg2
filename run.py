# Runs one method on the selected test images
# To run:  python run.py <method> [--band VH|optical_rgb] [--provider P] [--model M] [--n N] [--dataset D] [--image ID] [--limit K] [--redo]
#   python run.py zero_shot --provider fake --limit 2         free: tests the whole pipeline, results in runs/fake/
#   python run.py zero_shot --n 5                             5 calls per image, all 60 images, the SAR (VH) pictures
#   python run.py voting                                      majority of the saved zero_shot masks, no calls
#   python run.py self_refine --band optical_rgb --limit 3    the optical pictures
# Results go to runs/<model>/<method>[_optical_rgb]/<dataset>/<image>/ (see data.py)
# Finished images are skipped, so after a stop run the same command again. Runs that no longer match their inputs, or loop runs
# made with another --n, are reported and left alone (data.status); --redo makes those again, and only those: a finished,
# up-to-date run is never paid for twice, so repeating a --redo command goes on where it stopped
import argparse
from data import BANDS, DATASETS, OPTICAL, Sample, StaleRun, load_samples, run_label, status
from llm import CallFailed, LLM, OutOfCredits, PROVIDERS, ServiceDown
from masks import PAINT_COLOR, thresholds_for
from methods import METHODS, optical_prompt

MODEL_DOWN_IMAGES = 3 # this many images in a row given up for failed model calls look like an outage: the run stops


# Runs the method on every sample that is not done yet. Out of credits stops the run; an image with llm.MAX_FAILS_IN_A_ROW failed
# model calls in a row (in every method; fewer are retried, or in a loop are steps that change nothing) is given up, and
# MODEL_DOWN_IMAGES of them in a row stop the run. Any other error skips the image. Returns the images not done
def run_all(method: str, samples: list[Sample], band: str, n: int, llm: LLM, redo: bool = False) -> list[str]:
    failed, down_in_a_row = [], 0
    for i, sample in enumerate(samples, 1):
        llm.reset_failures() # the failed-call limit counts within one image
        print(f"[{i}/{len(samples)}] {llm.roles} {method} {band}  {sample.dataset}/{sample.image_id}", flush=True)
        if band == OPTICAL:
            llm.rewrite = optical_prompt(sample.dataset)
        else:
            llm.rewrite = None
        llm.paint_color = PAINT_COLOR[band]
        done, message = status(method, band, sample, n, run_label(method, llm.model, llm.critic))
        remake = redo and message is not None # stale, or a loop run of another n
        if done and not remake:
            print(f"    {message}" if message else "    done, skipped")
            if message: # left alone, so not done as asked: counts for the exit code
                failed.append(sample.image_id)
            continue
        if message:
            print(f"    {message}" + ("  -> --redo: made again" if remake else ""))
        try:
            METHODS[method](llm, sample, band, n, redo=remake)
        except OutOfCredits:
            raise SystemExit(f"\n{llm.provider} credits are used up. Top up, then run the same command again")
        except (ServiceDown, CallFailed) as e:
            print(f"    GIVEN UP (failed model call): {e}")
            failed.append(sample.image_id)
            down_in_a_row += 1
            if down_in_a_row >= MODEL_DOWN_IMAGES:
                raise SystemExit(f"\nstopped: {down_in_a_row} images in a row given up for failed model calls (last: {e}). "
                                 "Check the key, the model name and the service, then run the same command again")
            continue
        except StaleRun as e:
            print(f"    SKIPPED: {e}")
            failed.append(sample.image_id)
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}")
            failed.append(sample.image_id)
        down_in_a_row = 0 # this image was not given up for failed model calls
    if failed:
        print(f"\n{len(failed)} image(s) not done: {', '.join(failed)}  (see above, run again to retry)")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one method on the selected images")
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--band", default="VH", choices=BANDS, help="VH = the SAR picture, optical_rgb = the Sentinel-2 picture")
    parser.add_argument("--provider", default="gemini", choices=PROVIDERS, help="fake = no calls, no cost, for testing")
    parser.add_argument("--model", help="the image model (paints); default: the provider's default in llm.py. OpenRouter: "
                        "black-forest-labs/flux.2-klein-4b")
    parser.add_argument("--critic-model", help="the text model (critics); default: the image model, except OpenRouter: "
                        "deepseek/deepseek-v4.1-flash-1017")
    parser.add_argument("--n", type=int, default=5, help="calls (zero_shot, oracle_generator) or cycles (loop methods)")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--image", help="one image name from selected_test.csv")
    parser.add_argument("--limit", type=int, help="only the first N images of each dataset")
    parser.add_argument("--redo", action="store_true", help="make again the runs that are stale or of another --n (never a finished, "
                        "up-to-date one). zero_shot: the methods built on it then become stale")
    args = parser.parse_args()
    llm = LLM(args.provider, args.model, args.critic_model)
    try: # before any call is paid for: a model whose paint was never measured is not scored with another model's cutoff
        thresholds_for(llm.model, PAINT_COLOR[args.band])
    except ValueError as e:
        raise SystemExit(str(e))
    samples = load_samples(args.dataset, args.image, args.limit)
    failed = run_all(args.method, samples, args.band, args.n, llm, args.redo)
    raise SystemExit(1 if failed else 0) # a non-zero exit when any image was not done, for scripts that chain runs


if __name__ == "__main__":
    main()
