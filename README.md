# Can an AI image model find water in SAR images, with no training?
- Sentinel-1 SAR (VH) images from three public flood datasets: Sen1Floods11, S1S2-Water and GEOID-Flood
- An image model (Gemini by default, through LangChain; OpenRouter with FLUX.2 Klein and DeepSeek is also supported) is asked to paint the water. We test whether a critic in a loop, majority voting, or seeing the answer makes it better
- All water counts, not only flooded land. Score: water IoU against each dataset's label
- 60 test images: 20 per dataset, at random from each paper's test set, one per flood first
- The same methods also run on the optical (Sentinel-2) picture of the same ground, for comparison
- Running draft of the paper: the artifact https://claude.ai/artifact/5kLoHj6zVCQRg6dv7AG1DF (not kept in this folder). What the three dataset papers did: `PAPER_REFERENCE.md`

## Steps
1. Install: Python 3.15 in the project's venv: `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt` (or `requirements-lock.txt` for the exact versions of every package, sub-dependencies included). Every `python` command below assumes the venv is active (on this machine the system Python crashes on numpy). Also ESA SNAP for step 3 (https://step.esa.int). API keys in `.env` (copy `.env.example`)
2. Download: `./datasets_download/download_datasets.sh` (Sen1Floods11, S1S2-Water). GEOID-Flood comes from the authors' `get_data.py`, see the script
3. Convert to PNGs: `python datasets_processing/convert_<dataset>.py`, then `python datasets_processing/export_optical.py`. Details in `datasets_processing/README.md`
4. Pick the test images: `python data_selection/select_images.py`. Details in `data_selection/README.md`
5. **Test for free first**: `python selftest.py` (164 checks, about a minute, no calls, `runs/` untouched). It runs every method on both bands with the fake model, which misbehaves on purpose the way real models do: no picture, a re-framed or shifted picture, boxes in other orders and scales, unreadable answers, critiques that say "radar" or "blue". Each check is a bug found once. Run it after every code change. `--provider fake` also works with `run.py` (results in `runs/fake/`, which `analyze.py` leaves out unless given `--model fake`)
6. Run: `python run.py <method>` (SAR) or `python run.py <method> --band optical_rgb` (optical)
7. Results, no calls and no keys needed: `python analyze.py summary | paired | thresholds | baseline | gallery` (see the top of `analyze.py`)

A run that stops can be started again with the same command, finished images are skipped. In order:
```
python selftest.py                                            # free check
python run.py zero_shot --n 5                                 # 5 calls per image, the base of everything else
python run.py voting                                          # no calls
python run.py self_refine                                     # and the other methods
python analyze.py summary
```
OpenRouter (FLUX.2 Klein paints, DeepSeek writes the critiques; `OPENROUTER_API_KEY` in `.env`):
```
python calibrate_reader.py --provider openrouter --model black-forest-labs/flux.2-klein-4b   # 10 calls, add the cutoff to masks.THRESHOLDS
python run.py zero_shot --provider openrouter --n 5
python run.py generator_vs_critic --provider openrouter
python analyze.py summary --model 'black-forest-labs__flux.2-klein-4b@deepseek__deepseek-v4.1-flash-1017'
```

## Methods (`methods.py`)
"generator" paints the water, "critic" judges an attempt, "oracle" uses the ground truth: a ceiling, it cannot run on a new image.

| Method | What it does | Calls per image |
|---|---|---|
| `zero_shot` | one prompt, the model paints the water | n (default 5) |
| `voting` | per-pixel majority of the saved zero-shot masks (a tie is land) | 0 |
| `self_refine` | the model sees its last attempt and makes a better one | n |
| `generator_vs_critic` | a critic writes feedback, the generator paints again from the words only | 2n |
| `generator_vs_critic_with_crop_and_paste` | the critic names one box, a square around it is painted again, the box is pasted into the mask | 2n |
| `generator_vs_oracle_critic` | the critic also sees the ground truth and names one fix | 2n |
| `generator_vs_oracle_critic_with_crop_and_paste` | crop and paste with the oracle critic, a worse step is rolled back | 2n |
| `oracle_generator` | the generator is shown the true mask and only paints it | n |

- The loop methods start from zero-shot call 1 of the same image (step 0), then run n cycles. Run `zero_shot` first: a loop method without it fails the image and says so. `voting` needs every zero-shot call of the image. `run.py` exits with status 1 when any image was not done
- Every critic, and `self_refine`, sees the last attempt as its mask in our colour on the input, i.e. exactly what is scored
- The model paints blue on SAR. On the optical pictures water can be blue already, so there it paints magenta (`masks.PAINT_COLOR`), and `run.py` swaps the SAR words of the prompts for optical ones
- In the loop methods a failed model call (`llm.CallFailed`: an API error, no picture, an unreadable or re-framed picture), a box that cannot be read, or a refused box is a step that changes nothing, noted in `scores.csv`. It does not fail the image, which would drop exactly the images the model struggles with. Any other error is a bug in our code: it crashes the image loudly and is never counted as a model failure. An image is given up (logged, the run goes on) after five failed calls in a row, in every method; three images in a row given up stop the run (an outage, a bad key)
- The box reader (`methods.parse_critique`): the last action and the last box in the reply count, before or after each other. The box is the last box word with at least 4 numbers after it; if it cannot be read the reply is refused, never swapped for an earlier (draft) box. `px` after a number is allowed. Each number goes to the coordinate named for it (`x1=..`, `[x1, y1, x2, y2] = [..]`, Gemini's `[ymin, xmin, ymax, xmax] = [..]`, `x=, y=, width=, height=`, `from x a to b, y c to d`); reading stops at the first complete box. Refused, never guessed: numbers without coordinate names (their x/y order is unknown), Gemini's `box_2d` (0..1000), a box outside the image, an `ImageSize` other than the image's (`width=.., height=..`, `W=.., H=..`, `.. x ..`, `.. by ..`), a number with a thousands comma (`1,000`) or with no space after a comma. A 0..1000 box whose numbers all fall inside the image cannot be caught: `analyze.py summary` reports the refused-box rate per method, and many refusals mean the accepted boxes are suspect too
- `zero_shot` and `oracle_generator` keep every call: a failed call is written to `failures.csv` in the run folder and made again, so each image gets its n calls (five failures in a row give the image up; running again makes only the missing calls). `analyze.py summary` counts failed calls per method (column `failed`); the score is the mean of the n calls that worked

## Models (`llm.py`, `--provider`, `--model`, `--critic-model`)
- `gemini` (default): `gemini-nano-banana-2.1`. The only one tested on the real API
- `openrouter`: two models. `--model` (the generator, default `black-forest-labs/flux.2-klein-4b`) paints through OpenRouter's Images API, with every input picture sent as an `input_reference`; `--critic-model` (the text model, default `deepseek/deepseek-v4.1-flash-1017`) writes the critics through chat completions and reads the pictures. Needs `OPENROUTER_API_KEY` in `.env`. Tested on the real API on 2026-11-30: 10 calibration calls and one smoke image. FLUX.2 Klein re-renders and colourises the whole scene instead of overlaying blue, so its masks are much larger than the labels on the calibration pictures; treat its scores as a model result, not a drop-in overlay (D-071 update)
  - Calibrated 2026-11-30: noise 13.0, cutoff 15, entry in `masks.THRESHOLDS` (thin margin). If the model or the prompts change, recalibrate with `python calibrate_reader.py --provider openrouter --model black-forest-labs/flux.2-klein-4b` and replace the blue value; magenta is hand-set for every model. `run.py` refuses to start for a model with no entry
  - `zero_shot`, `voting`, `self_refine` and `oracle_generator` depend only on the generator, so they live in `runs/<generator>/`. A method with a critic names both models: `runs/<generator>@<critic>/`, with `/` in an OpenRouter name written as `__` (e.g. `runs/black-forest-labs__flux.2-klein-4b@deepseek__deepseek-v4.1-flash-1017/generator_vs_critic/...`). Two critics of one generator never overwrite each other, and the second critic reuses the first one's paid zero-shot calls
  - `--model` and `--critic-model` also work for the other providers; without `--critic-model` one model does both roles
- `chatgpt`: `gpt-4o` with its image tool, not tested yet
- `claude`: cannot paint, answers with outlines of the water that `llm.py` fills in. Not tested yet. A different way of answering, so do not compare it with the painters as if it were the same task
- `fake`: no calls, for testing
- Money: a rate limit is waited out (30 s to 4 min). Credits used up stop the run; an image that ends in failed model calls is given up, and three such images in a row stop the run. Any other error is a bug in our code: the image fails loudly (`FAILED`, never counted as a model failure), the run goes on to the next image, and running again retries it

## Files
```
llm.py            talks to the models (paint, ask): LangChain for Gemini/ChatGPT/Claude, HTTP for OpenRouter
masks.py          the model's picture => mask, registration check, scoring
data.py           paths, the test images and labels, saving and checking runs
methods.py        the eight methods and their prompts
run.py            runs a method (SAR or optical)
selftest.py       164 checks with the misbehaving fake model, no calls: run before spending money
analyze.py        tables and pictures from the saved runs, no calls
datasets_download/    download script and the raw datasets
datasets_processing/  converters (tifs => PNGs), SNAP graphs, optical pictures, VH windows
data_selection/       select_images.py, data_selected/selected_test.csv (the 60 images)
runs/             every step of every run: runs/<model>/<method>[_optical_rgb]/<dataset>/<image>/
results/          tables written by analyze.py
unused/           old code and results, not used
```
`CONTENTS.md` lists every file. Outside the project: `/big/datasets/geoid-flood/` (raw GEOID-Flood held-out set), `/big/datasets/geoid_flood_converted_paper/` (converted, linked from `datasets_converted/geoid_flood`), `/big/datasets/s1s2-water/` (linked from `datasets_download/datasets/s1s2_water`).

## Saved runs and when they are reused
- Every run folder has `run.json`: fingerprints of the input picture, the label, the paint colour and the exact prompts sent (`methods.prompt_fingerprint`), the model, the two mask thresholds, n, and for the loop methods the zero-shot picture they started from, for voting the masks it counted. Each row of `scores.csv` also has the model version the API reported, and `reply`: the file format, mode and size of the picture the model sent (e.g. `PNG RGB 1024x1024`; `outlines` for Claude). ChatGPT is asked for PNG; Gemini cannot be asked (the format setting is Vertex AI only). A JPEG reply blurs the painted edges and can lower the IoU, a transparent (RGBA) one is read without its transparency (as the colour stored under it), and only the picture after reading is saved, so this column is the only record of the format: check it after the first real calls. Only the settings that can change that run are recorded (crop sizes for the crop-and-paste methods, the outline note for Claude), so changing one does not make unrelated runs stale
- A run that no longer matches (the data was converted again, a prompt or threshold changed, zero-shot was redone, ...) is stale. `run.py` names it and leaves it alone (`--redo` makes it again, voting is remade by itself because it is free), and `analyze.py` leaves it out and names it
- A run that stopped short of its n (calls or cycles) is left out of every table and named by `analyze.py`; `run.py` finishes or remakes it
- A loop run made with another `--n` is left alone, not mixed in: run it with `--redo`. A loop run that stopped part way is made again by `run.py` and left out (and named) by `analyze.py`
- `--redo` makes again only the runs that are stale or of another `--n`; a finished, up-to-date run is never redone, so a stopped `--redo` command is simply repeated. `--redo` on `zero_shot` makes new calls, so the loop methods and voting built on the old calls become stale. Images left alone (stale, another `--n`) make `run.py` exit with status 1

## Scoring
- `ground_truth.png`: 255 water, 0 land, 128 no data (left out of the score)
- The optical runs are scored on the label of the optical picture: GEOID-Flood `ground_truth_permanent_water.png` (its optical picture is from before the flood), S1S2-Water `ground_truth_s2.png` (the authors' Sentinel-2 mask. On the 20 test tiles, on pixels valid in both labels, it matches the Sentinel-1 label at IoU 0.916 on average over the 17 tiles with water (median 0.973; lowest 0.385, a tile with only 10 Sentinel-1 water pixels); the other 3 tiles have no water in either label, so no IoU), Sen1Floods11 the one label
- `zero_shot` and `oracle_generator` are the mean over their calls. The loop methods are their last step, the oracle crop and paste method its best step (it rolls worse steps back, so it is never below its start)
- `analyze.py summary` compares every method on the same images (those all methods have finished, `own` shows each method's count) and gives the mean IoU, the pooled IoU (pixels of all images added up, as GEOID-Flood scores), the mean IoU on the images with at least 0.1% water (`wet`), the share painted on the others (`dry`), every method minus zero-shot, and the share of loop steps that changed nothing (`noop`) or had a refused box (`refused`). On an image with (almost) no water IoU is 1.0 if nothing is painted and 0.0 if one pixel is, so `wet`, `dry` and `pooled` are the numbers to read
- Every model picture also gets `shift_px` in `scores.csv`: how far it moved against the input (`masks.misalignment`, within 2 pixels on the 60 test images, also when blurred or JPEG-compressed). It is blank when less than 10% of the picture is left unpainted: there is then nothing to line up on (3 SAR test tiles are 98-100% water, and gave false shifts of 85-235 px before this rule). A shifted picture scores low for the wrong reason; `summary` shows the mean of the largest shift per image. A picture of another shape is refused outright

## Limits
- 20 images per dataset is small, and every method is tested on the same 60
- Images of one flood are not independent (Sen1Floods11: 20 images from 9 events; S1S2-Water: 20 image tiles from 15 whole images; GEOID-Flood: 20 flood areas from 7 Copernicus activations). `analyze.py paired` resamples whole floods for its intervals (31 floods for the 60 images); its sign test counts single images and nothing corrects for the number of tests
- Many test images have little water (S1S2-Water: 3 with none, 4 with 10 to 27 water pixels, 3 all water). Random on purpose, reported apart
- One model has all results so far, its answer changes on every call, so zero-shot is the mean of 5 calls. The loop methods make more calls than zero-shot
- "best step" is picked with the ground truth, so it is a ceiling and gets no test
- `analyze.py paired` gives no interval or test to a result picked with the ground truth (the oracle crop and paste method's result, and every "best step"): those are ceilings, shown as numbers. The other oracle methods end on their last step, so they are tested: does feedback that knows the answer help?
- `analyze.py paired` keeps every image in the main test and prints the failed model calls of each loop method next to it, then repeats the test without the images where half or more of the steps had a failed call (a sensitivity check fixed before any run, `analyze.FAILED_SHARE_LIMIT`)
- The two thresholds that turn the picture into a mask (`masks.py`: hue up by 25, each colour channel up by 10, or up to 255 when it was within 10 of it) were set by hand on blue; magenta uses the same values untuned. `analyze.py thresholds` shows how the zero-shot scores move with them. Do not pick thresholds from it, that is the test set
- The VH window is per dataset, from the SAR alone (1st to 99th percentile, `datasets_processing/vh_windows.py`): Sen1Floods11 -36..-9, S1S2-Water -49..-11, GEOID-Flood -37..-7 dB. So the same gray is a different dB per dataset, and pixels darker than the window are black like pixels without SAR data (not scored)
- S1S2-Water has a 3 x 3 median filter and thermal noise removal (the authors' SNAP graph, `prepare/preproc_s1_snap.xml` in github.com/MWieland/s1s2_water; the paper does not say), the other two do not: the three datasets do not look alike
- S1S2-Water is downloaded from Zenodo record 11278238 (v1.0.1). Its paper cites v1.0.0 (record 8314175); two of the six zip parts differ and no change log says how
- GEOID-Flood SAR is GRD as in the paper's main results (Table 2), but our images are from its held-out set, whose results (Table 5) used RTC. No paper score is for exactly our SAR and images
- S1S2-Water: image 31 is not used (its S1 file is uint16, not the Int16 dB x 100 of the README, authors' issue #15). The released S1 files are 6 to 10 m (issue #12); `convert_s1s2_water.py` averages them to the Sentinel-2 10 m grid in linear power (S1 and S2 rasters checked to share the corner and 109.8 km extent)
- Sen1Floods11's normalization numbers in its paper and code do not match its own data (issue #14). We use the data as released
- No Sentinel-2 pixel is missing on the 60 images (checked against the raw files, 2026-11-12); the 0.021% black pixels of GEOID-Flood's optical pictures are dark pixels set to 0 by the per-tile stretch. The code does not mask optical gaps in general, so check again if the image set changes
- The optical pictures of Sen1Floods11 and S1S2-Water are reflectance x 255 with no stretch, so they are dark (99th percentile of gray about 67 and 63 of 255). GEOID-Flood's is stretched per tile (about 93), and is from before the flood. Sen1Floods11 and S1S2-Water labels were drawn on Sentinel-2, which favours the optical runs
