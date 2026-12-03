# Paper draft (working bullets)


1. **Introduction**
   - Need for unsupervised visual reasoning over satellite imagery, because training data is hard to get (e.g. mudflat detection)
     - The best water maps today come from models trained on thousands of labelled images from the same satellite: IoU 0.845 on Sentinel-1 and 0.965 on Sentinel-2 for S1S2-Water's best U-Nets [2]; 0.751 to 0.884 for the models tested on GEOID-Flood [3, Table 2].
       - IoU means the overlap between the predicted water and the true water, divided by the area covered by either. 1 is perfect, 0 is no overlap.
     - Labels are expensive. In Sen1Floods11 only 446 of the 4,831 images were labelled by hand [1].
     - New kinds of target often have no labels at all. Tidal flats (sand, rock or mud flats that the tide covers) were hard to map at global scale, and Murray et al. needed over 700,000 satellite images to do it [21].
     - Maybe add: a mudflat example closer to what Pimento has in mind (which region or project?).
   - Maybe a paragraph on why water detection matters (floods, mudflats; quick response to water-related disasters)
     - Floods account for almost half of all weather-related disasters over the last two decades and affected 2.3 billion people [1, Sec. 1].
     - Fast flood maps help with the response [1, Sec. 1].
     - About 16% of tidal flats were lost between 1984 and 2016 in the regions with enough data [21].
   - Optical and SAR: optical has the highest fidelity, SAR works in all weather. Define SAR.
     - Optical satellites such as Sentinel-2 record reflected sunlight in several colours, including infrared. Water absorbs infrared, so it is easy to tell apart, but clouds block the view.
     - Floods usually come with cloud cover that lasts [3]. GEOID-Flood therefore uses only Sentinel-2 images from before the event [3].
     - SAR (synthetic aperture radar) satellites such as Sentinel-1 send out microwaves and record how much bounces back. They see through clouds and work at night [1, Sec. 2].
     - Calm water reflects the radar signal away from the satellite, so it looks dark. Other smooth surfaces can look dark too (S1S2-Water names dry sand and bare soil as a source of false water [2]).
     - Sentinel-1 records two channels (VV and VH, two combinations of how the radar wave is sent and received). We use VH, because it separates water better than VV on its own [2].
   - VLMs have potential for unsupervised visual reasoning
       - Checked: geospatial models built from images exist and are strong once trained for a task (see below). The claim that VLMs (vision-language models, which read images and text) have "potential" is our framing, not a measured fact. Keep it as motivation, not a finding.
     - Geospatial foundation image models like Prithvi-EO, NOT Earth-process models like Prithvi-WxC. Find out which kind OlmoEarth is.
       - Prithvi-EO-2.0 is an image model: trained on 4.2 million time series of NASA's Harmonized Landsat and Sentinel-2 optical data at 30 m [4].
       - Prithvi WxC is a weather and climate model: 2.3 billion parameters, built on 160 variables of the MERRA-2 weather reanalysis [5]. Not about images.
       - **OlmoEarth is the image kind.** It takes Sentinel-1, Sentinel-2 and Landsat-8 images as input. Maps such as land cover are only used as training targets, and at use time it sees only the satellite images [7].
       - TerraMind is also the image kind, and can also generate images: it is trained on nine geospatial kinds of data [6].
     - These lack verbal reasoning, so they're harder to use in agentic systems (e.g. can Prithvi-EO take a correction?). Many are optical-only.
       - Prithvi-EO-2.0's abstract mentions no text input [4]. So it cannot take a correction in words. It could be retrained on corrected labels, but that needs labels again.
       - OlmoEarth neither takes nor writes text [7].
       - Each of these needs labelled examples to learn a new task. On GEOID-Flood they are trained or fine-tuned on its labels before scoring [3].
       - "Many are optical-only": true for Prithvi-EO-2.0 [4]; not for OlmoEarth [7] or TerraMind [6], which also take Sentinel-1. Suggest: "some are optical-only".
   - But VLMs are not systematically benchmarked on satellite imagery, and their training data has little satellite imagery
     - Partly wrong as written: VLMs have been benchmarked on optical satellite imagery. GPT-4V does well on captions but badly at locating and counting objects [9]. In GEOBench-VLM the best model gets 41.7% on multiple-choice questions [10].
     - What we did not find: a test of VLMs on SAR, or of image-generating models drawing water masks on satellite images. Suggest rewording to that.
     - FloodVLM-Pix reports that "existing vision-language models perform poorly on flood-related tasks" [14].
     - SARVLM says multimodal data for SAR is scarce [11]. (citation needed: a source that says general VLM training data has little satellite imagery)
     - Questions: how well zero-shot? how well with oracle access to ground truth? how well can an oracle critic convey verbal corrections to a generator?
       - Zero-shot means the model gets no examples and no training: one instruction, one image.
       - Oracle means the model is shown the ground truth. It can't run on a new image, so it gives an upper bound.
     - These are precursor questions for generator–critic loops
   - We introduce TKTK, an inference-only extension of TKTK (a method designed for training on non-geospatial data). Results TKTK.
     - Name of our method: TKTK. Working name in the code is "crop and paste".
     - What it does: the critic picks one area to fix and says whether to add or remove water there. We cut a square around that area, ask the model to paint water on only that piece, and paste the result back. Inside the area, an "add" can only add water and a "remove" can only remove it, and nothing outside the area changes.
     - The method it extends: TKTK. I did not find a paper that matches "a method designed for training on non-geospatial data" and also does what we do. See the open questions. The closest ones I read:
       - Copy-Paste [18]: a training-time trick on everyday photos (COCO). Objects are cut from one photo and pasted into another to make more training examples. It matches "training, non-geospatial", but it does a different thing: it makes new training images and doesn't fix a mask.
       - SegVol [16]: on medical CT scans, it first makes a rough mask of the whole scan, then crops the region of interest, segments it again, and fills it back into the rough mask. It matches what we do, but it is mainly a step at use time (with a matching resizing step in training), and its model is trained.
     - Results: TKTK (not run yet).
   - Contributions (3 bullets, as in the outline)


     - A test of an image-generating model finding water with no training, on SAR and optical images of the same ground from three public flood datasets, next to simple thresholds on the same images.
     - Two upper bounds that tell apart where the loss comes from: a generator shown the true mask (can it draw what it is told?), and a critic shown the true mask (can its words steer the generator?).
     - TKTK (crop and paste): limit each fix to one area and do the merging in our code, not in the model. Tested with and without the oracle critic. Results TKTK (not run yet).
     - Possible 4th, if there's room: released code that records every call and checks the model's picture is not shifted. Ask Pimento whether this counts as a contribution.

2. **Related work**
   - SAR and optical segmentation (U-Nets etc.; datasets)
     - A simple threshold on SAR brightness is the classical method. Otsu's method [19] picks the brightness cut that best splits an image's pixels into two groups.
     - Sen1Floods11's Otsu threshold on VH scores IoU 0.3591 on all water over its 10 test events, better than its network trained on hand labels (0.3125). Only the network trained on Sentinel-2 labels scores higher (0.4084) [1, Table 1].
     - U-Net [20] is a network that shrinks the image to understand it, then grows it back to draw a full-size mask. S1S2-Water's best U-Nets reach IoU 0.845 (Sentinel-1) and 0.965 (Sentinel-2) [2].
     - Datasets we use: Sen1Floods11 [1], S1S2-Water [2], GEOID-Flood [3]. Details in Section 3.
     - All of these need labelled training data from the same kind of images.
   - Geospatial foundation models (Earth-system vs. visual; where OlmoEarth fits)
     - Visual (image) models: Prithvi-EO-2.0 [4], TerraMind [6], OlmoEarth [7].
     - Earth-system models: Prithvi WxC [5]. Not about images, out of scope.
     - On GEOID-Flood, OlmoEarth-B scores IoU 0.867 frozen and 0.868 fine-tuned; the range over all models is 0.751 to 0.884 [3, Table 2].
     - How well they transfer depends on the training data: on GEOID-Flood's held-out floods, models trained on GEOID-Flood score 0.845 to 0.854, models trained on Sen1Floods11 0.759 to 0.797 [3, Table 5].
   - VLMs and their recent use on satellite imagery
     - GeoChat: a VLM fine-tuned for remote sensing that can chat about an image and point to objects by their coordinates [8].
     - SARVLM: a VLM for SAR trained on over a million SAR image-text pairs. Its tasks are retrieval, recognition, classification, detection, localization and captions, with no segmentation in the abstract [11].
     - Benchmarks on optical satellite images: [9], [10].
     - Image-generating models as segmenters, on everyday photos only:
       - Gemini 3 Pro Image draws masks "with high fidelity under zero-shot settings" [12].
       - The open image editor Qwen-Image-Edit reaches 25.7 mIoU (19 classes) and 49.5 mIoU (7 classes) on Cityscapes street scenes, zero-shot [13].
     - Critic loops: in Self-Refine one language model writes an answer, criticises it and rewrites it, about 20% better on average over 7 text tasks [15]. There both the feedback and the answer are text. We test whether words can steer a picture.
   - Gaps (state-of-the-art needs training data; VLMs barely tried on SAR; visual foundation models can't reason)
     - The best numbers above all come from training on labels from the same kind of images [1, 2, 3].
     - We found no test of image-generating models on SAR. The remote-sensing VLMs we read are trained on optical images, apart from SARVLM, which does not segment [8, 11]. Our search, not a proof.
     - The image foundation models take no text, so they can't be told what to fix [4, 7].

3. **Data**
   - The SAR and optical data
     - Three public flood datasets, each seen two ways: the Sentinel-1 SAR image (VH channel) and the Sentinel-2 optical image of the same ground. So 3 datasets times 2 kinds of image make the 6 sets of result columns (data.py: `DATASETS`, `BANDS`).
     - Sentinel-1 and Sentinel-2 are the satellites. The datasets are Sen1Floods11, S1S2-Water and GEOID-Flood.
     - Sen1Floods11 [1]: 512 x 512 images at 10 m from 11 flood events. Labels drawn by hand on Sentinel-2. The radar is used as released, with no speckle filter (speckle is the grainy noise in radar images).
     - S1S2-Water [2]: 65 scenes of 100 x 100 km from 29 countries. Water labels made from Sentinel-2 and then corrected by three experts, one label per satellite. The authors' processing removes noise and smooths the radar with a 3 x 3 median filter (their processing graph on GitHub [22]; the paper text does not say).
     - GEOID-Flood [3]: 1024 x 1024 images from Copernicus emergency mapping of floods. Its optical image is a composite from before the flood. We use its held-out set (floods EMSR857 to EMSR871, Feb-Mar 2026).
     - We count all water as water (permanent and flood water) in every dataset (convert_geoid_flood.py; README.md).
     - Optical images are scored on their own label: Sen1Floods11's one label, S1S2-Water's Sentinel-2 label, and for GEOID-Flood only the permanent water, because its optical image is from before the flood (data.py: `OPTICAL_LABEL`).
   - Turning the data into pictures the model can read
     - The model only takes ordinary pictures, so each radar image becomes an 8-bit gray picture.
     - The brightness range is set per dataset from the radar alone, without looking at labels: from the 1st to the 99th percentile of all VH pixels of the dataset's test images. Sen1Floods11 -36 to -9 dB, S1S2-Water -49 to -11 dB, GEOID-Flood -37 to -7 dB (data.py: `VH_WINDOW_DB`; datasets_processing/vh_windows.py).
     - Why one range per dataset: S1S2-Water's water is much darker than the others', so one shared range would either turn most of its water black or leave little contrast in the other two (datasets_processing/README.md). Likely because its processing removes noise; our guess, not tested.
     - Pixels darker than the range are black, the same black as missing data.
     - Optical pictures: Sen1Floods11 uses bands B12-B8-B4 and S1S2-Water B12-B8-B3, both without brightening, so they look dark. GEOID-Flood uses true colour (B4-B3-B2), stretched per image (export_optical.py).
     - Maybe a figure: one image per dataset as SAR, optical and label.
   - How images were sampled for evaluation
     - 20 images per dataset, 60 in all, picked at random (seed 2026) from each paper's own test set (data_selection/select_images.py).
     - One image per flood before any flood gets a second, so the 60 images cover 9, 15 and 7 different floods (31 in all) (computed from selected_test.csv with data.py).
     - The only rule: at least 95% of the pixels have radar data and a label. No rule on how much water an image has, so hard cases stay in.
     - Where they come from: Sen1Floods11's 90 test images (55 pass the 95% rule); 120 random 512 x 512 pieces of S1S2-Water's 15 usable test scenes (8 per scene; scene 31 left out because its radar file is in an undocumented unit); 2,401 512 x 512 pieces of GEOID-Flood's held-out set (data_selection/README.md; datasets_processing/README.md).
     - Many images have little or no water. Under 0.1% water on the SAR label: 1, 8 and 4 images (Sen1Floods11, S1S2-Water, GEOID-Flood). On the optical label: 1, 9 and 6. Three S1S2-Water images are almost all water (over 99%) (computed 2026-11-13 from the label files).
     - Of the 8 nearly dry S1S2-Water images, 3 have no water at all and 5 have 10 to 153 water pixels (computed 2026-11-13). The READMEs say 7; they are out of date.
     - Our sample includes pieces of the five S1S2-Water scenes its authors name as hard (sand, sandbanks and wind on water, water under plants, narrow rivers, water that changed between the two satellite dates) [2]. A place to look for failures, not a claim.

4. **Methods**
   - How a mask is read from the model's answer
     - The model is asked to paint the water: blue on the gray SAR pictures, magenta on the optical ones, because water can already look blue in optical pictures (masks.py: `PAINT_COLOR`).
     - Our code compares the returned picture with the input. A pixel counts as water if it moved clearly towards the paint colour. The two cut-offs were set by hand on blue before any run and reused untuned for magenta (masks.py: `extract_water_mask`).
     - The model redraws the whole picture, so it can come back cropped or shifted. A picture whose shape changed by more than 2% is refused, and the shift of each answer is measured and saved (llm.py; masks.py: `misalignment`).
     - The model never sees a score. Only our code scores.
   - Zero-shot
     - One instruction, one image: "This is a SAR (radar) satellite image. Water appears dark and smooth. Highlight any water with a blue overlay. Return the image at the same size." (methods.py: `ZERO_SHOT_PROMPT`). The old draft's appendix quotes an older, shorter version; the code is right.
     - The answer changes from call to call, so we make 5 calls per image and report the mean (run.py, default n = 5).
     - Also from the same 5 calls, at no extra cost: a majority vote per pixel (a tie counts as land). The gap between the vote and the mean single call shows how much of the error is call-to-call noise (methods.py: `voting`).
   - Generator with oracle
     - The generator is shown the image and the true mask, and asked to paint exactly the white pixels blue. 5 calls, mean (methods.py: `oracle_generator`).
     - If it scores near 1, the generator draws what it is told, and whatever the oracle critic loses is lost in the words. If not, the generator itself is the limit.
   - Critic with oracle
     - The critic sees the image, the current attempt (our mask drawn on the image, so it judges exactly what is scored) and the true mask. It names the one most useful fix: add or remove, a one-sentence description and a box in pixels (methods.py: `ORACLE_CRITIC_PROMPT`).
     - One fix per round, because several fixes at once contradicted each other in earlier tests (methods.py comment; not measured in this setup).
     - The generator gets only the words and repaints the whole image. 5 rounds, starting from the first zero-shot call of the same image (methods.py: `generator_vs_oracle_critic`).
     - The code also has loops without the oracle: the model improving its own attempt, as in Self-Refine [15], and a critic that writes free text (methods.py: `self_refine`, `generator_vs_critic`). The outline doesn't list them; see the open questions.
   - Crop and paste (how it differs from the original method: training-time there, inference-time here, on out-of-domain images)
     - The critic gives one area and "add" or "remove", as above.
     - Our code cuts out the smallest square around the area plus 8 pixels (at least 64 pixels wide), enlarges it to 512 x 512, and asks the model to paint the water in that piece only.
       - Square, because the model answers in a few fixed shapes, and long thin pieces came back reshaped (seen during development).
     - Only the area plus 8 pixels is pasted back into the mask. "Add" can only add water there, "remove" can only take it away (methods.py: `apply_fix`).
     - Two versions:
       - with the critic that can't see the true mask, so it could run on a new image;
       - with the oracle critic. Here, if a fix makes the IoU worse, the next round starts again from the best mask so far, and the result is the best round. This uses the true mask twice, so it is an upper bound and gets no statistical test.
     - How it differs from the method it extends: TKTK, until that method is chosen (see Introduction). If it is Copy-Paste [18]: there, pasting makes training images; here, it applies one fix while the model is used, with no training, on satellite images the model wasn't built for.
     - If the critic's box can't be read for sure (for example, numbers without saying which is x and which is y, or a box in another scale), the round changes nothing and is counted. We don't guess (methods.py: `parse_critique`).
     - A failed model call also changes nothing that round and is counted. After 5 failed calls in a row the image is given up and logged (llm.py: `MAX_FAILS_IN_A_ROW`).
   - Simple thresholds without a model, on the same SAR pictures
     - Otsu's threshold [19] per image, and fixed cuts at -18, -20, -22 and -24 dB, each with and without smoothing over 5 x 5 pixels (analyze.py: `baseline`).
     - All ten are reported. None is picked on the test images.
     - (citation needed: the fixed dB values are described in the code as "from the range used in the literature", with no source.)
   - Scoring
     - Water IoU per image, leaving out pixels without data or without a label (masks.py: `score`).
     - On an image with no water, painting a single pixel drops the IoU from 1 to 0. So besides the mean over images we report the IoU over all pixels of a dataset added together (as GEOID-Flood does [3]) and the mean over the images that have at least 0.1% water (analyze.py: `summary`).
     - Comparisons are made image by image against zero-shot. 95% intervals come from resampling whole floods, because images of one flood are not independent (analyze.py: `paired`; 10,000 draws, seed 0).
   - Implementation details (exact models used)
    
     - Set up as the default: Gemini `gemini-nano-banana-2.1`, through LangChain (langchain-google-genai 4.4.2, langchain-core 1.7.0), with the provider's default settings (no temperature set in the code). The same model is both critic and generator (llm.py; requirements.txt).
     - Paths for ChatGPT (`gpt-4o`) and Claude exist in the code but were never run. Claude can't paint, so it answers with outlines of the water, a different task (llm.py).
     - OpenRouter is supported with two models: FLUX.2 Klein (`black-forest-labs/flux.2-klein-4b`) paints through the Images API, DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017`) writes the critics. Set with `--provider openrouter`, `--model` and `--critic-model`; not run yet, and the FLUX reader has to be calibrated first (decisions log D-071).
     - Every run saves the exact prompts, the model version the API reports, and the format of each returned picture, so runs can be checked later (data.py).
     - Before paying for runs, `selftest.py` runs every method with a fake model that misbehaves on purpose. On 2026-11-13 it stopped with an error at one of its own checks (see open questions).
     - Cost: TKTK (not run yet).

5. **Results**
   - Master table: 6 sets of result columns, 3 SAR and 3 optical
     - Columns: Sen1Floods11, S1S2-Water, GEOID-Flood, each as SAR and as optical. In each: IoU over all pixels added together, and the mean over images with water.
     - Rows: best simple threshold (SAR only), zero-shot, majority vote, the loops without the oracle, critic with oracle, crop and paste (with and without the oracle), generator with oracle.
     - Every model row: TKTK (not run yet).
     - The code has no simple-threshold baseline for the optical pictures, so those cells would stay empty. Decide whether to add one (open questions).
   - Simple thresholds on the SAR pictures (measured; results/baseline.csv, regenerated 2026-11-13 with `analyze.py baseline`, identical to the 2026-11-12 file)
     - Best fixed cut, IoU over all pixels: 0.620 on Sen1Floods11 (-22 dB, smoothed), 0.569 on S1S2-Water (-24 dB, smoothed), 0.488 on GEOID-Flood (-22 dB, smoothed) (results/baseline.csv).
       - The best cut is picked by looking at the test labels, so it is an optimistic reference, not a fair rival. We report all ten.
     - The mean over images is much lower: at best 0.392, 0.335 and 0.356, because nearly dry images count as 0 as soon as anything is painted (results/baseline.csv).
     - Smoothing helps everywhere. Otsu's mean IoU goes from 0.249 to 0.285 (Sen1Floods11), 0.180 to 0.212 (S1S2-Water), 0.230 to 0.268 (GEOID-Flood) (results/baseline.csv).
     - Otsu is the weakest; on GEOID-Flood its IoU over all pixels is 0.159 raw and 0.160 smoothed (results/baseline.csv). Likely reason: Otsu always splits an image into two groups, so it finds "water" in dry images too. Our reading, not tested.
     - For context only, not a comparison (different images, settings and scoring): Sen1Floods11's own Otsu on VH scores 0.3591 mean IoU over its 10 test events [1, Table 1].
   - Discussion of results
     - TKTK (not run yet). Planned: zero-shot against the best simple threshold; SAR against optical on the same images; the generator with oracle against 1; the critic with oracle against zero-shot (tested); crop and paste against the critic with oracle using words only; the vote minus the mean single call.
     - "Significant improvements": no test result exists yet, so no claim. Keep the word only if a test supports it.
     - An earlier pilot exists (unused/old_results_before_paper_conversion/) but used a different setup (VV not VH, MMFlood instead of GEOID-Flood, images chosen to be easy). Not comparable, so no numbers from it here.

6. **Discussion**
   - Implications (even with oracle access, getting the generator to output a perfect result isn't trivial: the gap is the finding)
     - TKTK (not run yet). The generator-with-oracle row will show how far from perfect a generator is when told the answer.
     - If the oracle critic's words don't help but crop and paste does, the lesson for generator–critic loops would be: limit each fix in code instead of asking the model to redraw everything. To be tested, not claimed.
     - Only the crop and paste version without the oracle could run on a new flood or a tidal flat. Whether it beats the simple majority vote is the test that matters.
   - Limitations (small evaluation set; may not generalise to buildings or smoke; absolute performance not high, and you'd want ~100% if an oracle is anywhere in the workflow)
     - Small: 60 images from 31 floods, so the intervals per dataset will be wide.
     - Only water. Not tested on buildings, smoke or other targets.
     - Absolute performance: TKTK (not run yet). If an oracle is in the workflow, you'd want close to 100%.
     - One model, which changes from call to call and can be updated by its provider. The same model is critic and generator.
     - The three datasets are processed differently (S1S2-Water's radar is smoothed and de-noised, the others are not), so differences between datasets mix the model with the processing [2, 22].
     - Sen1Floods11's and S1S2-Water's labels were drawn on Sentinel-2, which favours the optical images [1, 2].
     - The two cut-offs that read the mask were set by hand; how scores move with them will be reported, not tuned.
     - Black in the SAR picture means either "no data" or "darker than the range".
     - GEOID-Flood's radar is the version used in its main results, but its held-out results used another processing (terrain-corrected), so no paper score matches our exact images [3].
     - Our S1S2-Water download is version 1.0.1 on Zenodo; the paper cites 1.0.0, and two of the six archive parts differ with no change log (PAPER_REFERENCE.md).

---

## References
Each was found and checked on 2026-11-13 unless noted. "Read" says which part was read.

1. Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1. CVPR Workshops 2020, pp. 835-845. https://doi.org/10.1109/CVPRW50498.2020.00113 . Read: local PDF (~/Downloads/sen1floods11.pdf), Sec. 1-2, Tables 1-2.
2. Wieland, M., Fichtner, F., Martinis, S., Groth, S., Krullikowski, C., Plank, S., Motagh, M. S1S2-Water: a global dataset for semantic segmentation of water bodies from Sentinel-1 and Sentinel-2 satellite images. IEEE JSTARS 17:1084-1099, 2024. https://doi.org/10.1109/JSTARS.2023.3333969 . Read: bibliographic record confirmed by search; content from the full text read on 2026-11-12 (memory notes, PAPER_REFERENCE.md).
3. Chiriaco, G., Barco, L., Bragagnolo, A., Rossi, C., Arnaudo, E. GEOID-Flood: a large-scale multi-modal benchmark dataset for flood segmentation. arXiv:2608.02315, 2026. https://arxiv.org/abs/2608.02315 . Read: abstract, Tables 2 and 5, scoring, cloud-cover sentence (arXiv HTML).
4. Szwarcman, D., Roy, S., Fraccaro, P., Gíslason, Þ. E., Blumenstiel, B., et al. Prithvi-EO-2.0: a versatile multi-temporal foundation model for Earth observation applications. arXiv:2412.02732, 2024. https://arxiv.org/abs/2412.02732 . Read: abstract.
5. Schmude, J., Roy, S., Trojak, W., Jakubik, J., et al. Prithvi WxC: foundation model for weather and climate. arXiv:2409.13598, 2024. https://arxiv.org/abs/2409.13598 . Read: abstract.
6. Jakubik, J., Yang, F., Blumenstiel, B., et al. TerraMind: large-scale generative multimodality for Earth observation. ICCV 2025 (per arXiv comments). https://arxiv.org/abs/2504.11171 . Read: abstract.
7. Herzog, H., Bastani, F., Zhang, Y., et al. OlmoEarth: stable latent image modeling for multimodal Earth observation. arXiv:2511.13655, 2025. https://arxiv.org/abs/2511.13655 . Read: full text (inputs, maps as training targets, no text). Venue: GEOID-Flood cites it as CVPR 2026, pp. 34806-34817; arXiv states none, not confirmed on a CVPR page.
8. Kuckreja, K., Danish, M. S., Naseer, M., Das, A., Khan, S., Khan, F. S. GeoChat: grounded large vision-language model for remote sensing. CVPR 2024, pp. 27831-27840. https://openaccess.thecvf.com/content/CVPR2024/html/Kuckreja_GeoChat_Grounded_Large_Vision-Language_Model_for_Remote_Sensing_CVPR_2024_paper.html . Read: abstract; venue from the CVF page in search.
9. Zhang, C., Wang, S. Good at captioning, bad at counting: benchmarking GPT-4V on Earth observation data. arXiv:2401.17600, 2024. https://arxiv.org/abs/2401.17600 . Read: abstract.
10. Danish, M. S., Munir, M. A., Shah, S. R. A., Kuckreja, K., Khan, F. S., et al. GEOBench-VLM: benchmarking vision-language models for geospatial tasks. arXiv:2411.19325, 2024. https://arxiv.org/abs/2411.19325 . Read: abstract. Venue not stated.
11. Ma, Q., Lu, X., Liu, W., Duan, P., Kang, X., Li, S. SARVLM: a vision language foundation model for semantic understanding in SAR imagery. arXiv:2510.22665, 2025. https://arxiv.org/abs/2510.22665 . Read: abstract.
12. Liang, F., Cheng, S., Yi, C., Wang, Y. PixelArena: a benchmark for pixel-precision visual intelligence. arXiv:2512.16303, 2025. https://arxiv.org/abs/2512.16303 . Read: abstract.
13. Liu, W., Lin, J., Chen, R. Open-source image editing models are zero-shot vision learners. arXiv:2605.04566, 2026. https://arxiv.org/abs/2605.04566 . Read: abstract.
14. Zhang, C., Wang, Z., Long, Z., Wang, X., Yao, Q., Wu, W., Li, G. FloodVLM-Pix: language-guided pixel-level flood understanding. arXiv:2610.23377, 2026. https://arxiv.org/abs/2610.23377 . Read: abstract.
15. Madaan, A., Tandon, N., Gupta, P., et al. Self-Refine: iterative refinement with self-feedback. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html . Read: abstract; venue from the proceedings page in search.
16. Du, Y., Bai, F., Huang, T., Zhao, B. SegVol: universal and interactive volumetric medical image segmentation. NeurIPS 2024 (spotlight, per arXiv comments). https://arxiv.org/abs/2311.13385 . Read: Sec. 2.4 (zoom-out, crop, segment again, fill back).
17. Shen, S., Liu, K., Xie, J., Gao, S., Shen, C., Liu, G., Crispin-Ortuzar, M., Gao, S. R²Seg: training-free OOD medical tumor segmentation via anatomical reasoning and statistical rejection. arXiv:2511.12691, 2025. https://arxiv.org/abs/2511.12691 . Read: abstract (training-free, frozen segmenter on regions picked by a language model). Not cited in the bullets yet; a second relative of crop and paste. The old draft gives CVPR 2026 (oral); not confirmed today.
18. Ghiasi, G., Cui, Y., Srinivas, A., Qian, R., Lin, T.-Y., Cubuk, E. D., Le, Q. V., Zoph, B. Simple copy-paste is a strong data augmentation method for instance segmentation. CVPR 2021 (oral, per arXiv comments). https://arxiv.org/abs/2012.07177 . Read: abstract.
19. Otsu, N. A threshold selection method from gray-level histograms. IEEE Trans. Systems, Man, and Cybernetics 9(1):62-66, 1979. https://doi.org/10.1109/TSMC.1979.4310076 . Checked: bibliographic records in search only; paper not read.
20. Ronneberger, O., Fischer, P., Brox, T. U-Net: convolutional networks for biomedical image segmentation. MICCAI 2015. https://arxiv.org/abs/1505.04597 . Checked: arXiv record (accepted at MICCAI 2015). LNCS volume and pages not confirmed.
21. Murray, N. J., Phinn, S. R., DeWitt, M., Ferrari, R., Johnston, R., Lyons, M. B., Clinton, N., Thau, D., Fuller, R. A. The global distribution and trajectory of tidal flats. Nature 565:222-225, 2019. https://doi.org/10.1038/s41586-018-0805-8 . Read: abstract (Google Research publication page).
22. Wieland, M. s1s2_water (code), radar processing graph prepare/preproc_s1_snap.xml. https://github.com/MWieland/s1s2_water . Read on 2026-11-12 (PAPER_REFERENCE.md); not re-read today.

Still "citation needed":
- A source that general VLM training data has little satellite imagery.
- A source for the fixed dB thresholds (-18 to -24 dB) of the simple baseline.
- A mudflat example closer to Pimento's own interest, if Murray et al. [21] is not the right one.
- The method crop and paste extends (the second "TKTK" in the Introduction).

---

## Open questions for Pimento / Sam
- **The method crop and paste extends.** No paper I read matches "a method designed for training on non-geospatial data" and also does what we do. Copy-Paste [18] matches the description (training-time, everyday photos) but does something different. SegVol [16] does nearly what we do (crop, segment again, fill back) but on CT scans, mainly at use time, with a trained model. Which one did Pimento mean? Or is it a third paper? The older claim ("a training method for object detection in geospatial data") still has no paper behind it.
- **Name of our method** (the first "TKTK"). The code calls it crop and paste. Pick a name; I haven't invented one.
- **"VLMs are not systematically benchmarked on satellite imagery"** is too strong: [9] and [10] benchmark them on optical satellite images. Suggest: "not tested on SAR, nor as image generators that draw masks". OK?
- **"Many are optical-only"**: Prithvi-EO-2.0 is, OlmoEarth and TerraMind are not. Suggest "some".
- **Which methods go in the paper?** The outline names zero-shot, generator with oracle, critic with oracle and crop and paste. The code also has a majority vote, the model improving its own attempt, and a free-text critic without the oracle. Keep all eight rows in the master table, or only the outline's?
- **Optical baseline**: the code has simple thresholds for SAR only. Add one for the optical columns (e.g. a water index), or leave those cells empty?
- **No model runs yet.** All model results are TKTK. "Exact models used" can only be filled after the runs; Gemini `gemini-nano-banana-2.1` is the default that's set up, OpenRouter (FLUX.2 Klein + DeepSeek) is wired up but uncalibrated, and ChatGPT and Claude were never run.
- **`selftest.py` stopped with an error on 2026-11-13.** At the outline check (`selftest.py` line 82), a reply with numbers written as text ("1") raised a failed-call error that the test didn't catch, and it exited with status 1. The code was being edited at the time. Fix and re-run before any paid run. The check counts in the notes also disagree (README 114, decisions log 113).
- **Out-of-date notes**: the READMEs say 7 nearly dry S1S2-Water images; there are 8 (3 with none, 5 with 10-153 water pixels). The old draft's zero-shot prompt is older than the code's.
- **S1 vs S2 label agreement on S1S2-Water**: README says 0.916 mean (17 images), the decisions log says 0.929. Not checked here, so left out of the draft.
- **Pilot numbers**: kept out entirely, because they come from a different setup. OK, or do you want one marked sentence about the pilot?
- **Possible 4th contribution** (released code that records every call and checks the model's picture isn't shifted): include or not?
