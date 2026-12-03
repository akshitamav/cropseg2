# What is in this folder
Keep this up to date when files move. How to run things: `README.md`.

```
project_ver2/
├── README.md                     what the project is, how to run it, scoring, limits
├── CONTENTS.md                   this file
├── PAPER_REFERENCE.md            what the three dataset papers did, and how our setup compares
├── docs/decisions.md             every data, preprocessing, prompt, method, metric and evaluation decision, with evidence (PROPOSED until approved)
├── docs/dataset_mirroring_spec.md   how each dataset paper and its code preprocessed and chose test images, and how we differ (D-070)
├── docs/invented_rules_audit.md      every selection, cleanup and threshold rule we invented, who added it, whether you opted in (2026-11-19)
├── requirements.txt              pinned Python packages (Python 3.15)
├── requirements-lock.txt         every package in .venv with its exact version (pip freeze)
├── requirements-dev.txt          mypy and pyflakes, only for checking the code: .venv/bin/python -m mypy (settings in mypy.ini, strict)
├── mypy.ini                      the type-check settings: every Python file of the project, strict
├── .env.example                  the API keys to fill in (copy to .env, which is not shared)
├── .claude/agents/verifier.md    Claude Code subagent: skeptical read-only check of a change, gives PASS / PASS WITH ISSUES / FAIL
│
├── llm.py                        paint() a picture back, ask() text back. Providers gemini, openrouter (FLUX.2 Klein + DeepSeek), chatgpt, claude, fake
├── masks.py                      picture => mask (paint colour per band), overlays, scoring
├── data.py                       paths, VH windows, the test images and their labels, saving runs (Run), checking them (check, status)
├── prompts.py                    every prompt sent to a model, one global each, with a comment on where it is used
├── methods.py                    the eight methods (zero_shot, voting, the loops, crop and paste) and the critic's box reader
├── run.py                        runs one method on the test images, SAR (VH) or optical (optical_rgb)
├── analyze.py                    summary, paired tests, threshold sensitivity, no-model baselines, gallery. No calls
├── selftest.py                   160 checks with the misbehaving fake model (temp folder, no calls): run after every change
│
├── datasets_download/
│   ├── download_datasets.sh      Sen1Floods11 (gsutil) and S1S2-Water (Zenodo)
│   └── datasets/                 the raw downloads (s1s2_water links to /big/datasets/s1s2-water)
├── datasets_processing/
│   ├── README.md                 what each dataset ships, what we do to it
│   ├── common_structure.py       shared steps: run SNAP, save the PNGs and the label
│   ├── convert_sen1floods11.py   hand-labeled images => PNGs
│   ├── convert_s1s2_water.py     test whole images => 8 random 512 x 512 tiles each at 10 m
│   ├── convert_geoid_flood.py    held-out images => 512 x 512 tiles (writes to /big)
│   ├── export_optical.py         optical_rgb.png, and S1S2-Water's Sentinel-2 label
│   ├── vh_windows.py             the VH window of each dataset from the SAR alone
│   ├── graphs/*.xml              the SNAP graph of each dataset: sen1floods11.xml, s1s2_water.xml, geoid_flood_paper.xml
│   └── datasets_converted/       <dataset>/<image>/{VH,VV,optical_rgb,ground_truth*}.png
├── data_selection/
│   ├── README.md                 the selection rules
│   ├── select_images.py          picks the 60 test images
│   └── data_selected/            selected_test.csv (the 60), test/ copies of each image (SAR, optical, labels) for looking at
├── runs/                         every step of every run: <model>/<method>[_optical_rgb]/<dataset>/<image>/ (see data.py)
├── results/                      tables from analyze.py
├── results_gallery/              pictures from analyze.py gallery
└── unused/                       old code, results and data from earlier setups. Not used by anything (unused/CONTENTS.md)
```

2026-11-12: the 19 scripts at the top level were merged into the six above (samples.py + record.py => data.py; the eight method
files => methods.py; run_optical.py => run.py --band; summarize, paired_tests, threshold_sensitivity, baseline_otsu, make_gallery => analyze.py)
