# Traffic sign perception under visual occlusion

Code and result files for the paper "Traffic Sign Perception Under Visual Occlusion: Enhanced U-Net Reconstruction and a Comparative Study of Inpainting Architectures" (Ahmed, Khalid, Khan, Khan, Anwaar; University of Hull).

The paper builds an occlusion benchmark from the Road Sign Detection (RSD) dataset and GTSRB, compares seven reconstruction networks (Models A-G) with Telea, Navier-Stokes and LaMa, and tests an annotation-free reconstruct-then-detect pipeline (OccDet-Net mask estimation, Model E reconstruction, YOLOv5s re-detection).

## Layout
- `src/`      road-image code: occlusion generator, training and evaluation of Models A-G, LaMa fine-tune and comparison, OccDet-Net, full pipeline, window experiments, YOLOv5s scripts, foliage extension scripts.
- `scripts/`  `run_main_pipeline.sh` (detection and latency results) and `run_window_experiments.sh` (window variants).
- `gtsrb/`    GTSRB preparation, run script and the GTSRB copies of the scripts (`gtsrb/code/`, `gtsrb/results/`).
- `results/`  small result files only (json, csv, logs): reconstruction, seeds, baselines, OccDet-Net, detection, windows, YOLO training logs, split lists.
- `docs/`     code checksums, checkpoint checksums, list of scripts that were not included.

## Not included
Model checkpoints, images, the RSD photos and GTSRB images, the LaMa weights (`big-lama.pt`). Checkpoint checksums are in `docs/checkpoint_sha1_NOT_COPIED.txt`.

## Data
RSD dataset: <ADD LINK AND LICENCE>. GTSRB: <ADD LINK>. The occluder (tree-canopy) image is generated with seed 2026 by `src/occlusion_generator.py`; the image-level split is in `results/traintestsplit/data_split_v2.json`.

## Environment
See `results/main_runs/environment.txt` (PyTorch 2.5.1+cu121, one A100 MIG slice). Ultralytics `yolov5su` weights are used for the detectors.

## Reproducing the numbers
See `REGENERATE.md`.

## Notes on use of AI
Most of the paper text, and the run scripts `scripts/*.sh`, were drafted with AI assistance (Claude, Anthropic). The authors designed and ran all experiments and checked the numbers against the output files.

## Licence and citation
<ADD LICENCE>  |  <ADD CITATION AFTER PUBLICATION>
