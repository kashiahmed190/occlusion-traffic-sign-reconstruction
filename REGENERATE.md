# Regenerating the paper's numbers

Every table in the paper comes from files under `results/`. Run on a GPU node; paths are relative to the folder holding the data.

| Paper item | Command | Output |
|---|---|---|
| Occluded dataset | `python src/occlusion_generator.py --help` | `occ_dataset/` (metadata.csv, manifests) |
| Models A-E (seeds 42, 43, 44) | `python src/train_all_models_v2.py --data-root occ_dataset --manifest occ_dataset/manifest_crops.json --suffix _v2 --seed 42` (also `--seed 43`, `--seed 44` with `--suffix _v2_s43` / `_v2_s44`) | `model_*_v2*/`, `eval_test_v2*/` |
| Models F, G | `python src/train_fg_v2.py` with the same arguments | `fg_model_*_v2/`, `eval_fg_v2/` |
| Evaluation, bootstrap | `python src/evaluate_test_v2.py --help`, `python src/evaluate_fg_v2.py --help`, `python src/aggregate_seeds.py --help` | `eval_*` |
| LaMa fine-tune | `python src/finetune_lama.py --help` | `lama_ft*/` |
| Telea, Navier-Stokes, LaMa comparison | `python src/compare_inpainters.py --lama-ft-weights <path>` | `recon_cmp*/` |
| OccDet-Net v2 | `python src/occlusion_detector.py train` (all defaults, seed 42) | `occ_detector_v2/` |
| YOLOv5s detectors (clean and occlusion-trained) | `python src/prepare_detector_dataset_v2.py --help`, `python src/train_yolov5_v2.py --help` | `yolo_runs_v2/` |
| Main detection and latency tables | `bash scripts/run_main_pipeline.sh` | `main_runs/` |
| Window / tile variants | `bash scripts/run_window_experiments.sh` | `window_runs/` |
| Foliage extension | `src/make_foliage_testset.py`, `src/train_modelE_foliage.py`, `src/train_occdet_robust.py` (`--help`) | `model_E_advanced_unet_fol/`, `occ_detector_C1/` |
| GTSRB | `bash g
| Qualitative figure | `

## Known ca
- Sev
- Th
- `gt
- Late
