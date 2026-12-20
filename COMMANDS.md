# Exact commands

Run from the folder that holds `occ_dataset/`, the photos and the annotations (`e/`). Marks: **[config]** = copied from a saved run_config.json or log; **[flags]** = flag names checked against the scripts, values from the paper and folder names.

## 1. Occluded dataset [flags]
`python src/occlusion_generator.py --asset <tree-canopy image> --photos <photos folder> --xml e --out occ_dataset --seed 2026`
All generator settings used are stored in `results/occ_dataset/config.json`; the full option list is in `docs/cli_arguments.txt`.

## 2. Reconstruction models A-E, seed 42 [config]
`python src/train_all_models_v2.py --data-root occ_dataset --manifest occ_dataset/manifest_crops.json --suffix _v2 --seed 42`
Defaults (batch 8, 60 epochs, lr 1e-4, weight decay 1e-4, early stop 12, flips 0.5 and 0.2) are recorded in each `results/model_*_v2/run_config.json`.
Seeds 43 and 44: add `--seed 43 --suffix _v2_s43` and `--seed 44 --suffix _v2_s44`.

## 3. Models F and G [flags]
`python src/train_fg_v2.py --data-root occ_dataset --manifest occ_dataset/manifest_crops.json --suffix _v2 --seed 42`

## 4. Reconstruction evaluation and seeds [flags]
`python src/evaluate_test_v2.py --data-root occ_dataset --manifest occ_dataset/manifest_crops.json --suffix _v2 --seed 42 --out eval_test_v2`
`python src/evaluate_fg_v2.py --help`   (same data arguments, output `eval_fg_v2`)
`python src/aggregate_seeds.py --dirs eval_test_v2 eval_test_v2_s43 eval_test_v2_s44 --seeds 42 43 44 --out <output folder>`

## 5. LaMa fine-tuning [config, lr 5e-5 run]
`python src/finetune_lama.py --manifest occ_dataset/manifest_photos.json --data-root occ_dataset --xml e --min-side 32 --lama-weights big-lama.pt --out lama_ft_lr5e5 --epochs 10 --batch 8 --lr 5e-5 --wd 0 --dil-px 4 --seed 42 --w-hole 1.0 --w-known 0.1 --w-perc 0.0 --clip 1.0`
The other rate is in `results/lama/lama_ft/finetune_log.json`. `big-lama.pt` is the released LaMa model and is not part of this repository.

## 6. Classical and LaMa comparison [flags]
`python src/compare_inpainters.py --manifest occ_dataset/manifest_photos.json --data-root occ_dataset --xml e --min-side 32 --lama-weights big-lama.pt --lama-ft-weights <fine-tuned LaMa file> --dil-px 4 --tag <name>`
Outputs: `results/recon_cmp`, `recon_cmp_ft`, `recon_cmp_ft2` (summary.json, per_box.csv).

## 7. OccDet-Net v2 [config]
`python src/occlusion_detector.py train --data-root occ_dataset --out occ_detector_v2 --seed 42`
(batch 16, 100 epochs, lr 3e-4, patience 15, width 32 are the defaults; see `results/occ_detector_v2/run_config.json`.)

## 8. Foliage extension [config for C1, flags for the rest]
`python src/make_foliage_testset.py --data-root occ_dataset --manifest occ_dataset/manifest_photos.json --xml e --split test --styles broad maple --out-root <output root>`
`python src/train_occdet_robust.py --data-root occ_dataset --out occ_detector_C1 --epochs 100 --lr 3e-4 --patience 15 --width 32 --seed 42 --styles needle grass --paint-p 0.5 --recolour-p 0.5 --recon-w 0.5 --cls-w 0.2`
`python src/train_modelE_foliage.py --data-root occ_dataset --manifest occ_dataset/manifest_crops.json --letter E --suffix _fol --seed 42 --epochs 60 --styles needle grass`
(paint probability and noisy-mask probability: the script defaults; the saved config does not record them.)

## 9. YOLOv5s detectors [config for the clean run]
`python src/prepare_detector_dataset_v2.py --data-root occ_dataset --manifest occ_dataset/manifest_photos.json --xml e --out yolo_dataset_v2`
`python src/train_yolov5_v2.py --data yolo_dataset_clean_v2/data.yaml --init yolov5su.pt --imgsz 640 --batch 16 --epochs 100 --patience 30 --seed 42 --project yolo_runs_v2 --name sign_detector_clean_v2`
Occlusion-trained detector: `--data yolo_dataset_v2/data.yaml --name sign_detector_v2` (arguments in `results/yolo_runs_v2/sign_detector_v2/args.yaml`).

## 10. Detection, latency and windows
`bash scripts/run_main_pipeline.sh` and `bash scripts/run_window_experiments.sh` (exact commands inside).

## 11. Training hardware
Models A-E, OccDet-Net: A100 80GB MIG 3g.40gb (PyTorch 2.5.1, CUDA 12.1). Model F: NVIDIA L40S. Model E (foliage): PyTorch 2.5.1, CUDA 11.8. GPU results can differ slightly between hardware.
