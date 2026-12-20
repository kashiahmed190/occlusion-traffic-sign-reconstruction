#!/usr/bin/env bash
set -euo pipefail
OUT=main_runs; mkdir -p "$OUT"
CLEAN=yolo_runs_v2/sign_detector_clean_v2/weights/best.pt
OCCW=yolo_runs_v2/sign_detector_v2/weights/best.pt
COMMON=(--occ-ckpt occ_detector_v2/best_occdet.pth --suffix _v2 --recon-letter E --paste mask --dil-px 4
        --conf-accept 0.25 --nms-iou 0.5 --iou-eval 0.5 --max-props 16 --min-side 32 --imgsz 640 --det-iou 0.45)
{ echo "date: $(date -Is)"; echo "host: $(hostname)"; nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true
  md5sum full_pipeline.py pipeline_utils.py occlusion_detector.py evaluate_test_v2.py train_all_models_v2.py make_level_table.py || true
  md5sum occ_detector_v2/best_occdet.pth model_E_advanced_unet_v2/*.pth "$CLEAN" "$OCCW" 2>/dev/null || true
  python -c "import torch,ultralytics;print('torch',torch.__version__,'ultralytics',ultralytics.__version__)" || true; } > "$OUT/environment.txt"
run () {
  name=$1; shift
  cmd=(python full_pipeline.py "$@")
  echo "${cmd[*]}" | tee "$OUT/$name.cmd"
  "${cmd[@]}" 2>&1 | tee "$OUT/$name.log"
}
run val_clean_f0.001 evaluate --split val  --weights "$CLEAN" --conf-prop 0.001 --tau-level 0.05 0.10 0.20 0.30 --tau-trust 0.60 "${COMMON[@]}" --out "$OUT/val_clean_f0.001"
run val_clean_f0.05  evaluate --split val  --weights "$CLEAN" --conf-prop 0.05  --tau-level 0.05 0.10 0.20 0.30 --tau-trust 0.60 "${COMMON[@]}" --out "$OUT/val_clean_f0.05"
for f in 0.001 0.05; do
  run test_clean_f$f evaluate --split test --weights "$CLEAN" --conf-prop $f --tau-level 0.10 --tau-trust 0.60 "${COMMON[@]}" --out "$OUT/test_clean_f$f"
  run test_occ_f$f   evaluate --split test --weights "$OCCW"  --conf-prop $f --tau-level 0.10 --tau-trust 0.60 "${COMMON[@]}" --out "$OUT/test_occ_f$f"
done
python make_level_table.py --csv "$OUT/test_clean_f0.001/per_record_test.csv" --main level@0.1 --also level_conf@0.1/0.6 2>&1 | tee "$OUT/level_table_main.log"
run latency_always     latency --split test --weights "$CLEAN" --conf-prop 0.001 --triggers always     --n 200 --warmup 10 "${COMMON[@]}" --out "$OUT/latency_always"
run latency_level_conf latency --split test --weights "$CLEAN" --conf-prop 0.001 --triggers level_conf --tau-level 0.10 --tau-trust 0.60 --n 200 --warmup 10 "${COMMON[@]}" --out "$OUT/latency_level_conf"
python - <<'PY'
import json,os,glob
for p in sorted(glob.glob("main_runs/*/summary_*.json")):
    o=json.load(open(p))["overall"]
    print(os.path.relpath(p,"main_runs"), {k:round(v["f1"]["mean"],3) for k,v in o.items()})
PY
