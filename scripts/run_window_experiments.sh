#!/usr/bin/env bash
set -euo pipefail
TILE=128; STRIDE=64; MIN_SHARE=0.003
OCC=occ_detector_C1/best_occdet.pth
SUFFIX=_fol
OUT=window_runs; mkdir -p "$OUT"
SETS=(orig broad maple)
declare -A MAN=( [orig]=occ_dataset [broad]=occ_foliage_broad [maple]=occ_foliage_maple )
DETS=(clean occ)
declare -A W=( [clean]=yolo_runs_v2/sign_detector_clean_v2/weights/best.pt [occ]=yolo_runs_v2/sign_detector_v2/weights/best.pt )
{ echo "date: $(date -Is)"; echo "host: $(hostname)"; md5sum oracle_photo_inpaint.py full_pipeline.py pipeline_utils.py occlusion_detector.py evaluate_test_v2.py train_all_models_v2.py; md5sum "$OCC" "${W[clean]}" "${W[occ]}" model_E_advanced_unet_fol/*.pth 2>/dev/null; } > "$OUT/environment.txt"
for s in "${SETS[@]}"; do
  for d in "${DETS[@]}"; do
    name="${s}_${d}"
    cmd=(python oracle_photo_inpaint.py --manifest "${MAN[$s]}/manifest_photos.json" --data-root "${MAN[$s]}" --weights "${W[$d]}" --suffix "$SUFFIX" --split test --variants gtbox tiles tiles_pred comp_pred --clean-control --tile $TILE --stride $STRIDE --min-share $MIN_SHARE --occ-ckpt "$OCC" --out "$OUT/$name")
    echo "${cmd[*]}" | tee "$OUT/$name.cmd"
    "${cmd[@]}" 2>&1 | tee "$OUT/$name.log"
  done
done
python - <<'PY'
import json,os
out="window_runs"; cols=["clean","never","gtbox","tiles","tiles_pred","comp_pred","clean_tiles_pred","clean_comp_pred"]
print(f"{'run':14s}"+"".join(f"{c:>17s}" for c in cols))
for n in sorted(x for x in os.listdir(out) if os.path.isdir(os.path.join(out,x))):
    p=os.path.join(out,n,"summary.json")
    if not os.path.exists(p): continue
    o=json.load(open(p))["overall"]
    print(f"{n:14s}"+"".join(f"{o[c]['f1']['mean']:17.3f}" if c in o else f"{'-':>17s}" for c in cols))
PY
