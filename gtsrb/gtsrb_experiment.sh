#!/usr/bin/env bash
# GTSRB occlusion experiment - everything lives in <GTRSB>/occ_exp so the original dataset is never touched.
# Usage:  bash gtsrb_experiment.sh /path/to/GTRSB /path/to/occluder_rgba.png /path/to/scripts_folder
# Run it step by step (copy the lines you need) - steps 3-5 are long GPU jobs.
set -e
GT="${1:?path to the GTRSB folder (contains Train/, Test/, Train.csv, Test.csv)}"
ASSET="${2:?path to occluder_rgba.png (the same tree asset used for the road photos)}"
SRC="${3:-.}"                              # folder holding the .py scripts
EXP="$GT/occ_exp"

# 1. workspace + scripts
mkdir -p "$EXP"
cp "$SRC"/{gtsrb_prepare.py,occlusion_generator.py,train_all_models_v2.py,train_from_mid.py,evaluate_test_v2.py,fg_models_v2.py,train_fg_v2.py,evaluate_fg_v2.py,aggregate_seeds.py} "$EXP"/ 2>/dev/null || true
cp "$ASSET" "$EXP/occluder_rgba.png"
cd "$EXP"

# 2. data: convert GTSRB -> photos+xml+split (split BY TRACK), then occlude at 8 levels
python gtsrb_prepare.py --gtsrb-root "$GT" --out gtsrb_prep --frames-per-track 5 --test-max 2500
python occlusion_generator.py generate --photos gtsrb_prep/photos --xml gtsrb_prep/xml --asset occluder_rgba.png \
       --out occ_gtsrb --split gtsrb_prep/gtsrb_split.json --seed 2026
python audit_occlusion_levels.py --help >/dev/null 2>&1 && echo "(optional) run audit_occlusion_levels.py on occ_gtsrb"

# 3. train A-E (seed 42), then F and G, all on GTSRB (separate folders via --suffix _gtsrb)
#    python train_all_models_v2.py --data-root occ_gtsrb --manifest occ_gtsrb/manifest_crops.json --suffix _gtsrb --seed 42
#    python train_fg_v2.py         --data-root occ_gtsrb --manifest occ_gtsrb/manifest_crops.json --suffix _gtsrb --seed 42
# 4. evaluate ONCE on the official test split
#    python evaluate_fg_v2.py --data-root occ_gtsrb --manifest occ_gtsrb/manifest_crops.json --suffix _gtsrb --out eval_gtsrb --ref E
