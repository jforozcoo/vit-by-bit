#!/usr/bin/env bash
# Fixed-point accuracy of the MonarchAttention models (16-bit and INT8 golden models).
# For each (checkpoint, mask): export its float weights, calibrate INT8 scales with
# MonarchAttention, then eval_fixed.py --monarch. Restores the original export at the end.
# Usage: team/joaquin/part4/run_monarch_fixed.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
here=team/joaquin/part4
mkdir -p "$here/logs"

run() {  # block mask
    local b="$1" m="$2" tag="monarch_b$1_t1_$2"
    python python/export_float_weights.py --checkpoint "ViT_model_$tag.pt"
    python "$here/calibrate_monarch.py" --block "$b" --checkpoint "ViT_model_$tag.pt" \
        --out "scales_$tag" > "$here/logs/calib_$tag.log" 2>&1
    python python/eval_fixed.py --case "$m" --monarch "$b" --int8 "scales_$tag" \
        | tee "$here/logs/eval_fixed_$tag.log"
}

run 5 balanced12
run 5 keep_all
run 10 balanced12

python python/export_float_weights.py
