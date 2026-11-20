#!/usr/bin/env bash
# RTL checks of the MonarchAttention build, plus a regression run of the original builds.
#   1. Monarch (block 5) model, balanced12 and keep_all, INT8 and 16-bit Monarch builds
#   2. original checkpoint, original softmax builds (16-bit and INT8), keep_all and balanced12
# Leaves the export of the original checkpoint with the per-channel INT8 scales.
# Usage: team/joaquin/part4/run_monarch_sims.sh   (logs in team/joaquin/part4/logs/sim_*.log)
set -euo pipefail
cd "$(dirname "$0")/../../.."
logs=team/joaquin/part4/logs
mkdir -p "$logs"
summary() {  # log
    printf "%-44s latency %-6s between %-7s %s\n" "$(basename "$1" .log)" \
        "$(grep latency_single_image "$1" | awk '{print $3}')" \
        "$(grep cycles_between_results "$1" | awk '{print $3}')" \
        "$(grep -o 'RESULT: [A-Z]*' "$1")"
}

python python/export_float_weights.py --checkpoint ViT_model_monarch_b5_t1_balanced12.pt
python python/export_rtl_data.py --samples 20 --int8 scales_monarch_b5_t1_balanced12 --monarch 5 \
    --cases balanced12 keep_all > "$logs/export_monarch.log"
for args in "--int8 --monarch balanced12" "--int8 --monarch keep_all" "--monarch balanced12" "--monarch keep_all"; do
    log="$logs/sim_monarch_${args// /_}.log"
    ./run_sim.sh $args > "$log" 2>&1 || true
    summary "$log"
done

python python/export_float_weights.py
python python/export_rtl_data.py --samples 20 --int8 > "$logs/export_original.log"
for args in "keep_all" "balanced12" "--int8 keep_all" "--int8 balanced12"; do
    log="$logs/sim_original_${args// /_}.log"
    ./run_sim.sh $args > "$log" 2>&1 || true
    summary "$log"
done
