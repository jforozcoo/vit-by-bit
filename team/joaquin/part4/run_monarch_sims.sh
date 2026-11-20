#!/usr/bin/env bash
# RTL checks of every Part 4 build, each with its own trained model, plus a regression run of
# the original builds. Leaves the export of the original checkpoint with the per-channel INT8
# scales. Usage: team/joaquin/part4/run_monarch_sims.sh   (logs in team/joaquin/part4/logs/)
set -euo pipefail
cd "$(dirname "$0")/../../.."
logs=team/joaquin/part4/logs
mkdir -p "$logs"
summary() {  # log
    printf "%-52s latency %-6s between %-7s %s\n" "$(basename "$1" .log)" \
        "$(grep latency_single_image "$1" | awk '{print $3}')" \
        "$(grep cycles_between_results "$1" | awk '{print $3}')" \
        "$(grep -o 'RESULT: [A-Z]*' "$1")"
}
sim() {  # tag, run_sim.sh arguments
    local log="$logs/sim_$1.log"; shift
    ./run_sim.sh "$@" > "$log" 2>&1 || true
    summary "$log"
}

for m in balanced12 keep_all; do
    tag="monarch_b5_t1_$m"
    python python/export_float_weights.py --checkpoint "ViT_model_$tag.pt" > /dev/null
    # Monarch, 16-bit attention products (INT8 and 16-bit linear layers)
    python python/export_rtl_data.py --samples 20 --int8 "scales_$tag" --monarch 5 --cases "$m" \
        > "$logs/export_$tag.log"
    sim "${tag}_int8" --int8 --monarch "$m"
    sim "${tag}_16bit" --monarch "$m"
    # Monarch, INT8 attention products
    [ -f "quant/att8_$tag.npz" ] || python team/joaquin/part4/calibrate_att8.py \
        --checkpoint "ViT_model_$tag.pt" --mask "$m" --out "att8_$tag" > /dev/null
    python python/export_rtl_data.py --samples 20 --int8 "scales_$tag" --monarch 5 --att8 "att8_$tag" \
        --cases "$m" > "$logs/export_${tag}_att8.log"
    sim "${tag}_int8_att8" --int8 --monarch "$m"
done

python python/export_float_weights.py > /dev/null
python python/export_rtl_data.py --samples 20 --int8 > "$logs/export_original.log"
for m in keep_all balanced12; do
    sim "original_16bit_$m" "$m"
    sim "original_int8_$m" --int8 "$m"
done
