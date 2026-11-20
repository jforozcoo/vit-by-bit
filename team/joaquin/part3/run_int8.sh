#!/usr/bin/env bash
# INT8 build: export with a scales file once, then measure accuracy (eval_fixed.py --int8) and
# cycles (run_sim.sh --int8) for each mask.
# Usage: team/joaquin/part3/run_int8.sh <tag> <scales> [mask ...]
#        (logs go to team/joaquin/part3/logs/<tag>/)
set -euo pipefail
cd "$(dirname "$0")/../../.."
tag="$1"; scales="$2"; shift 2
masks=("$@")
[ ${#masks[@]} -eq 0 ] && masks=(keep_all prune4 prune6 balanced6 balanced12)
out="team/joaquin/part3/logs/$tag"
mkdir -p "$out"

python python/export_rtl_data.py --samples 20 --int8 "$scales" > "$out/export.log" 2>&1
for m in "${masks[@]}"; do
    python python/eval_fixed.py --case "$m" --int8 "$scales" > "$out/eval_$m.log" 2>&1
    ./run_sim.sh --int8 "$m" > "$out/sim_$m.log" 2>&1
done

printf "%-12s %-10s %-10s %-10s %-8s %s\n" mask q4.12_acc int8_acc latency between result
for m in "${masks[@]}"; do
    q=$(grep -o 'Q4.12 accuracy : [0-9.]*%' "$out/eval_$m.log" | awk '{print $4}')
    i=$(grep -o 'INT8  accuracy : [0-9.]*%' "$out/eval_$m.log" | awk '{print $4}')
    lat=$(grep latency_single_image "$out/sim_$m.log" | awk '{print $3}')
    btw=$(grep cycles_between_results "$out/sim_$m.log" | awk '{print $3}')
    res=$(grep -o 'RESULT: [A-Z]*' "$out/sim_$m.log" | awk '{print $2}')
    printf "%-12s %-10s %-10s %-10s %-8s %s\n" "$m" "$q" "$i" "$lat" "$btw" "$res"
done | tee "$out/summary.txt"
