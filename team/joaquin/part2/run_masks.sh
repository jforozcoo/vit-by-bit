#!/usr/bin/env bash
# Export once, then measure accuracy (eval_fixed.py) and cycles (run_sim.sh) for each mask.
# Usage: team/joaquin/part2/run_masks.sh [tag] [mask ...]   (logs go to team/joaquin/part2/logs/<tag>/)
set -euo pipefail
cd "$(dirname "$0")/../../.."
tag="${1:-base}"; shift || true
masks=("$@")
[ ${#masks[@]} -eq 0 ] && masks=(keep_all prune4 prune6 balanced6 balanced12)
out="team/joaquin/part2/logs/$tag"
mkdir -p "$out"

python python/export_rtl_data.py --samples 20 | tee "$out/export.log"
for m in "${masks[@]}"; do
    python python/eval_fixed.py --case "$m" | tee "$out/eval_$m.log"
    ./run_sim.sh "$m" | tee "$out/sim_$m.log"
done

echo
printf "%-12s %-10s %-10s %-10s %s\n" mask q4.12_acc latency between result
for m in "${masks[@]}"; do
    acc=$(grep -o 'Q4.12 accuracy : [0-9.]*%' "$out/eval_$m.log" | awk '{print $4}')
    lat=$(grep latency_single_image "$out/sim_$m.log" | awk '{print $3}')
    btw=$(grep cycles_between_results "$out/sim_$m.log" | awk '{print $3}')
    res=$(grep -o 'RESULT: [A-Z]*' "$out/sim_$m.log" | awk '{print $2}')
    printf "%-12s %-10s %-10s %-10s %s\n" "$m" "$acc" "$lat" "$btw" "$res"
done | tee "$out/summary.txt"
