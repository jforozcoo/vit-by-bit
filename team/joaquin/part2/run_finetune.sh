#!/usr/bin/env bash
# Fine-tune the model for each mask, then export, evaluate and simulate it with that mask.
# Restores the export of the original checkpoint at the end.
# Usage: team/joaquin/part2/run_finetune.sh [mask ...]
set -euo pipefail
cd "$(dirname "$0")/../../.."
masks=("$@")
[ ${#masks[@]} -eq 0 ] && masks=(prune4 balanced6 balanced12)
here=team/joaquin/part2

for m in "${masks[@]}"; do
    python python/finetune.py --mask "$m" --out_checkpoint "ViT_model_ft_$m.pt" 2>&1 \
        | grep -v '%$' | tee "$here/finetune_$m.log"
    python python/export_float_weights.py --checkpoint "ViT_model_ft_$m.pt"
    "$here/run_masks.sh" "ft_$m" "$m" > /dev/null
    cat "$here/logs/ft_$m/summary.txt"
done

python python/export_float_weights.py
python python/export_rtl_data.py --samples 20 | tail -2
