#!/usr/bin/env bash
# All of Part 3. Assumes the TODOs of python/quantize_ptq.py are filled in and the fine-tuned
# checkpoints of Part 2 exist (checkpoint/ViT_model_ft_<mask>.pt).
#   1. PTQ on the original checkpoint, per channel and per tensor, every mask on the INT8 build
#   2. PTQ on each fine-tuned checkpoint (calibrated on that checkpoint), its mask on INT8
#   3. restore the export of the original checkpoint with the per-channel scales
# Usage: team/joaquin/part3/run_part3.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
here=team/joaquin/part3
mkdir -p "$here/logs"

python python/export_float_weights.py
python python/quantize_ptq.py > "$here/logs/ptq_per_channel.log" 2>&1
python python/quantize_ptq.py --per_tensor_weights --out scales_ptq_per_tensor > "$here/logs/ptq_per_tensor.log" 2>&1
"$here/run_int8.sh" per_channel scales_ptq
"$here/run_int8.sh" per_tensor scales_ptq_per_tensor

for m in prune4 balanced6 balanced12; do
    python python/export_float_weights.py --checkpoint "ViT_model_ft_$m.pt"
    python python/quantize_ptq.py --checkpoint "ViT_model_ft_$m.pt" --out "scales_ft_$m" > "$here/logs/ptq_ft_$m.log" 2>&1
    "$here/run_int8.sh" "ft_$m" "scales_ft_$m" "$m"
done

python python/export_float_weights.py
python python/export_rtl_data.py --samples 20 --int8 scales_ptq | tail -1
