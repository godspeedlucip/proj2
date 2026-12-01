#!/usr/bin/env bash
set -euo pipefail
code_root="$(cd "$(dirname "$0")/.." && pwd)"
run_root=/data2/liuyang/proj_2/rstar-marvel
python=/data2/liuyang/proj_2/rstar/venv/bin/python
gpu="$1"
run_dir="$run_root/train"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4
export PYTHONPATH="$code_root:/data1/liuyang/proj_2/advance/rstar-pida"
mkdir -p "$run_root/logs" "$run_root/configs"
exec 9>"$run_root/logs/train.lock"
flock -n 9 || { echo 'Another RSTAR-MARVEL training process holds the lock'; exit 1; }
test -s "$run_root/data/inventory.json"
test -s "$run_root/data/projection_manifest.json"
"$python" -c 'import json,sys; assert json.load(open(sys.argv[1]))["complete"]' "$run_root/smoke/report.json"
config="$run_root/configs/heart_main_gt_direct.json"
if [[ -e "$config" ]]; then
    cmp "$code_root/configs/heart_main_gt_direct.json" "$config"
else
    cp "$code_root/configs/heart_main_gt_direct.json" "$config"
fi
resume_args=()
if [[ -d "$run_dir" ]]; then
    test -s "$run_dir/last.pt" || { echo 'Existing run directory has no valid checkpoint; inspect before resuming'; exit 1; }
    resume_args=(--resume "$run_dir/last.pt")
fi
nvidia-smi -i "$gpu" --query-gpu=index,memory.free,utilization.gpu --format=csv
printf '%s\n' "$$" > "$run_root/logs/train.pid"
exec "$python" -u -m rstar_marvel train "$config" "$run_dir" --device cuda "${resume_args[@]}"
