#!/usr/bin/env bash
set -euo pipefail
code_root="$(cd "$(dirname "$0")/.." && pwd)"
root=/data2/liuyang/proj_2/rstar-marvel
python=/data2/liuyang/proj_2/rstar/venv/bin/python
gpu="$1"
worker="${2:-primary}"
batch_size="${3:-4}"
case "$worker" in primary) suffix="" ;; secondary) suffix="_secondary" ;; *) exit 2 ;; esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4
export PYTHONPATH="$code_root:/data1/liuyang/proj_2/advance/rstar-pida"
exec 9>"$root/logs/test_metrics${suffix}.lock"
flock -n 9 || { echo 'Test evaluator already running'; exit 1; }
test -s "$root/test_metrics/smoke_validation.json"
"$python" -c 'import json,sys;assert json.load(open(sys.argv[1]))["complete"]' "$root/test_metrics/smoke_validation.json"
nvidia-smi -i "$gpu" --query-gpu=index,memory.free,utilization.gpu --format=csv
printf '%s\n' "$$" > "$root/logs/test_metrics${suffix}.pid"
exec "$python" -u "$code_root/scripts/periodic_test.py" "$root" --worker "$worker" --batch-size "$batch_size"
