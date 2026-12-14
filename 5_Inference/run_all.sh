#!/bin/bash
# Run infer_zarr.py on every sample in 1_Data, one after the other (nnunet-env). Logs in 5_Inference/logs/.
PY=/c/Users/P70089795/AppData/Local/miniforge3/envs/nnunet-env/python.exe
cd /x/2026_10_ratmus8/5_Inference
for f in /x/2026_10_ratmus8/1_Data/*.zarr; do
  sid=$(basename "$f" | cut -d_ -f1-4)
  if [ -f "out_labels/${sid}_labels.zarr/zarr.json" ] && grep -q "^done" "logs/${sid}.log" 2>/dev/null; then echo "$sid already done, skipped"; continue; fi
  echo "$(date '+%F %T') start $sid"
  PYTHONUNBUFFERED=1 "$PY" -W ignore infer_zarr.py "$f" > "logs/${sid}.log" 2>&1
  echo "$(date '+%F %T') end $sid (exit $?): $(grep -a '^done' logs/${sid}.log)"
done
