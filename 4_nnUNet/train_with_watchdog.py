"""Run nnU-Net training and stop it if it collapses to all-background output.

Collapse = validation pseudo dice exactly 0 for ZERO_EPOCHS consecutive epochs (the Dataset006 from-scratch
run sat at 0 from epoch 3 and never recovered). The whole process tree is killed; restart with --c is NOT
useful in that case (change settings instead).

All arguments are passed to nnUNetv2_train. Output (nnU-Net's own log is in the results fold folder too):
  4_nnUNet/logs/train_<dataset>_<trainer>.log   full stdout
  one summary line per epoch on this script's stdout: epoch, train/val loss, pseudo dice, epoch time

Run in nnunet-env:
  python train_with_watchdog.py 7 3d_fullres 0 --npz -device cuda -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_1000epochs_os66
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ZERO_EPOCHS = 15

HERE = Path(__file__).resolve().parent
env = dict(os.environ,
           nnUNet_raw=str(HERE / "nnUNet_raw"),
           nnUNet_preprocessed=str(HERE / "nnUNet_preprocessed"),
           nnUNet_results=str(HERE / "nnUNet_results"),
           TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
           nnUNet_n_proc_DA="6",          # default 12 ran out of the 32 GB RAM
           PYTHONUNBUFFERED="1")
args = sys.argv[1:]
trainer = args[args.index("-tr") + 1] if "-tr" in args else "nnUNetTrainer"
log_path = HERE / "logs" / f"train_{args[0]}_{trainer}.log"
log_path.parent.mkdir(exist_ok=True)

# nnUNetv2_train.exe gives "Access is denied" on this machine -> start the entry point through python
cmd = [sys.executable, "-c", "import sys; from nnunetv2.run.run_training import run_training_entry; "
       "sys.argv=['nnUNetv2_train']+sys.argv[1:]; run_training_entry()", *args]
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        encoding="utf-8", errors="replace", bufsize=1)
print(f"started pid {proc.pid}, log {log_path}", flush=True)

zeros, ep, info = 0, None, {}
with open(log_path, "a", encoding="utf-8") as log:
    for line in proc.stdout:
        log.write(line)
        log.flush()
        if m := re.search(r"Epoch (\d+)\s*$", line):
            ep, info = int(m.group(1)), {}
        elif m := re.search(r"(train_loss|val_loss) (-?[\d.]+)", line):
            info[m.group(1)] = float(m.group(2))
        elif "Pseudo dice" in line:
            vals = [float(v) for v in re.findall(r"\(([-\d.e]+)\)", line)] or \
                   [float(v) for v in re.findall(r"[-\d.]+", line.split("Pseudo dice")[1])]
            info["dice"] = vals[0] if vals else float("nan")
            zeros = zeros + 1 if info["dice"] == 0 else 0
        elif m := re.search(r"Epoch time: ([\d.]+) s", line):
            print(f"{time.strftime('%m-%d %H:%M')} epoch {ep}: train {info.get('train_loss')}, val {info.get('val_loss')}, "
                  f"pseudo dice {info.get('dice')}, {float(m.group(1)):.0f} s"
                  + (f"  [{zeros} zero epochs in a row]" if zeros else ""), flush=True)
            if zeros >= ZERO_EPOCHS:
                print(f"COLLAPSE: pseudo dice 0 for {zeros} epochs -> killing training (pid {proc.pid})", flush=True)
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                sys.exit(2)
        elif re.search(r"Traceback|Error|error:", line):
            print("  " + line.rstrip(), flush=True)
proc.wait()
print(f"training exited with code {proc.returncode}", flush=True)
sys.exit(proc.returncode)
