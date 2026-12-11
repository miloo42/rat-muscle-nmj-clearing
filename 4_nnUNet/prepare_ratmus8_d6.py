"""Build Dataset006_ratmus8NMJ (round 1 + 2 + 3 labels) with a fixed validation set.

Training : round1  round1/chosen_chunks + round1/gt_chunks          (16)
           round2  round2/chunks  + round2/round2_gt_chunks          (15, one has no map)
           round3  round3/chunks  + round3/round3_gt_chunks, minus VAL (8)
Validation: one round3 chunk per image (VAL below, 8 chunks)

A chunk without a semantic map is skipped (not used anywhere).
All cases go to imagesTr; the train/val split is written to
nnUNet_preprocessed/Dataset006_ratmus8NMJ/splits_final.json as fold 0, so train with fold 0
(not 'all') to get a real validation score.

Run in nnunet-env:  python prepare_ratmus8_d6.py
"""
import os
import shutil
from pathlib import Path

import numpy as np
import tifffile

nnunet_root = Path(__file__).resolve().parent
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
os.environ['nnUNet_raw'] = str(nnunet_root / "nnUNet_raw")
os.environ['nnUNet_preprocessed'] = str(nnunet_root / "nnUNet_preprocessed")
os.environ['nnUNet_results'] = str(nnunet_root / "nnUNet_results")

from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed

# ---------------- settings ----------------
labeling_dir = nnunet_root.parent / "3_Labeling"
SOURCES = {  # round -> (chunk folder, semantic map folder)
    "round1": (labeling_dir / "round1" / "chosen_chunks", labeling_dir / "round1" / "gt_chunks"),
    "round2": (labeling_dir / "round2" / "chunks", labeling_dir / "round2" / "round2_gt_chunks"),
    "round3": (labeling_dir / "round3" / "chunks", labeling_dir / "round3" / "round3_gt_chunks"),
}
# validation: one round3 chunk per image (picked at random, rng seed 0)
VAL = [
    "0_2026_09_24_20B_full_630_700_MFS2_2x2_A_50ms_manual_fused_r3bright_z22_y2_x3",
    "1_2026_09_29_17L_full_630_700_MFS2_2x2_A_50ms_fused_r3bright_z11_y4_x3",
    "2_2026_09_29_23B_full_630_700_MFS2_2x2_A_50ms_fused_r3bright_z36_y4_x1",
    "3_2026_10_08_22B_full_630_700_MFS2_2x2_A_50ms_fused_r3bright_z13_y7_x4",
    "4_2026_10_09_16B_full_630_700_MFS2_2x2_A_50ms_fused_r3bright_z14_y2_x2",
    "5_2026_10_09_21L_full_630_700_MFS2_2x2_A_50ms_fused_r3bright_z13_y3_x2",
    "6_2026_10_13_20L_full_630_700_MFS2_2x2_A_50ms_fused_r3bright_z19_y4_x4",
    "7_2026_10_14_17B_full_630_700_MFS2_2x2_A_50ms_1_fused_r3bright_z22_y6_x4",
]
task_id = 6
task_name = "ratmus8NMJ"
spacing = [1, 1, 1]
# ------------------------------------------

dataset_name = "Dataset%03.0d_%s" % (task_id, task_name)
raw_dir = join(nnUNet_raw, dataset_name)
if os.path.isdir(raw_dir):
    shutil.rmtree(raw_dir)  # rebuild from scratch so no stale cases stay behind
imagestr = join(raw_dir, 'imagesTr')
labelstr = join(raw_dir, 'labelsTr')
maybe_mkdir_p(imagestr)
maybe_mkdir_p(labelstr)

cases = []  # (round, image path, label path)
for rnd, (chunk_dir, gt_dir) in SOURCES.items():
    assert chunk_dir.is_dir() and gt_dir.is_dir(), f"missing folder for {rnd}: {chunk_dir} / {gt_dir}"
    for img in sorted(chunk_dir.glob("*.tiff"), key=lambda f: f.stem):
        gt = gt_dir / f"semantic map - {img.stem}.tif"
        if not gt.exists():
            print(f"  skip (no semantic map): {rnd} {img.name}")
            continue
        cases.append((rnd, img, gt))

missing_val = set(VAL) - {img.stem for _, img, _ in cases}
assert not missing_val, f"validation chunks without image/label: {missing_val}"

mapping, train_ids, val_ids = {}, [], []
for i, (rnd, img_path, gt_path) in enumerate(cases):
    case_id = f"image_{i:03d}"
    img = tifffile.imread(str(img_path))
    label_bin = (tifffile.imread(str(gt_path)) > 0).astype(np.uint8)
    assert img.shape == label_bin.shape, f"shape mismatch {img_path.name}: {img.shape} vs {label_bin.shape}"

    shutil.copy(img_path, join(imagestr, case_id + "_0000.tif"))
    save_json({'spacing': spacing}, join(imagestr, case_id + '.json'))
    tifffile.imwrite(join(labelstr, case_id + ".tif"), label_bin, compression='zlib')
    save_json({'spacing': spacing}, join(labelstr, case_id + '.json'))

    split = "val" if img_path.stem in VAL else "train"
    (val_ids if split == "val" else train_ids).append(case_id)
    mapping[case_id] = {"round": rnd, "split": split, "chunk": img_path.name}
    print(f"  {case_id} {split:5s} {rnd}: {img_path.name}  (label voxels: {int(label_bin.sum())})")

save_json(mapping, join(raw_dir, 'chunk_mapping.json'), sort_keys=False)

generate_dataset_json(raw_dir, {0: 'CT'}, {'background': 0, 'NMJ': 1}, len(cases), '.tif',
                      dataset_name=dataset_name)

# custom split: fold 0 = our train/val; nnU-Net uses this instead of a random 5-fold split
splits = [{"train": train_ids, "val": val_ids}]
save_json(splits, join(raw_dir, 'splits_final.json'), sort_keys=False)  # backup copy
pre_dir = join(nnUNet_preprocessed, dataset_name)
maybe_mkdir_p(pre_dir)
save_json(splits, join(pre_dir, 'splits_final.json'), sort_keys=False)

print(f"done: {len(cases)} cases -> {len(train_ids)} train, {len(val_ids)} val (fold 0)")
