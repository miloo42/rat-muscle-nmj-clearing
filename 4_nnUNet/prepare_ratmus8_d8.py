"""Build Dataset008_ratmus8NMJ = Dataset007 minus 9 pure-background training chunks (2026-12-14).

Pure background (outside the tissue, ~0% tissue; found with cluster_empty_chunks.py) is never predicted, because
inference only runs inside the tissue mask. Only one is kept (16B random z37_y0_x4, with a strip of tissue edge).

Training : round1  round1/chosen_chunks + round1/gt_chunks
           round2  round2/chunks  + round2/round2_gt_chunks   (17L z23_y2_x1 has no map -> skipped)
           round3  round3/chunks  + round3/round3_gt_chunks   (incl. the 8 chunks that were validation in Dataset006)
Validation: round4  round4/chunks  + round4/round4_gt_chunks   (16 chunks, all must have a map)

Labels are read from the *_gt_chunks folders (your corrected copies), never from pred_labels.
Split written to nnUNet_preprocessed/Dataset007_ratmus8NMJ/splits_final.json as fold 0 -> train fold 0.
Run in nnunet-env:  python prepare_ratmus8_d7.py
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
    "round4": (labeling_dir / "round4" / "chunks", labeling_dir / "round4" / "round4_gt_chunks"),
}
EXCLUDE = [  # pure background, outside the tissue (chunk name endings)
    "20L_full_630_700_MFS2_2x2_A_50ms_fused_random_z17_y8_x1",
    "22B_full_630_700_MFS2_2x2_A_50ms_fused_r2random_z25_y5_x4",
    "21L_full_630_700_MFS2_2x2_A_50ms_fused_r2random_z3_y5_x3",
    "21L_full_630_700_MFS2_2x2_A_50ms_fused_r2random_z39_y3_x4",
    "17B_full_630_700_MFS2_2x2_A_50ms_1_fused_r2random_z1_y4_x5",
    "17B_full_630_700_MFS2_2x2_A_50ms_1_fused_r2random_z23_y4_x2",
    "20B_full_630_700_MFS2_2x2_A_50ms_manual_fused_r2random_z17_y0_x2",
    "22B_full_630_700_MFS2_2x2_A_50ms_fused_random_z24_y10_x1",
    "20L_full_630_700_MFS2_2x2_A_50ms_fused_r2random_z24_y0_x2",
]
VAL_ROUNDS = {"round4"}   # every chunk of these rounds is validation, all others training
task_id = 8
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
        if any(img.stem.endswith(e) for e in EXCLUDE):
            print(f"  skip (pure background): {rnd} {img.name}")
            continue
        if not gt.exists():
            print(f"  skip (no semantic map): {rnd} {img.name}")
            continue
        cases.append((rnd, img, gt))

missing_val = [img.name for img in SOURCES["round4"][0].glob("*.tiff") if not any(i == img for _, i, _ in cases)]
assert not missing_val, f"validation chunks without semantic map: {missing_val}"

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

    split = "val" if rnd in VAL_ROUNDS else "train"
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
