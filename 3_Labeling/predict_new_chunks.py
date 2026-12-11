"""Pick new random chunks (above background) and pre-label them with the trained nnU-Net model.

Output (one folder per labeling round):
    3_Labeling/round2/chunks/       <c>_<image>_r2random_z.._y.._x...tiff   (same format as round1/chosen_chunks)
    3_Labeling/round2/pred_labels/  semantic map - <chunk name>.tif          (same format as gt_chunks)

Correct the predictions in napari and save them in round<N>/round<N>_gt_chunks; add the round
to SOURCES in 4_nnUNet/prepare_ratmus8_d6.py (or a copy with a new task_id) and rebuild the dataset.

Run in nnunet-env:  python predict_new_chunks.py
"""
import os
import re
from pathlib import Path

import dask.array as da
import numpy as np
import tifffile
import torch

os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

# ---------------- settings ----------------
# round2: chunk_tag="r2random", threshold 1000,  seed 2
# round3: chunk_tag="r3bright", threshold 10000, seed 3  (chunks with bright signal)
# round4: chunk_tag="r4bright", threshold 10000, seed 4  (more bright chunks)
round_name = "round4"
chunk_tag = "r4bright"         # goes in the file name, like 'chosen' / 'random' in round 1
n_new_per_image = 2            # new random chunks per image
background_threshold = 10000   # chunk max must be above this
max_tries = 500
seed = 4                       # use a new seed every round

project = Path(r"X:\2026_10_ratmus8")
labeling_dir = project / "3_Labeling"
model_dir = project / r"4_nnUNet\nnUNet_results\Dataset005_ratmus8NMJ\nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__3d_fullres"

filepaths = [
    r"X:\2026_10_ratmus8\1_Data\2026_09_24_20B_full_630_700_MFS2_2x2_A_50ms_manual_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_09_29_17L_full_630_700_MFS2_2x2_A_50ms_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_09_29_23B_full_630_700_MFS2_2x2_A_50ms_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_10_08_22B_full_630_700_MFS2_2x2_A_50ms_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_10_09_16B_full_630_700_MFS2_2x2_A_50ms_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_10_09_21L_full_630_700_MFS2_2x2_A_50ms_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_10_13_20L_full_630_700_MFS2_2x2_A_50ms_fused.zarr",
    r"X:\2026_10_ratmus8\1_Data\2026_10_14_17B_full_630_700_MFS2_2x2_A_50ms_1_fused.zarr",
]
# ------------------------------------------

out_chunks = labeling_dir / round_name / "chunks"
out_labels = labeling_dir / round_name / "pred_labels"
out_chunks.mkdir(parents=True, exist_ok=True)
out_labels.mkdir(parents=True, exist_ok=True)

# Chunks already used (any earlier round, or already written in this round) -> never pick them again
used = set()
pattern = re.compile(r"^(\d+)_.*_z(\d+)_y(\d+)_x(\d+)$")
for folder in [labeling_dir / "round1" / "chosen_chunks", *labeling_dir.glob("round*/chunks")]:
    for f in folder.glob("*.tiff"):
        m = pattern.match(f.stem)
        if m:
            used.add(tuple(int(v) for v in m.groups()))
print(f"{len(used)} chunks already used, will be skipped")

predictor = nnUNetPredictor(
    tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
    perform_everything_on_device=True, device=torch.device('cuda', 0),
    verbose=False, verbose_preprocessing=False, allow_tqdm=False,
)
predictor.initialize_from_trained_model_folder(str(model_dir), use_folds='all', checkpoint_name='checkpoint_final.pth')

rng = np.random.default_rng(seed)

for c, filepath in enumerate(filepaths):
    data = da.from_zarr(os.path.join(filepath, '0'))
    n_blocks = data.numblocks[2:]  # chunks along z, y, x
    image_name = os.path.basename(filepath).replace('.zarr', '')

    found = 0
    for _ in range(max_tries):
        if found == n_new_per_image:
            break
        coord = tuple(int(rng.integers(n)) for n in n_blocks)
        if (c, *coord) in used:
            continue
        chunk = np.squeeze(data.blocks[(0, 0) + coord].compute())
        if chunk.max() <= background_threshold:
            continue
        used.add((c, *coord))
        found += 1

        name = f"{c}_{image_name}_{chunk_tag}_z{coord[0]}_y{coord[1]}_x{coord[2]}"
        tifffile.imwrite(out_chunks / f"{name}.tiff", chunk)

        seg = predictor.predict_single_npy_array(chunk[None].astype(np.float32), {'spacing': (1, 1, 1)}, None, None, False)
        seg = seg.astype(np.uint32)
        tifffile.imwrite(out_labels / f"semantic map - {name}.tif", seg, compression='zlib')

        print(f"  {name}: max={chunk.max()}, predicted voxels={int((seg > 0).sum())}")
        torch.cuda.empty_cache()

    if found < n_new_per_image:
        print(f"image {c}: only found {found} chunks above {background_threshold} in {max_tries} tries")

print("done")
