"""Check predicted (or ground-truth) chunk labels against the tissue masks.

For every chunk in CHUNK_DIR it reports:
    tissue_%            share of the chunk inside the tissue mask
    label_vox           labeled voxels in the chunk's label file
    label_vox_outside   labeled voxels that fall outside the tissue mask

Chunks with label voxels outside the tissue are candidates for false positives (bright debris
outside the tissue) or places where the low-res mask edge is inaccurate -> look at them first.

The masks come from 6_Postprocessing/tissue_mask/tissue_mask_inram.py and are at pyramid level 2
(4x downsampled), so one mask voxel covers 4x4x4 full-res voxels. Upsampling is nearest-neighbour,
so expect a few voxels "outside" along the tissue edge even for correct labels.

Run (nnunet-env or daskenv):
    python check_chunks_vs_mask.py              # uses ROUND below
    python check_chunks_vs_mask.py round2       # any round folder
    python check_chunks_vs_mask.py gt           # round1/chosen_chunks + round1/gt_chunks
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr

# ---------------- settings ----------------
ROUND = "round3"
labeling_dir = Path(r"X:\2026_10_ratmus8\3_Labeling")
mask_dir = Path(r"X:\2026_10_ratmus8\6_Postprocessing\tissue_mask\masks")
MASK_PATTERN = "{sample_id}_mask_1500_2.zarr"
CHUNK_SIZE = 256      # full-res chunk size used when the chunks were cut (zarr level 0 chunking)
MASK_FACTOR = 4       # level 0 -> level 2 downsampling
# ------------------------------------------

round_name = sys.argv[1] if len(sys.argv) > 1 else ROUND
if round_name == "gt":
    chunk_dir = labeling_dir / "round1" / "chosen_chunks"
    label_dir = labeling_dir / "round1" / "gt_chunks"
    out_csv = labeling_dir / "gt_vs_mask.csv"
else:
    chunk_dir = labeling_dir / round_name / "chunks"
    label_dir = labeling_dir / round_name / "pred_labels"
    out_csv = labeling_dir / round_name / f"{round_name}_vs_mask.csv"

# <c>_<YYYY_MM_DD_ID>_..._z<z>_y<y>_x<x>
pattern = re.compile(r"^(\d+)_(\d{4}_\d\d_\d\d_[^_]+)_.*_z(\d+)_y(\d+)_x(\d+)$")

masks = {}
def get_mask(sample_id):
    if sample_id not in masks:
        masks[sample_id] = zarr.open(str(mask_dir / MASK_PATTERN.format(sample_id=sample_id)), mode="r")[:].astype(bool)
    return masks[sample_id]

step = CHUNK_SIZE // MASK_FACTOR  # chunk size in mask voxels
rows = []
for f in sorted(chunk_dir.glob("*.tiff")):
    m = pattern.match(f.stem)
    if not m:
        print(f"skipping (name not recognised): {f.name}")
        continue
    c, sample_id, z, y, x = m.groups()
    z, y, x = int(z), int(y), int(x)

    label_path = label_dir / f"semantic map - {f.stem}.tif"
    if not label_path.exists():
        print(f"no label for {f.name}")
        continue
    label = tifffile.imread(str(label_path)) > 0

    mask = get_mask(sample_id)
    sub = mask[z * step:(z + 1) * step, y * step:(y + 1) * step, x * step:(x + 1) * step]
    up = sub.repeat(MASK_FACTOR, 0).repeat(MASK_FACTOR, 1).repeat(MASK_FACTOR, 2)
    up = up[:label.shape[0], :label.shape[1], :label.shape[2]]  # edge chunks can be smaller

    rows.append({
        "chunk": f.stem,
        "image": int(c),
        "sample_id": sample_id,
        "z": z, "y": y, "x": x,
        "tissue_%": round(100 * float(up.mean()), 1),
        "label_vox": int(label.sum()),
        "label_vox_outside": int((label & ~up).sum()),
    })

df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)

pd.set_option("display.width", 200)
print(df.drop(columns=["chunk"]).to_string(index=False))
flagged = df[df["label_vox_outside"] > 50]
print(f"\n{len(flagged)} chunk(s) with >50 labeled voxels outside the tissue mask:")
for name in flagged["chunk"]:
    print("  ", name)
print(f"\nsaved {out_csv}")
