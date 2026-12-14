"""Count labeled objects (connected components) per case in Dataset006, split into train / val.

Labeling as in ratmus7 4_Postprocessing/label_inram.py: cc3d.connected_components with
connectivity=6 (scipy.ndimage.label fallback, which is also 6-connected by default).
Objects cut by the chunk border count once per chunk they appear in.

Run in nnunet-env or daskenv:  python count_objects_d6.py [DatasetXXX_name]   (default Dataset006)
Output: nnUNet_raw/Dataset006_ratmus8NMJ/object_counts.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

try:
    import cc3d

    def label(vol):
        return cc3d.connected_components(vol, connectivity=6, return_N=True, out_dtype=np.uint32)
except ImportError:
    from scipy.ndimage import label

import sys
raw_dir = Path(__file__).resolve().parent / "nnUNet_raw" / (sys.argv[1] if len(sys.argv) > 1 else "Dataset006_ratmus8NMJ")
mapping = json.loads((raw_dir / "chunk_mapping.json").read_text())

rows = []
for case_id, info in mapping.items():
    vol = tifffile.imread(str(raw_dir / "labelsTr" / f"{case_id}.tif")) > 0
    labels, n = label(vol.astype(np.uint8))
    sizes = np.bincount(labels.ravel())[1:] if n else np.array([], dtype=int)
    rows.append({
        "case": case_id, "split": info["split"], "round": info["round"], "chunk": info["chunk"],
        "n_objects": int(n), "label_vox": int(vol.sum()),
        "obj_size_min": int(sizes.min()) if n else 0,
        "obj_size_median": float(np.median(sizes)) if n else 0,
        "obj_size_max": int(sizes.max()) if n else 0,
        "n_objects_lt10vox": int((sizes < 10).sum()),
    })

df = pd.DataFrame(rows)
df.to_csv(raw_dir / "object_counts.csv", index=False)

pd.set_option("display.width", 200)
print(df.drop(columns=["chunk"]).to_string(index=False))
print("\nper split / round:")
summary = df.groupby(["split", "round"]).agg(
    cases=("case", "count"), empty_cases=("n_objects", lambda s: int((s == 0).sum())),
    objects=("n_objects", "sum"), label_vox=("label_vox", "sum"), tiny_lt10=("n_objects_lt10vox", "sum"))
print(summary.to_string())
print("\nper split:")
print(df.groupby("split").agg(cases=("case", "count"), empty_cases=("n_objects", lambda s: int((s == 0).sum())),
                              objects=("n_objects", "sum"), label_vox=("label_vox", "sum")).to_string())
print(f"\nsaved {raw_dir / 'object_counts.csv'}")
