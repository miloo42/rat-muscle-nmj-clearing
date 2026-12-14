"""In-RAM connected-components labeling.
Needs at least 3.5x image size (unit16) in ram

Uses cc3d if available (faster, lighter), falls back to scipy.ndimage.

Copied from ratmus7 4_Postprocessing/label_inram_all.py; only paths changed (relative to this script,
so it runs on any machine with the ratmus8 folder layout):
  in : 5_Inference/out_labels/<sample>_labels.zarr          (semantic 0/1 from infer_zarr.py)
  out: 6_Postprocessing/label_quantify/labels_labeled/<sample>_labels_labeled.zarr
Run:  python label_inram_all.py [sample_id ...]   (default: all samples in out_labels)
"""
import os
import sys
import numpy as np
import dask.array as da
import time
import zarr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]         # X:\2026_10_ratmus8 (or wherever it is copied)
in_folder = ROOT / "5_Inference" / "out_labels"
out_folder = Path(__file__).resolve().parent / "labels_labeled"
out_folder.mkdir(exist_ok=True)

names = sys.argv[1:] or sorted(p.name[:-len("_labels.zarr")] for p in in_folder.glob("*_labels.zarr"))

for name in names:
    IN_PATH = str(in_folder / f"{name}_labels.zarr")
    OUT_PATH = str(out_folder / f"{name}_labels_labeled.zarr")
    now = time.time()
    # 1. Load the whole volume into RAM.
    vol = da.from_zarr(IN_PATH).compute()
    print(f"{name}: loaded {vol.shape} {vol.dtype}  ({vol.nbytes/1e9:.1f} GB)")

    # 2. Label. cc3d is faster and lighter; scipy is the fallback.
    try:
        import cc3d
        labels,n = cc3d.connected_components(vol, connectivity=6, return_N=True, out_dtype=np.uint32)

    except ImportError:
        from scipy.ndimage import label
        labels, n = label(vol)                                        # 6-connectivity

    print(f"found {n} labels, output {labels.dtype} ({labels.nbytes/1e9:.1f} GB)")
    print(f'took {time.time()-now:.0f} s')
    # 3. Write

    # ratmus7 always cast to uint16; keep uint32 if there are more labels than uint16 can hold
    labels = labels.astype('uint16' if n < 2**16 else 'uint32', copy=False)
    z = zarr.create_array(
        store=OUT_PATH,
        shape=labels.shape,
        dtype=labels.dtype,
        overwrite = True,
        chunks=(512, 512, 512),
        # compressors=[ZstdCodec(level=1)] # in theory more efficient, not faster with s029 disks
    )
    z[:] = labels
    print("done ->", OUT_PATH)
    print(f'took {time.time()-now:.0f} s')
    del vol, labels
