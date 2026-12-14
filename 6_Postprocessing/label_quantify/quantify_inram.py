"""Per-object properties of the labeled NMJs (in RAM): centroid, area, bbox, intensity max / mean.

Copied from ratmus7 4_Postprocessing/quantify_inram.py; only paths changed (relative to this script) and the
image <-> label matching is by sample id instead of a hand-written order list:
  in : 1_Data/<sample>_*.zarr (level 0) + 6_Postprocessing/label_quantify/labels_labeled/<sample>_labels_labeled.zarr
  out: 6_Postprocessing/label_quantify/label_props/<sample>_label_props.csv   (read by coord_system.py, step 3)
Run after label_inram_all.py:  python quantify_inram.py [sample_id ...]
"""
import numpy as np, pandas as pd
import dask.array as da
import os
import sys
from pathlib import Path

from skimage.measure import regionprops_table


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[2]         # X:\2026_10_ratmus8 (or wherever it is copied)
    DATA_FOLDER = ROOT / "1_Data"
    LABEL_FOLDER = Path(__file__).resolve().parent / "labels_labeled"
    OUT_FOLDER = Path(__file__).resolve().parent / "label_props"
    OUT_FOLDER.mkdir(exist_ok=True)

    ims = {"_".join(p.name.split("_")[:4]): p / "0" for p in sorted(DATA_FOLDER.glob("*.zarr"))}
    names = sys.argv[1:] or sorted(p.name[:-len("_labels_labeled.zarr")] for p in LABEL_FOLDER.glob("*_labels_labeled.zarr"))

    for name in names:

        img = da.from_zarr(str(ims[name])).squeeze()
        seglab = da.from_zarr(str(LABEL_FOLDER / f"{name}_labels_labeled.zarr"))
        print(name, img.shape, seglab.shape)

        props = regionprops_table(
            seglab.compute(), intensity_image = img.compute(),
            properties=('centroid', 'area', 'bbox', 'intensity_max', 'intensity_mean'),
        )

        dfi = pd.DataFrame(props)

        dfi.to_csv(OUT_FOLDER / f"{name}_label_props.csv", index = False)
        print("Done with ", name)
