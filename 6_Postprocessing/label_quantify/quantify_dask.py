"""Out-of-core per-object properties (runs on a 32 GB machine; any volume size).

Same columns as quantify_inram.py (skimage regionprops_table: centroid, area, bbox, intensity_max,
intensity_mean) plus 'label'. Replaces ratmus7 quantify.py, which used dask_image.ndmeasure without an
`index` (-> one value for all objects together) and scales with (#labels x volume).

How: each dask task takes one 384^3 block of the labeled volume (+ the same block of the level-0 image),
and computes per label: voxel count, sum of z/y/x, min/max of z/y/x, intensity sum/max. Objects cut by
block borders appear in several blocks; the partial tables are combined per label at the end
(sum / min / max), which gives exactly the whole-object values:
  centroid = coordinate sum / count, intensity_mean = intensity sum / count, bbox = min, max + 1.

  in : 6_Postprocessing/label_quantify/labels_labeled/<sample>_labels_labeled.zarr  (label_dask.py or
       label_inram_all.py) + 1_Data/<sample>_*.zarr level 0
  out: 6_Postprocessing/label_quantify/label_props/<sample>_label_props.csv   (read by coord_system.py)
Run in daskenv:  python quantify_dask.py [sample_id ...]      dashboard: http://localhost:1416
"""
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from dask.distributed import Client, LocalCluster, as_completed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_FOLDER = ROOT / "1_Data"
LABEL_FOLDER = HERE / "labels_labeled"
OUT_FOLDER = HERE / "label_props"

BLOCK = 384          # = chunk size of the labeled zarr; ~0.5 GB per task
N_WORKERS = 4
MEMORY_LIMIT = "4GB"

COLUMNS = ["label", "centroid-0", "centroid-1", "centroid-2", "area",
           "bbox-0", "bbox-1", "bbox-2", "bbox-3", "bbox-4", "bbox-5", "intensity_max", "intensity_mean"]


def block_stats(lab_path, img_path, start, stop, origin=(0, 0, 0)):
    """Partial stats of every label in labels[start:stop]. origin = offset of the label array in the image."""
    sl = tuple(slice(a, b) for a, b in zip(start, stop))
    lab = zarr.open(str(lab_path), mode="r")[sl]
    fg = lab > 0
    if not fg.any():
        return None
    img_sl = (0, 0) + tuple(slice(o + a, o + b) for o, a, b in zip(origin, start, stop))
    img = zarr.open(str(img_path), mode="r")[img_sl]
    z, y, x = np.nonzero(fg)
    df = pd.DataFrame({"label": lab[fg], "z": z + start[0], "y": y + start[1], "x": x + start[2],
                       "v": img[fg].astype(np.int64)})
    g = df.groupby("label")
    return pd.DataFrame({
        "n": g.size(),
        "sz": g.z.sum(), "sy": g.y.sum(), "sx": g.x.sum(),
        "z0": g.z.min(), "y0": g.y.min(), "x0": g.x.min(),
        "z1": g.z.max(), "y1": g.y.max(), "x1": g.x.max(),
        "vsum": g.v.sum(), "vmax": g.v.max(),
    })


def combine(parts):
    """Merge the per-block partial tables into one row per label (regionprops_table columns)."""
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    g = pd.concat(parts).groupby(level=0)
    t = g.agg({"n": "sum", "sz": "sum", "sy": "sum", "sx": "sum", "z0": "min", "y0": "min", "x0": "min",
               "z1": "max", "y1": "max", "x1": "max", "vsum": "sum", "vmax": "max"})
    return pd.DataFrame({
        "label": t.index.astype(np.int64),
        "centroid-0": t.sz / t.n, "centroid-1": t.sy / t.n, "centroid-2": t.sx / t.n,
        "area": t.n,
        "bbox-0": t.z0, "bbox-1": t.y0, "bbox-2": t.x0, "bbox-3": t.z1 + 1, "bbox-4": t.y1 + 1, "bbox-5": t.x1 + 1,
        "intensity_max": t.vmax, "intensity_mean": t.vsum / t.n,
    }).reset_index(drop=True)[COLUMNS]


def quantify(client, lab_path, img_path, origin=(0, 0, 0)):
    shape = zarr.open(str(lab_path), mode="r").shape
    blocks = []
    for idx in product(*[range(0, s, BLOCK) for s in shape]):
        blocks.append((idx, tuple(min(a + BLOCK, s) for a, s in zip(idx, shape))))
    futures = client.map(block_stats, [lab_path] * len(blocks), [img_path] * len(blocks),
                         [b[0] for b in blocks], [b[1] for b in blocks], [origin] * len(blocks), pure=False)
    parts = []
    for i, fut in enumerate(as_completed(futures), 1):
        r = fut.result()
        if r is not None:
            parts.append(r)
        fut.release()
        if i % 200 == 0:
            print(f"  {i}/{len(blocks)} blocks", flush=True)
    return combine(parts)


if __name__ == "__main__":
    OUT_FOLDER.mkdir(exist_ok=True)
    ims = {"_".join(p.name.split("_")[:4]): p / "0" for p in sorted(DATA_FOLDER.glob("*.zarr"))}
    names = sys.argv[1:] or sorted(p.name[:-len("_labels_labeled.zarr")] for p in LABEL_FOLDER.glob("*_labels_labeled.zarr"))

    cluster = LocalCluster(n_workers=N_WORKERS, threads_per_worker=1, processes=True,
                           memory_limit=MEMORY_LIMIT, dashboard_address=":1416",
                           local_directory=str(HERE / "dask_temp"))
    client = Client(cluster)
    print(client.dashboard_link)

    for name in names:
        t0 = time.time()
        props = quantify(client, LABEL_FOLDER / f"{name}_labels_labeled.zarr", ims[name])
        props.to_csv(OUT_FOLDER / f"{name}_label_props.csv", index=False)
        print(f"{name}: {len(props)} objects -> {OUT_FOLDER / (name + '_label_props.csv')} "
              f"({time.time() - t0:.0f} s)", flush=True)

    client.close()
    cluster.close()
