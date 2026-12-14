"""Out-of-core connected-components labeling with dask (runs on a 32 GB machine; any volume size).

Same approach as ratmus7 4_Postprocessing/label_dask_v2.py (dask_image.ndmeasure.label: scipy label per
chunk, then labels touching across chunk faces are merged, consecutive ids). Result = label_inram_all.py
(6-connectivity, same objects; the label NUMBERS differ, both are 1..n).
Changes vs label_dask_v2:
  * ratmus8 paths (relative to this script), loops over samples
  * no rechunk-to-disk copy: the predictions are already written in 384^3 cubes (aligned, small graph)
  * output chunks 384^3 (aligned with the input, so each output chunk is written by exactly one task)

  in : 5_Inference/out_labels/<sample>_labels.zarr
  out: 6_Postprocessing/label_quantify/labels_labeled/<sample>_labels_labeled.zarr   (int32)
Run in daskenv:  python label_dask.py [sample_id ...]      dashboard: http://localhost:1416
"""
import sys
import time
from pathlib import Path

import dask
import dask.array as da
import dask_image.ndmeasure as ndm
from dask.distributed import Client, LocalCluster

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                  # X:\2026_10_ratmus8 (or wherever it is copied)
IN_FOLDER = ROOT / "5_Inference" / "out_labels"
OUT_FOLDER = HERE / "labels_labeled"

# scipy.ndimage.label holds the GIL -> processes, not threads. ~1 GB per task with 384^3 chunks.
N_WORKERS = 4
MEMORY_LIMIT = "4GB"   # per worker; 4 x 4 GB fits next to other work on a 32 GB machine


def label_volume(in_path, out_path):
    """Label the binary zarr at in_path, write int32 labels to out_path. Returns the number of labels."""
    segm = da.from_zarr(str(in_path))
    seglab, n_labels = ndm.label(segm)                  # default structure = 6-connectivity
    # write and count in ONE pass (computing them separately would run the whole graph twice)
    store = seglab.to_zarr(str(out_path), overwrite=True, compute=False)
    _, n = dask.compute(store, n_labels)
    return int(n)


if __name__ == "__main__":
    OUT_FOLDER.mkdir(exist_ok=True)
    names = sys.argv[1:] or sorted(p.name[:-len("_labels.zarr")] for p in IN_FOLDER.glob("*_labels.zarr"))

    cluster = LocalCluster(n_workers=N_WORKERS, threads_per_worker=1, processes=True,
                           memory_limit=MEMORY_LIMIT, dashboard_address=":1416",
                           local_directory=str(HERE / "dask_temp"))
    client = Client(cluster)
    print(client.dashboard_link)

    for name in names:
        t0 = time.time()
        in_path = IN_FOLDER / f"{name}_labels.zarr"
        out_path = OUT_FOLDER / f"{name}_labels_labeled.zarr"
        print(f"{name}: {da.from_zarr(str(in_path)).shape} ...", flush=True)
        n = label_volume(in_path, out_path)
        print(f"{name}: {n} labels -> {out_path} ({time.time() - t0:.0f} s)", flush=True)

    client.close()
    cluster.close()
