"""Full-volume nnU-Net inference on an OME-Zarr (level 0), skipping blocks outside the tissue mask.

Based on ratmus7 3b_Segmentation_inference/inferencedaskmapmus.py (dask, one GPU worker, 384^3 blocks + 64 halo),
with these changes:
  * each dask task reads its own block + halo directly from the zarr (map_blocks over an empty template)
    instead of rechunk + map_overlap. With map_overlap, dask itself loaded input chunks far ahead of the GPU
    (12 GB after 2 blocks, swapping); now memory stays at about one block.
  * model: Dataset006 fine-tuned model (best on the held-out chunks, see 4_nnUNet/evaluation)
  * blocks whose core (+ MASK_MARGIN) has no tissue in the level-2 tissue mask are not predicted
    (returned as zeros). This skips ~60% of each volume and the bright debris outside the tissue.
  * output uint8 (0/1) instead of int16
  * a skip map / timing report is printed before starting

Benchmark (RTX 2000 Ada, 2026-12-11, mirroring off, step 0.5), seconds of GPU time per Gvoxel of output:
  core 256 + halo 64: ~1070 | core 384 + halo 64: ~700 | core 512: ~650 | core 640: ~600
  Reading a block from zarr takes <2 s, so inference is GPU-bound. With the mask, core 384 needs the least
  GPU time overall (bigger blocks are slightly faster per voxel, but fewer of them can be skipped).
Test-time mirroring off: validation Dice 0.881 vs 0.885 with mirroring, at 1/8 of the GPU time.
Sliding-window step 0.75 instead of 0.5 (2026-12-11): 512^3 blocks around 4 labelled validation chunks,
  scored on the labelled centre: Dice 0.938/0.937/0.728/0.939 vs 0.933/0.933/0.736/0.935 at step 0.5, same or
  more objects found, 16 s vs 40 s per block. (Benchmark numbers above are for step 0.5.)

Run in nnunet-env:  python infer_zarr.py <path to .zarr> [--no-mask] [--crop zblock0:zblock1,yb0:yb1,xb0:xb1] [--dry-run]
  --crop     only process this range of 384^3 blocks (test run, writes <sample_id>_labels_crop.zarr)
  --dry-run  only print the block count and time estimate
Output: 5_Inference/out_labels/<sample_id>_labels.zarr  (uint8, same shape as level 0, squeezed to z,y,x)
"""
import gc
import os
import sys
import time
from pathlib import Path

os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'

import dask.array as da
import numpy as np
import torch
import zarr
from dask.distributed import LocalCluster, get_worker
from scipy import ndimage as ndi

# ---------------- settings ----------------
MODEL_DIR = r"X:\2026_10_ratmus8\4_nnUNet\nnUNet_results\Dataset006_ratmus8NMJ\nnUNetTrainer_100epochs_os66__nnUNetResEncUNetMPlans__3d_fullres"
FOLDS = (0,)
CHECKPOINT = "checkpoint_final.pth"
MASK_DIR = Path(r"X:\2026_10_ratmus8\6_Postprocessing\tissue_mask\masks")
MASK_PATTERN = "{sid}_mask_1500_2.zarr"   # level 2, threshold 1500 (900 included scattered-light haze)
MASK_FACTOR = 4           # level-2 mask -> full resolution
MASK_MARGIN = 64          # full-res voxels: a block is predicted if tissue is within this distance of its core
OUT_DIR = Path(r"X:\2026_10_ratmus8\5_Inference\out_labels")
# GPU memory peak per block (torch, measured): core 256 -> 3.1 GB, 384 -> 2.8 GB, 512 -> 4.6 GB, 640 -> 7.7 GB.
# Keep CORE <= 384 on an 8 GB card (CUDA context needs ~0.5-1 GB on top). SEC_PER_GVOX is for the RTX 2000 Ada
# (16 GB); re-measure on another GPU with a --crop test run and update it for correct estimates.
CORE = 384                # output block edge (dask chunk)
HALO = 64                 # overlap on each side -> 512^3 blocks go to nnU-Net
TILE_STEP = 0.75          # nnU-Net sliding-window step (0.5 = nnU-Net default): 2.5x faster, same accuracy (see header)
MIRRORING = False
SEC_PER_GVOX = 285        # measured: 16 s per 384^3 block (+64 halo) at step 0.75 on the RTX 2000 Ada
# ------------------------------------------


def sample_id_of(path):
    return "_".join(Path(path).stem.split("_")[:4])


def block_skip_map(sid, shape, chunks):
    """Boolean array over the dask block grid: True = block must be predicted."""
    m = np.asarray(zarr.open(str(MASK_DIR / MASK_PATTERN.format(sid=sid)), mode="r")[:]).astype(bool)
    r = MASK_MARGIN // MASK_FACTOR
    if r:
        m = ndi.binary_dilation(m, iterations=r)
    need = np.zeros([len(c) for c in chunks], bool)
    edges = [np.concatenate([[0], np.cumsum(c)]) for c in chunks]
    for i in range(need.shape[0]):
        z0, z1 = edges[0][i] // MASK_FACTOR, -(-edges[0][i + 1] // MASK_FACTOR)
        for j in range(need.shape[1]):
            y0, y1 = edges[1][j] // MASK_FACTOR, -(-edges[1][j + 1] // MASK_FACTOR)
            for k in range(need.shape[2]):
                x0, x1 = edges[2][k] // MASK_FACTOR, -(-edges[2][k + 1] // MASK_FACTOR)
                need[i, j, k] = m[z0:z1, y0:y1, x0:x1].any()
    return need


def _get_predictor():
    w = get_worker()
    p = getattr(w, "_nnunet_predictor", None)
    if p is None:  # once per worker
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        p = nnUNetPredictor(tile_step_size=TILE_STEP, use_gaussian=True, use_mirroring=MIRRORING,
                            perform_everything_on_device=True, device=torch.device('cuda', 0),
                            verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(MODEL_DIR, use_folds=FOLDS, checkpoint_name=CHECKPOINT)
        w._nnunet_predictor = p
    return p


def _get_source(src):
    w = get_worker()
    cache = getattr(w, "_src_arrays", None)
    if cache is None:
        cache = w._src_arrays = {}
    if src not in cache:
        cache[src] = zarr.open(os.path.join(src, "0"), mode="r")
    return cache[src]


def predict_block(template, src=None, full_shape=None, origin=(0, 0, 0), need=None, block_info=None):
    """Each task reads its own core + halo straight from the zarr (dask holds no input data)."""
    loc = tuple(block_info[0]["chunk-location"])
    if need is not None and not need[loc]:
        return np.zeros(template.shape, dtype=np.uint8)  # no tissue near this block
    t = time.time()
    core = [(o + a, o + b) for o, (a, b) in zip(origin, block_info[0]["array-location"])]  # full-volume coords
    lo = [max(0, a - HALO) for a, _ in core]
    hi = [min(n, b + HALO) for (_, b), n in zip(core, full_shape)]
    x = np.asarray(_get_source(src)[(0, 0) + tuple(slice(l, h) for l, h in zip(lo, hi))], dtype=np.float32)
    # zero padding where the halo leaves the volume (same as ratmus7 map_overlap boundary=0)
    pad = [(HALO - (a - l), HALO - (h - b)) for (a, b), l, h in zip(core, lo, hi)]
    x = np.pad(x, pad)
    seg = _get_predictor().predict_single_npy_array(x[None], {'spacing': (1, 1, 1)}, None, None, False)
    seg = seg[tuple(slice(HALO, HALO + (b - a)) for a, b in core)].astype(np.uint8)
    print(f"block {loc}: {time.time() - t:.0f} s, fg {int(seg.sum())}", flush=True)
    del x
    gc.collect()
    torch.cuda.empty_cache()
    return seg


if __name__ == "__main__":
    zarr_path = sys.argv[1]
    use_mask = "--no-mask" not in sys.argv
    sid = sample_id_of(zarr_path)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{sid}_labels.zarr"

    full_shape = tuple(zarr.open(os.path.join(zarr_path, "0"), mode="r").shape[2:])
    # 'data' is only an empty template defining the 384^3 output blocks; the voxels are read inside each task
    data = da.zeros(full_shape, chunks=(CORE,) * 3, dtype=np.uint8)
    need = block_skip_map(sid, data.shape, data.chunks) if use_mask else None
    origin = (0, 0, 0)
    if "--crop" in sys.argv:
        rng = [tuple(int(v) for v in r.split(":")) for r in sys.argv[sys.argv.index("--crop") + 1].split(",")]
        data = data[tuple(slice(a * CORE, b * CORE) for a, b in rng)]
        need = need[tuple(slice(a, b) for a, b in rng)] if need is not None else None
        origin = tuple(a * CORE for a, _ in rng)
        out_path = OUT_DIR / f"{sid}_labels_crop.zarr"
    n_blocks = int(np.prod(data.numblocks))
    n_pred = int(need.sum()) if use_mask else n_blocks
    gvox = data.size / 1e9 * n_pred / n_blocks
    print(f"{sid}: {data.shape} = {data.size / 1e9:.1f} Gvox, {n_blocks} blocks of {CORE}^3, "
          f"predicting {n_pred} ({100 * n_pred / n_blocks:.0f}%) -> estimated {gvox * SEC_PER_GVOX / 3600:.1f} h")
    if "--dry-run" in sys.argv:
        sys.exit(0)

    # same dask set-up as ratmus7: one process, one thread -> one block on the GPU at a time.
    # memory_limit=0: the worker must not pause/spill while nnU-Net holds memory (ratmus7 note: it would hang)
    cluster = LocalCluster(n_workers=1, threads_per_worker=1, processes=True, memory_limit=0,
                           dashboard_address=":1415")
    client = cluster.get_client()
    print("dashboard:", client.dashboard_link)

    labels = da.map_blocks(predict_block, data, dtype=np.uint8, meta=np.array((), dtype=np.uint8),
                           src=zarr_path, full_shape=full_shape, origin=origin, need=need)
    t0 = time.time()
    labels.to_zarr(str(out_path), overwrite=True)
    print(f"done -> {out_path} ({(time.time() - t0) / 3600:.2f} h)")
    client.close(); cluster.close()
