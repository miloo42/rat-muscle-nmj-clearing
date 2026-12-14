"""Tissue mask at pyramid level 2 vs the level-3 mask upsampled 2x.

For every sample:
  1. QC of the existing level-3 mask (fraction of volume, number of pieces before 'keep largest')
  2. build a fresh level-2 mask with the SAME algorithm (tissue_mask_inram.clean_mask) and the
     radii scaled to level-2 voxels (x2), so the structuring elements have the same physical size
  3. upsample the level-3 mask 2x (nearest neighbour) to the level-2 grid and compare:
        dice, voxels only in one of the two, and how far (level-2 voxels) the disagreeing voxels are
        from the fresh mask's surface
  4. save the level-2 mask (<sample>_mask_900_2.zarr) and a QC png with three orthogonal slices

Level 3 = 8x, level 2 = 4x downsampled from full resolution.
Run in daskenv:  python compare_mask_scales.py [sample_id ...]
Output: 6_Postprocessing/tissue_mask/masks/ (masks), tissue_mask/ (mask_scale_comparison.csv, qc_png/)
"""
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tissue_mask_inram import clean_mask, load_volume, write_mask  # identical algorithm as the level-3 masks

# ---------------- settings ----------------
data_dir = Path(r"X:\2026_10_ratmus8\1_Data")
mask_dir = Path(r"X:\2026_10_ratmus8\6_Postprocessing\tissue_mask\masks")
THRESHOLD = 900                 # same intensity threshold as level 3
L3 = dict(closing=4, opening=4)  # level-3 settings (tissue_mask_inram.py)
SCALE = 2                        # level 3 -> level 2
L2 = dict(closing=L3["closing"] * SCALE, opening=L3["opening"] * SCALE)
METHOD = "iter"
# ------------------------------------------


def sample_id_of(path):
    return "_".join(path.stem.split("_")[:4])


def qc_png(img, m_up, m_new, sid, out):
    """Mid slices in z (xy plane), y and x, with both mask outlines."""
    zc, yc, xc = [s // 2 for s in img.shape]
    views = [("xy, z=%d" % zc, np.s_[zc, :, :]), ("xz, y=%d" % yc, np.s_[:, yc, :]), ("yz, x=%d" % xc, np.s_[:, :, xc])]
    fig, axs = plt.subplots(1, 3, figsize=(18, 7), gridspec_kw=dict(width_ratios=[1, 1.5, 1.5]))
    for ax, (title, sl) in zip(axs, views):
        im = img[sl].astype(np.float32)
        ax.imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.5), aspect="auto")
        ax.contour(m_up[sl], levels=[0.5], colors="tab:orange", linewidths=0.8)
        ax.contour(m_new[sl], levels=[0.5], colors="tab:cyan", linewidths=0.8)
        ax.set_title(title); ax.axis("off")
    fig.suptitle(f"{sid}: orange = level-3 mask upsampled, cyan = level-2 mask")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    (mask_dir.parent / "qc_png").mkdir(exist_ok=True)
    rows = []
    for zpath in sorted(data_dir.glob("*.zarr")):
        sid = sample_id_of(zpath)
        if only and sid not in only:
            continue
        t0 = time.time()

        # existing level-3 mask, and how fragmented the raw threshold is at level 3
        m3 = np.asarray(zarr.open(str(mask_dir / f"{sid}_mask_{THRESHOLD}_3.zarr"), mode="r")[:]).astype(bool)

        # fresh level-2 mask
        img2, src_chunks = load_volume(str(zpath), "2")
        thr = img2 > THRESHOLD
        n_pieces = ndi.label(thr)[1]
        m2 = clean_mask(thr, L2["closing"], L2["opening"], 0, True, True, METHOD)
        del thr
        t_build = time.time() - t0
        write_mask(m2, str(mask_dir / f"{sid}_mask_{THRESHOLD}_2.zarr"), src_chunks)

        # level-3 mask -> level-2 grid
        up = m3.repeat(SCALE, 0).repeat(SCALE, 1).repeat(SCALE, 2)
        pad = [(0, max(0, s - u)) for s, u in zip(m2.shape, up.shape)]
        up = np.pad(up, pad)[: m2.shape[0], : m2.shape[1], : m2.shape[2]]

        only_up = up & ~m2          # in the upsampled mask, not in the fresh one (outside fresh surface)
        only_new = m2 & ~up         # in the fresh mask, missed by the upsampled one (inside fresh surface)
        # distance of each disagreeing voxel to the fresh mask surface, in level-2 voxels
        d_out = ndi.distance_transform_edt(~m2)[only_up] if only_up.any() else np.zeros(1)
        d_in = ndi.distance_transform_edt(m2)[only_new] if only_new.any() else np.zeros(1)
        d = np.concatenate([d_out, d_in])

        rows.append({
            "sample_id": sid, "l2_shape": "x".join(map(str, m2.shape)),
            "l3_vox_as_l2": int(up.sum()), "l2_vox": int(m2.sum()),
            "volume_diff_%": round(100 * (int(m2.sum()) - int(up.sum())) / up.sum(), 2),
            "dice": round(2 * int((up & m2).sum()) / (int(up.sum()) + int(m2.sum())), 4),
            "only_l3_up_%": round(100 * only_up.sum() / up.sum(), 2),
            "only_l2_%": round(100 * only_new.sum() / m2.sum(), 2),
            "disagree_dist_median": float(np.median(d)), "disagree_dist_p95": float(np.percentile(d, 95)),
            "disagree_dist_max": float(d.max()),
            "l2_threshold_pieces": int(n_pieces),
            "l2_build_s": round(t_build, 1),
        })
        qc_png(img2, up, m2, sid, mask_dir.parent / "qc_png" / f"{sid}_mask_l3up_vs_l2.png")
        print(rows[-1], f"({time.time() - t0:.0f} s)", flush=True)
        del img2, m2, m3, up, only_up, only_new

    df = pd.DataFrame(rows)
    out = mask_dir.parent / "mask_scale_comparison.csv"
    if out.exists() and only:
        old = pd.read_csv(out)
        df = pd.concat([old[~old.sample_id.isin(df.sample_id)], df])
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
