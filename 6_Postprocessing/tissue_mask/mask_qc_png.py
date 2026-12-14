"""QC images of the tissue masks: mask outline over the image, several slices per sample.

Per sample one PNG with 3 xy slices (25/50/75% of z) on top and mid xz / yz slices below.
Cyan = mask <threshold>_<level>; optionally orange = a second mask to compare with. Level-2 data and masks.

Run in daskenv:  python mask_qc_png.py [threshold] [compare_threshold]
Output: 6_Postprocessing/tissue_mask/qc_png/<sample>_mask_<threshold>_<level>.png  (_vs_<other> if comparing)
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr

NEW = sys.argv[1] if len(sys.argv) > 1 else "1500"
OLD = sys.argv[2] if len(sys.argv) > 2 else None   # optional mask to compare with
LEVEL = "2"
data_dir = r"X:\2026_10_ratmus8\1_Data"
mask_dir = r"X:\2026_10_ratmus8\6_Postprocessing\tissue_mask\masks"
out_dir = os.path.join(os.path.dirname(mask_dir), "qc_png")
os.makedirs(out_dir, exist_ok=True)

for p in sorted(glob.glob(os.path.join(data_dir, "*.zarr"))):
    sid = "_".join(os.path.basename(p).split("_")[:4])
    img = np.squeeze(zarr.open(os.path.join(p, LEVEL), mode="r")[:])
    new = np.asarray(zarr.open(os.path.join(mask_dir, f"{sid}_mask_{NEW}_{LEVEL}.zarr"), mode="r")[:]).astype(bool)
    old = np.asarray(zarr.open(os.path.join(mask_dir, f"{sid}_mask_{OLD}_{LEVEL}.zarr"), mode="r")[:]).astype(bool) if OLD else None
    vmax = np.percentile(img[new], 99)

    nz, ny, nx = img.shape
    views = [(f"xy z={z}", np.s_[z]) for z in (nz // 4, nz // 2, 3 * nz // 4)]
    views += [(f"xz y={ny // 2}", np.s_[:, ny // 2]), (f"yz x={nx // 2}", np.s_[:, :, nx // 2])]

    fig = plt.figure(figsize=(18, 16))
    axes = [fig.add_subplot(2, 3, i + 1) for i in range(3)] + [fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)]
    for ax, (title, sl) in zip(axes, views):
        ax.imshow(img[sl], cmap="gray", vmin=300, vmax=vmax, aspect="auto")
        if old is not None:
            ax.contour(old[sl], levels=[0.5], colors="tab:orange", linewidths=0.9)
        ax.contour(new[sl], levels=[0.5], colors="cyan", linewidths=0.9)
        ax.set_title(title)
        ax.axis("off")
    title = f"{sid} (level {LEVEL}): cyan = threshold {NEW} ({int(new.sum()):,} vox, {100 * new.mean():.1f}% of volume)"
    if old is not None:
        title += f", orange = threshold {OLD} ({int(old.sum()):,} vox)"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    out = os.path.join(out_dir, f"{sid}_mask_{NEW}_{LEVEL}" + (f"_vs_{OLD}" if OLD else "") + ".png")
    fig.savefig(out, dpi=80)
    plt.close(fig)
    print("saved", out)
