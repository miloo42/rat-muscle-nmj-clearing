r"""Tissue coordinate system for ratmus8 -- same analysis as ratmus7 4_Postprocessing, in one script.

Steps (algorithms copied unchanged from ratmus7):
  1. mask_volumes.py       -> mask_volumes.csv               voxel count per tissue mask
  2. tube_coords.py        -> tube_coords/<sample>_*         main axis of each mask:
        s = arc length along the axis, r = radial distance from the axis
        skeletonize -> skan graph -> longest geodesic path (= main axis, no spurs) -> cKDTree
  3. label_props_coords.py -> label_props_coords/<sample>_label_props_coords.csv
        projects object centroids (full res) onto the axis; adds s_longitudinal, r_radial.
        Only runs for samples that have label_props/<sample>_label_props.csv (from the
        object quantification, i.e. after full-volume inference). Otherwise skipped.

The masks are at pyramid level 2 (4x downsampled; ratmus7 used level 3), so steps 1-2 are in level-2
voxels; step 3 converts back to full-res voxels (DS = 4).

Folder layout (relative to this script, so it works on any machine / drive letter):
  6_Postprocessing/
      tissue_mask/masks/<sample>_mask_1500_2.zarr
      label_quantify/label_props/<sample>_label_props.csv   (optional, columns centroid-0/1/2;
                                                             from quantify_inram.py or quantify_dask.py)
      tube_coordinates/
          coord_system.py              <- this script
          outputs: mask_volumes.csv, tube_coords/, label_props_coords/

Run:
  python coord_system.py                 # root = 6_Postprocessing (parent of this script's folder)
  python coord_system.py D:\some\6_Postprocessing

Requirements (Python >= 3.11): numpy scipy scikit-image skan zarr>=3 tifffile pandas
  e.g.  conda create -n coordenv -c conda-forge python=3.12 numpy scipy scikit-image skan "zarr>=3" tifffile pandas
  (tested here with skan 0.13.1, scikit-image 0.26.0, zarr 3.2.1; the masks are zarr v3 stores)
RAM: up to ~15 GB per sample at level 2 (~1 Gvoxel grid, ~110M mask voxels; skeletonize takes minutes).
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr
from scipy import ndimage
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
from skan import Skeleton
from skimage.morphology import skeletonize

# ---------------- settings ----------------
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent   # 6_Postprocessing
OUT = ROOT / "tube_coordinates"
MASK_DIR = ROOT / "tissue_mask" / "masks"
LABEL_PROPS_DIR = ROOT / "label_quantify" / "label_props"
TUBE_DIR = OUT / "tube_coords"
COORDS_DIR = OUT / "label_props_coords"
MASK_REGEX = r"^(\d{4}_\d\d_\d\d_[^_]+)_mask_1500_2\.zarr$"   # -> sample id; threshold-1500 level-2 masks only
SPACING = (1.0, 1.0, 1.0)   # mask voxel spacing (level-2 voxels)
DS = 4.0                    # mask downsample factor vs full-res centroids (level 2 = 4x)
SKIP_EXISTING = True        # skip a sample in step 2 if its centerline csv already exists
# ------------------------------------------


# ======================= from ratmus7 tube_coords.py =======================
def main_axis(skel):
    """Single ordered branch-free centerline: the skeleton graph diameter."""
    S = Skeleton(skel)
    G, coords = S.graph, S.coordinates

    # work within the largest connected component (ignores detached spurs)
    _, labels = csgraph.connected_components(G, directed=False)
    main_lbl = np.argmax(np.bincount(labels))
    start = np.where(labels == main_lbl)[0][0]

    # two-sweep diameter: farthest node from start, then farthest from that
    d0 = csgraph.shortest_path(G, indices=start, directed=False)
    a = int(np.argmax(np.where(np.isinf(d0), -1, d0)))
    da, pred = csgraph.shortest_path(G, indices=a, directed=False, return_predecessors=True)
    b = int(np.argmax(np.where(np.isinf(da), -1, da)))

    # reconstruct the single path a -> b
    path, k = [], b
    while k != a and k >= 0:
        path.append(k)
        k = pred[k]
    path.append(a)
    return coords[path[::-1]]


def build_tube_coords(mask, spacing=(1.0, 1.0, 1.0)):
    spacing = np.asarray(spacing, float)
    mask = ndimage.binary_fill_holes(np.asarray(mask, bool))
    lbl, n = ndimage.label(mask)
    if n > 1:
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        mask = lbl == sizes.argmax()

    skel = skeletonize(mask)
    cl = main_axis(skel)                              # single ordered axis

    cl_phys = cl * spacing
    seg = np.linalg.norm(np.diff(cl_phys, axis=0), axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(seg)])

    tree = cKDTree(cl_phys)
    fg = np.column_stack(np.nonzero(mask))
    dist, idx = tree.query(fg * spacing)

    s_map = np.full(mask.shape, np.nan, dtype=np.float32)   # float32 (ratmus7: float64) to halve RAM at level 2
    r_map = np.full(mask.shape, np.nan, dtype=np.float32)
    vox = tuple(fg.T)
    s_map[vox] = arclen[idx]
    r_map[vox] = dist
    return dict(s_map=s_map, r_map=r_map, centerline=cl, arclen=arclen, skeleton=skel, mask=mask)


# =================== from ratmus7 label_props_coords.py ====================
def project(pts, cl, arclen):
    """(s, r) for each point vs polyline cl, refined onto adjacent segments."""
    _, idx = cKDTree(cl).query(pts)
    s = np.empty(len(pts))
    r = np.empty(len(pts))
    for n, (p, i) in enumerate(zip(pts, idx)):
        best_d2, best_s = np.inf, arclen[i]
        for a, b in ((i - 1, i), (i, i + 1)):          # the two segments next to the nearest node
            if a < 0 or b >= len(cl):
                continue
            seg = cl[b] - cl[a]
            L2 = seg @ seg
            if L2 == 0:
                continue
            t = np.clip((p - cl[a]) @ seg / L2, 0.0, 1.0)
            diff = p - (cl[a] + t * seg)
            d2 = diff @ diff
            if d2 < best_d2:
                best_d2, best_s = d2, arclen[a] + t * (arclen[b] - arclen[a])
        s[n], r[n] = best_s, np.sqrt(best_d2)
    return s, r


def load_mask(path):
    return np.squeeze(np.array(zarr.open(str(path), mode="r"))).astype(bool)


# ================================== run ====================================
if __name__ == "__main__":
    samples = []
    for f in sorted(os.listdir(MASK_DIR)):
        m = re.match(MASK_REGEX, f)
        if m:
            samples.append((m.group(1), MASK_DIR / f))
    if not samples:
        sys.exit(f"no masks matching {MASK_REGEX} in {MASK_DIR}")
    print(f"root: {ROOT}\n{len(samples)} masks: {[s for s, _ in samples]}\n")
    TUBE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. mask volumes
    rows = [{"sample_id": sid, "vol": int(load_mask(p).sum())} for sid, p in samples]
    pd.DataFrame(rows).to_csv(OUT / "mask_volumes.csv", index=False)
    print(f"[1] saved {OUT / 'mask_volumes.csv'}\n")

    # 2. tube coordinates per mask
    summary = []
    for sid, path in samples:
        cl_csv = TUBE_DIR / f"{sid}_centerline.csv"
        if SKIP_EXISTING and cl_csv.exists():
            print(f"[2] {sid}: centerline exists, skipped")
            continue
        t0 = time.time()
        mask = load_mask(path)
        print(f"[2] {sid}: mask {mask.shape}, {int(mask.sum()):,} voxels")
        out = build_tube_coords(mask, spacing=SPACING)
        s, r = out["s_map"], out["r_map"]
        print(f"    skeleton voxels {int(out['skeleton'].sum())}, main-axis nodes {len(out['centerline'])}, "
              f"axis length {out['arclen'][-1]:.1f}, r max {np.nanmax(r):.1f}")

        # volumetric fields (float32 keeps NaN outside the mask)
        tifffile.imwrite(TUBE_DIR / f"{sid}_s_map.tif", s.astype(np.float32), compression="zlib")
        tifffile.imwrite(TUBE_DIR / f"{sid}_r_map.tif", r.astype(np.float32), compression="zlib")
        tifffile.imwrite(TUBE_DIR / f"{sid}_skeleton.tif", out["skeleton"].astype(np.uint8), compression="zlib")
        cl_df = pd.DataFrame(out["centerline"], columns=["axis-0", "axis-1", "axis-2"])
        cl_df["arclen"] = out["arclen"]
        cl_df.to_csv(cl_csv, index=False)

        summary.append({"sample_id": sid, "mask_vox": int(out["mask"].sum()),
                        "skeleton_vox": int(out["skeleton"].sum()), "axis_nodes": len(out["centerline"]),
                        "axis_length": float(out["arclen"][-1]), "r_max": float(np.nanmax(r)),
                        "seconds": round(time.time() - t0, 1)})
        print(f"    saved to {TUBE_DIR} ({time.time() - t0:.0f} s)")
        del out, s, r, mask
    if summary:
        sum_csv = TUBE_DIR / "tube_coords_summary.csv"
        old = pd.read_csv(sum_csv) if sum_csv.exists() else pd.DataFrame()
        new = pd.DataFrame(summary)
        if len(old):
            new = pd.concat([old[~old["sample_id"].isin(new["sample_id"])], new])
        new.to_csv(sum_csv, index=False)
    print()

    # 3. project object centroids onto the axis (only where label props exist)
    for sid, _ in samples:
        props_csv = LABEL_PROPS_DIR / f"{sid}_label_props.csv"
        if not props_csv.exists():
            print(f"[3] {sid}: no {props_csv.name}, skipped")
            continue
        COORDS_DIR.mkdir(parents=True, exist_ok=True)
        cl_df = pd.read_csv(TUBE_DIR / f"{sid}_centerline.csv")
        cl = cl_df[["axis-0", "axis-1", "axis-2"]].to_numpy(float)
        arclen = cl_df["arclen"].to_numpy(float)
        props = pd.read_csv(props_csv)
        cent = props[["centroid-0", "centroid-1", "centroid-2"]].to_numpy(float)

        s, r = project(cent / DS, cl, arclen)          # in level-2 voxels
        props["s_longitudinal"] = s * DS               # back to full-res voxels
        props["r_radial"] = r * DS
        props.to_csv(COORDS_DIR / f"{sid}_label_props_coords.csv", index=False)
        print(f"[3] {sid}: {len(cent)} centroids | s {props.s_longitudinal.min():.1f}..{props.s_longitudinal.max():.1f}"
              f" | r {props.r_radial.min():.1f}..{props.r_radial.max():.1f}")

    print("\ndone")
