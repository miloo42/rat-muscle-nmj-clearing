"""
Build a clean binary mask from a 3D Zarr volume that FITS IN RAM.

Everything runs in memory with scipy.ndimage:
  1. load the volume          (one array, or one component of a group)
  2. threshold                (value > THRESHOLD)
  3. closing -> opening       (smooth / remove thin structures)
  4. remove small objects     (optional)
  5. keep largest component
  6. fill enclosed holes
  7. write the uint8 mask to a Zarr store

Morphology at large radius (why MORPH_METHOD exists)
----------------------------------------------------
A literal ball(r) structuring element is (2r+1)^3 voxels, so opening/closing
with ball(10) uses a 21x21x21 element -- very slow on a big volume. Options:

  "edt"  (default) exact Euclidean erosion/dilation via a distance transform.
                   Cost does NOT grow with radius -> fast at r=10. Caveat: the
                   distance transform allocates a temporary float64 array
                   (~8x the mask). If that won't fit, switch to "iter".
  "iter"           repeated 6-connectivity erosions/dilations (scipy
                   `iterations=`). Bool memory only; shape is an octahedron
                   (L1 ball) rather than a sphere -- fine for most masking.
  "ball"           literal skimage ball(r). Spherical but slow at large r.

All three give the same qualitative result (bridge small gaps, drop thin
structures); they differ in speed, peak memory, and the exact SE shape.
"""

import sys
import time

import numpy as np
import zarr
from scipy import ndimage as ndi
from skimage import morphology
from pathlib import PureWindowsPath
import os


# ======================================================================
# CONFIG -- edit these, then run:  python tissue_mask.py
# ======================================================================
THRESHOLD      = 1500           # 900 (ratmus7 value) let scattered-light haze into the mask; 1500 removes it (2026-12-11)

COMPONENT      = sys.argv[1] if len(sys.argv) > 1 else "2"   # pyramid level (2 = 4x downsampled; level 3 no longer used)

_LEVEL_SCALE   = 2 ** (3 - int(COMPONENT))   # radii below are in level-3 voxels; scaled so the physical size stays the same
CLOSING_RADIUS = 8 * _LEVEL_SCALE   # bridge gaps / close dark areas inside the tissue (was 4: dark patches became holes at threshold 1500)
OPENING_RADIUS = 4 * _LEVEL_SCALE   # remove structures thinner than ~2*radius voxels; 0 to skip
MIN_SIZE       = 0             # drop connected components smaller than this many voxels (0 = off)
KEEP_LARGEST   = True          # keep only the largest connected component
FILL           = True          # fill enclosed interior holes

MORPH_METHOD   = "iter"         # "edt" | "iter" | "ball"  (see header)
OUT_CHUNKS     = None          # None -> reuse source chunks, or (z, y, x)
OVERWRITE      = True
# ======================================================================


def load_volume(path, component=None):
    """Load a Zarr array (or one array inside a group) fully into RAM.

    Returns the squeezed numpy array and the source chunks (aligned to the
    non-singleton axes, so they match the squeezed array).
    """
    src = zarr.open(path, mode="r")
    arr = src[component] if component is not None else src
    data = arr[:]                                   # pull into memory
    keep = [i for i, s in enumerate(data.shape) if s != 1]
    src_chunks = None
    if getattr(arr, "chunks", None) is not None:
        src_chunks = tuple(arr.chunks[i] for i in keep)
    return np.squeeze(data), src_chunks


# ---- morphology primitives (radius-aware, method-selectable) ----------

def _dilate(mask, r, method):
    if r <= 0:
        return mask
    if method == "edt":
        return ndi.distance_transform_edt(~mask) <= r
    if method == "iter":
        return ndi.binary_dilation(mask, iterations=int(r))
    return ndi.binary_dilation(mask, morphology.ball(r))


def _erode(mask, r, method):
    if r <= 0:
        return mask
    if method == "edt":
        return ndi.distance_transform_edt(mask) > r
    if method == "iter":
        return ndi.binary_erosion(mask, iterations=int(r))
    return ndi.binary_erosion(mask, morphology.ball(r))


def _closing(mask, r, method):   # dilation then erosion
    return _erode(_dilate(mask, r, method), r, method)


def _opening(mask, r, method):   # erosion then dilation
    return _dilate(_erode(mask, r, method), r, method)


# ---- full cleanup -----------------------------------------------------

def clean_mask(
    mask,
    closing_radius=10,
    opening_radius=10,
    min_size=0,
    keep_largest=True,
    fill=True,
    method="edt",
):
    """In-RAM morphological cleanup of a 3D boolean ndarray.

    Order:
        opening  -> remove THIN structures (fibers/protrusions), attached or not
      closing  -> bridge small gaps so the main object isn't fragmented
      
      min_size -> drop small speckle by voxel count
      largest  -> drop remaining disconnected blobs OUTSIDE the main object
      fill     -> fill enclosed holes inside the main object
    """
    mask = np.asarray(mask, dtype=bool)
        

    if closing_radius:
        mask = _closing(mask, closing_radius, method)
    if opening_radius:
        mask = _opening(mask, opening_radius, method)

    if min_size:
        mask = morphology.remove_small_objects(mask, min_size=int(min_size))

    if keep_largest:
        lbl, n = ndi.label(mask)
        if n >= 1:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0                      # ignore background
            mask = lbl == counts.argmax()

    if fill:
        mask = ndi.binary_fill_holes(mask)

    #mask = _dilate(mask, opening_radius, method)

    return mask


def write_mask(mask, out_path, chunks=None, overwrite=True):
    if chunks is None:
        chunks = tuple(min(s, d) for s, d in zip(mask.shape, (64, 256, 256)))
    out = zarr.open(out_path, mode="w" if overwrite else "w-",
                    shape=mask.shape, chunks=chunks, dtype="uint8")
    out[:] = mask.astype(np.uint8)              # zarr writes chunk-by-chunk
    return out


def build_mask(
    in_path,
    out_path,
    threshold=800,
    component=None,
    closing_radius=10,
    opening_radius=10,
    min_size=0,
    keep_largest=True,
    fill=True,
    method="edt",
    out_chunks=None,
    overwrite=True,
):
    vol, src_chunks = load_volume(in_path, component)
    print(f"loaded: shape={vol.shape} dtype={vol.dtype} (~{vol.nbytes / 1e9:.1f} GB)")

    # threshold, then free the raw volume -- we only need the mask from here
    mask = vol > threshold
    del vol
    print(f"foreground (> {threshold}): {int(mask.sum()):,} voxels "
          f"(~{mask.nbytes / 1e9:.1f} GB as bool)")
    if method == "edt":
        print(f"  note: edt allocates a temporary float64 (~{8 * mask.nbytes / 1e9:.1f} GB); "
              f"use MORPH_METHOD='iter' if that won't fit")

    mask = clean_mask(mask, closing_radius, opening_radius,
                      min_size, keep_largest, fill, method)
    print(f"mask after cleanup: {int(mask.sum()):,} voxels")

    out = write_mask(mask, out_path, out_chunks or src_chunks, overwrite)
    print(f"wrote mask: shape={out.shape} chunks={out.chunks} -> {out_path}")
    return out


if __name__ == "__main__":
    
    # ratmus8: same mask settings as ratmus7, only the paths changed
    root = r"X:\2026_10_ratmus8\1_Data"
    out_dir = r"X:\2026_10_ratmus8\6_Postprocessing\tissue_mask\masks"
    os.makedirs(out_dir, exist_ok=True)

    for filename in sorted(os.listdir(root)):
        if filename.endswith('zarr'):
            IN_PATH = os.path.join(root, filename)
            stem = PureWindowsPath(IN_PATH).stem  # everything before .zarr
            sample_id = "_".join(stem.split("_")[:4])  # e.g. 2026_09_24_20B (ratmus7 used 5 parts: ..._ratmus7_n5)

            OUT_PATH = os.path.join(out_dir, sample_id + "_mask_" + str(THRESHOLD) + '_'+ str(COMPONENT) + ".zarr")

            start_time = time.time()
            
            build_mask(
                IN_PATH, OUT_PATH,
                threshold=THRESHOLD,
                component=COMPONENT,
                closing_radius=CLOSING_RADIUS,
                opening_radius=OPENING_RADIUS,
                min_size=MIN_SIZE,
                keep_largest=KEEP_LARGEST,
                fill=FILL,
                method=MORPH_METHOD,
                out_chunks=OUT_CHUNKS,
                overwrite=OVERWRITE,
            )
            print("--- %s seconds ---" % (time.time() - start_time))
