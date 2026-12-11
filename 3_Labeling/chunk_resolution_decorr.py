"""Per-chunk image resolution (blur) estimate with NanoPyx decorrelation analysis.

Decorrelation analysis (Descloux et al., Nat Methods 2019) estimates the resolution of a single
2D image. NanoPyx is used unchanged: each chunk is cut into 2D slices along the three axis-aligned
planes, every slice is analysed, and the results are summarised per chunk and plane:

    xy : slices at fixed z   (axes y, x)
    xz : slices at fixed y   (axes z, x)
    yz : slices at fixed x   (axes z, y)

The data is deskewed from a 45 deg light sheet, so the PSF is tilted relative to z: none of these
planes is aligned with the PSF, each mixes in part of its elongated direction. Compare chunks with
each other per plane; differences between planes are not the pure lateral/axial resolution.

Resolution is reported in pixels (2 px = Nyquist limit, the best possible value). Larger = blurrier.

IMPORTANT: on slices without real signal (background / noise only), decorrelation does NOT fail but
returns ~2 px, i.e. it looks perfectly sharp. Tested 2026-12-08: an empty background slice gave
2.02 px and pure shuffled noise 2.13 px. Therefore only slices whose maximum intensity is above
MIN_SIGNAL are analysed (bright beads in the background count as signal), and the number of valid
slices is exported per plane. Treat chunks with few valid slices with care; NaN = no valid slice.

xz plane: in the first run (2026-12-08) xz gave ~2.0-2.1 px for chunks that are clearly blurry in xy
and yz (e.g. 17L r2random z23 y2 x1, confirmed blurry by eye: xy 8.95, xz 2.11, yz 9.01), so
something in the xz slices correlates at pixel scale. xz is still computed and exported, but
left out of res_mean (see PLANES_FOR_MEAN).

Run in nanopyx-env:
    python chunk_resolution_decorr.py
Output: 3_Labeling/chunk_resolution_decorr.csv
"""
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

warnings.filterwarnings("ignore")  # NanoPyx warns about optional numba/cupy/dask on import
from nanopyx.methods.squirrel import calculate_decorr_analysis

# ---------------- settings ----------------
labeling_dir = Path(r"X:\2026_10_ratmus8\3_Labeling")
CHUNK_FOLDERS = {                      # source name -> folder with chunk TIFFs
    "round1": labeling_dir / "round1" / "chosen_chunks",
    "round2": labeling_dir / "round2" / "chunks",
    "round3": labeling_dir / "round3" / "chunks",
}
OUT_CSV = labeling_dir / "chunk_resolution_decorr.csv"

SLICE_STEP = 16         # analyse every 16th slice per plane (16 slices per plane for a 256^3 chunk)
MIN_SIGNAL = 1000       # slice is analysed only if its maximum intensity is above this (background ~400)
PLANES_FOR_MEAN = ["xy", "yz"]   # planes averaged into res_mean (xz unreliable, see header)
MIN_VALID_FOR_MEAN = 3  # a plane only enters res_mean if it has at least this many valid slices
PIXEL_SIZE = 1          # set to the voxel size (e.g. in um) to get physical units
UNITS = "pixel"

# NanoPyx decorrelation defaults (calculate_decorr_analysis)
DECORR_KW = dict(rmin=0, rmax=1, n_r=50, n_g=10)
# ------------------------------------------

pattern = re.compile(r"^(\d+)_(\d{4}_\d\d_\d\d_[^_]+)_.*_z(\d+)_y(\d+)_x(\d+)$")

PLANES = {
    "xy": lambda v, i: v[i, :, :],
    "xz": lambda v, i: v[:, i, :],
    "yz": lambda v, i: v[:, :, i],
}
PLANE_AXIS = {"xy": 0, "xz": 1, "yz": 2}  # axis that is held fixed for each plane


def analyse_chunk(vol):
    out = {}
    for plane, take in PLANES.items():
        n = vol.shape[PLANE_AXIS[plane]]
        res = []
        for i in range(SLICE_STEP // 2, n, SLICE_STEP):
            sl = take(vol, i)
            if sl.max() <= MIN_SIGNAL:
                continue
            r = calculate_decorr_analysis(sl, pixel_size=PIXEL_SIZE, units=UNITS, **DECORR_KW)
            if np.isfinite(r) and r > 0:
                res.append(float(r))
        res = np.array(res)
        out[f"{plane}_n_valid"] = len(res)
        out[f"{plane}_n_total"] = len(range(SLICE_STEP // 2, n, SLICE_STEP))
        out[f"{plane}_res_median"] = float(np.median(res)) if len(res) else np.nan
        out[f"{plane}_res_p25"] = float(np.percentile(res, 25)) if len(res) else np.nan
        out[f"{plane}_res_p75"] = float(np.percentile(res, 75)) if len(res) else np.nan
    return out


rows = []
files = [(src, f) for src, folder in CHUNK_FOLDERS.items() for f in sorted(folder.glob("*.tiff"))]
t0 = time.time()
for k, (src, f) in enumerate(files, 1):
    m = pattern.match(f.stem)
    if not m:
        print(f"skipping (name not recognised): {f.name}")
        continue
    c, sample_id, z, y, x = m.groups()
    vol = tifffile.imread(str(f)).astype(np.float32)

    row = {
        "chunk": f.stem, "source": src, "image": int(c), "sample_id": sample_id,
        "z": int(z), "y": int(y), "x": int(x),
        "max": float(vol.max()), "p99": float(np.percentile(vol, 99)),
    }
    row.update(analyse_chunk(vol))
    medians = [row[f"{p}_res_median"] for p in PLANES_FOR_MEAN if row[f"{p}_n_valid"] >= MIN_VALID_FOR_MEAN]
    row["res_mean"] = float(np.mean(medians)) if medians else np.nan
    row["res_mean_planes"] = "+".join(p for p in PLANES_FOR_MEAN if row[f"{p}_n_valid"] >= MIN_VALID_FOR_MEAN)
    rows.append(row)

    eta = (time.time() - t0) / k * (len(files) - k)
    print(f"[{k}/{len(files)}] {src} {sample_id} z{z} y{y} x{x}: "
          f"xy {row['xy_res_median']:.2f} ({row['xy_n_valid']})  "
          f"xz {row['xz_res_median']:.2f} ({row['xz_n_valid']})  "
          f"yz {row['yz_res_median']:.2f} ({row['yz_n_valid']})  | ETA {eta/60:.1f} min")

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"\nsaved {OUT_CSV} ({len(df)} chunks, {(time.time()-t0)/60:.1f} min)")
