"""How similar are the empty (no-label) chunks in an nnU-Net dataset? Quick clustering + pictures.

Per chunk (imagesTr, all cases) a small intensity feature vector, rotation/position invariant:
  log-intensity percentiles (1, 5, 25, 50, 75, 95, 99, 99.9), log std,
  fraction of voxels above TISSUE_THR (tissue) and above BRIGHT_THR (bright signal / debris),
  mean gradient magnitude at 4x downsampling (texture).
The EMPTY training chunks are clustered (Ward, standardized features, K clusters); all chunks are shown in a
PCA plot so you can see whether the empty ones sit on top of each other (redundant background) and how far
they are from the labelled and the validation chunks.

Run in daskenv:  python cluster_empty_chunks.py [Dataset007_ratmus8NMJ] [K]
Output: nnUNet_raw/<dataset>/empty_chunk_clusters/
  features.csv           features + cluster + nearest labelled / val chunk distance
  dendrogram_pca.png     dendrogram of the empty chunks + PCA of all chunks
  montage.png            mid xy slice of every empty chunk, in dendrogram order, coloured by cluster
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.ndimage import zoom
from scipy.spatial.distance import cdist

DATASET = sys.argv[1] if len(sys.argv) > 1 else "Dataset007_ratmus8NMJ"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
TISSUE_THR = 1500      # same threshold as the tissue masks
BRIGHT_THR = 10000     # same threshold as the 'bright' chunk selection
PCTS = (1, 5, 25, 50, 75, 95, 99, 99.9)

raw = Path(__file__).resolve().parent / "nnUNet_raw" / DATASET
out = raw / "empty_chunk_clusters"
out.mkdir(exist_ok=True)
mapping = json.loads((raw / "chunk_mapping.json").read_text())


def short(chunk):
    p = chunk.replace(".tiff", "").split("_")
    return f"{p[4]} {p[-4]} {'_'.join(p[-3:])}"   # e.g. '17B r2random z1_y4_x5'


rows, mids = [], {}
for case, info in mapping.items():
    img = tifffile.imread(str(raw / "imagesTr" / f"{case}_0000.tif")).astype(np.float32)
    lab = tifffile.imread(str(raw / "labelsTr" / f"{case}.tif")) > 0
    lg = np.log1p(img)
    small = zoom(lg, 0.25, order=1)
    grad = np.sqrt(sum(g ** 2 for g in np.gradient(small))).mean()
    f = {f"p{p}": v for p, v in zip(PCTS, np.percentile(lg, PCTS))}
    f |= {"log_std": lg.std(), "tissue_frac": (img > TISSUE_THR).mean(), "bright_frac": (img > BRIGHT_THR).mean(),
          "grad": grad}
    rows.append({"case": case, "name": short(info["chunk"]), "split": info["split"], "round": info["round"],
                 "label_vox": int(lab.sum()), **f})
    mids[case] = img[img.shape[0] // 2]
    print(f"{case} {rows[-1]['name']:32s} label {rows[-1]['label_vox']:6d} tissue {f['tissue_frac']:.2f}", flush=True)

df = pd.DataFrame(rows)
feat_cols = [c for c in df.columns if c.startswith("p") or c in ("log_std", "tissue_frac", "bright_frac", "grad")]
X = df[feat_cols].to_numpy(float)
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)

empty = (df.split == "train") & (df.label_vox == 0)
labelled = (df.split == "train") & (df.label_vox > 0)
val = df.split == "val"
Ze = Z[empty.to_numpy()]
link = linkage(Ze, "ward")
df.loc[empty, "cluster"] = fcluster(link, K, "maxclust")
d = cdist(Z, Z)
df["nearest_labelled_train"] = [df.name[labelled].iloc[np.argmin(r[labelled.to_numpy()])] for r in d]
df["dist_labelled_train"] = [np.sort(r[labelled.to_numpy()])[1 if l else 0] for r, l in zip(d, labelled)]
df["dist_nearest_empty"] = [np.sort(r[empty.to_numpy()])[1 if e else 0] for r, e in zip(d, empty)]
df.to_csv(out / "features.csv", index=False)

# --- dendrogram + PCA ---
u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
pc = u[:, :2] * s[:2]
cmap = plt.get_cmap("tab10")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw=dict(width_ratios=[1, 1.2]))
dn = dendrogram(link, labels=df.name[empty].tolist(), orientation="left", ax=a1, color_threshold=link[-(K - 1), 2])
a1.set_title(f"empty training chunks ({int(empty.sum())}), Ward on {len(feat_cols)} intensity features")
for mask, mk, lbl in [(labelled, "o", "labelled train"), (val, "^", "validation")]:
    a2.scatter(pc[mask, 0], pc[mask, 1], marker=mk, facecolors="none", edgecolors="k", s=60, label=lbl)
for c in range(1, K + 1):
    m = (df.cluster == c).to_numpy()
    a2.scatter(pc[m, 0], pc[m, 1], color=cmap(c - 1), s=60, label=f"empty, cluster {c} ({m.sum()})")
for i in np.flatnonzero(empty | val):
    a2.annotate(df.name[i], pc[i], fontsize=6, alpha=0.7)
ev = s ** 2 / (s ** 2).sum()
a2.set_xlabel(f"PC1 ({100 * ev[0]:.0f}%)"); a2.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)")
a2.legend(fontsize=8); a2.set_title("all chunks, PCA of the same features")
fig.tight_layout(); fig.savefig(out / "dendrogram_pca.png", dpi=110); plt.close(fig)

# --- montage of the empty chunks in dendrogram order ---
order = [df.index[empty][i] for i in dn["leaves"]][::-1]
n = len(order); cols = 6; rws = -(-n // cols)
fig, axs = plt.subplots(rws, cols, figsize=(3 * cols, 3.2 * rws))
for ax in axs.ravel():
    ax.axis("off")
for ax, i in zip(axs.ravel(), order):
    ax.imshow(mids[df.case[i]], cmap="gray", vmin=300, vmax=15000)
    ax.set_title(f"{df.name[i]}\nc{int(df.cluster[i])} tissue {df.tissue_frac[i]:.2f}", fontsize=8,
                 color=cmap(int(df.cluster[i]) - 1))
fig.suptitle("empty training chunks, mid xy slice (display 300-15000), dendrogram order")
fig.tight_layout(); fig.savefig(out / "montage.png", dpi=80); plt.close(fig)

pd.set_option("display.width", 200)
print(df[empty].sort_values("cluster")[["name", "cluster", "tissue_frac", "bright_frac", "p50", "p99.9",
                                         "dist_nearest_empty", "dist_labelled_train"]].round(3).to_string(index=False))
print(f"\nmedian distance to nearest other chunk: empty->empty {df.dist_nearest_empty[empty].median():.2f}, "
      f"labelled->labelled {df.dist_labelled_train[labelled].median():.2f}, val->labelled {df.dist_labelled_train[val].median():.2f}")
print(f"saved {out}")
