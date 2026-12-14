"""Cut the full-volume predictions (out_labels) at every Dataset006 training / validation chunk and compare
them with the labels (same metrics as 4_nnUNet/evaluate_on_val.py: Dice, gt objects found, false objects;
objects = cc3d connected components, connectivity 6).

Unlike evaluate_on_val.py (chunk predicted on its own), this is what the full-volume run actually produced:
the chunk gets its surrounding tissue as context, blocks outside the tissue mask are not predicted
('predicted' column = fraction of the chunk inside predicted blocks).

Run in nnunet-env:  python compare_chunks_full_volume.py
Output: 5_Inference/chunk_preds/<split>/semantic map - <chunk>.tif
        4_nnUNet/evaluation/full_volume_d6_all.csv
"""
import json
import re
from pathlib import Path

import cc3d
import numpy as np
import pandas as pd
import tifffile
import zarr

from infer_zarr import CORE, OUT_DIR, block_skip_map

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "4_nnUNet" / "nnUNet_raw" / "Dataset006_ratmus8NMJ"
OUT = Path(__file__).resolve().parent / "chunk_preds"
CSV = ROOT / "4_nnUNet" / "evaluation" / "full_volume_d6_all.csv"
NAME = re.compile(r"^\d+_(\d{4}_\d\d_\d\d_[^_]+)_.*_z(\d+)_y(\d+)_x(\d+)\.tiff?$")


def objects(m):
    return cc3d.connected_components(m.astype(np.uint8), connectivity=6, return_N=True)


mapping = json.loads((RAW / "chunk_mapping.json").read_text())
srcs = {"_".join(p.name.split("_")[:4]): p for p in (ROOT / "1_Data").glob("*.zarr")}
preds, needs = {}, {}
rows = []
for case, info in mapping.items():
    sid, *zyx = NAME.match(info["chunk"]).groups()
    if sid not in preds:
        preds[sid] = zarr.open(str(OUT_DIR / f"{sid}_labels.zarr"), mode="r")
        shape = preds[sid].shape
        needs[sid] = block_skip_map(sid, shape, [tuple(min(CORE, s - a) for a in range(0, s, CORE)) for s in shape])
    csize = zarr.open(str(srcs[sid] / "0"), mode="r").chunks[2:]   # chunks were cut on the level-0 zarr grid
    sl = tuple(slice(int(i) * c, (int(i) + 1) * c) for i, c in zip(zyx, csize))
    seg = np.asarray(preds[sid][sl]) > 0
    gt = tifffile.imread(str(RAW / "labelsTr" / f"{case}.tif")) > 0
    assert seg.shape == gt.shape, (case, seg.shape, gt.shape)
    # fraction of the chunk's voxels that lie in blocks that were predicted (not skipped by the mask)
    pz, py, px = [np.arange(s.start, s.stop) // CORE for s in sl]
    predicted = needs[sid][np.ix_(pz, py, px)].mean()

    out = OUT / info["split"]
    out.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out / f"semantic map - {Path(info['chunk']).stem}.tif", seg.astype(np.uint8), compression="zlib")

    tp = int((seg & gt).sum())
    gl, gn = objects(gt); pl, pn = objects(seg)
    gt_hit = len(set(np.unique(gl[seg])) - {0})
    pred_hit = len(set(np.unique(pl[gt])) - {0})
    rows.append({"case": case, "split": info["split"], "round": info["round"], "chunk": info["chunk"],
                 "predicted": round(float(predicted), 3), "gt_vox": int(gt.sum()), "pred_vox": int(seg.sum()),
                 "dice": 2 * tp / (gt.sum() + seg.sum()) if (gt.sum() + seg.sum()) else np.nan,
                 "gt_objects": gn, "gt_objects_found": gt_hit, "pred_objects": pn, "pred_objects_false": pn - pred_hit})

df = pd.DataFrame(rows)
df.to_csv(CSV, index=False)
pd.set_option("display.width", 250)
short = df.assign(chunk=df.chunk.str.replace(r"_full_630_700_MFS2_2x2_A_50ms(_manual|_1)?_fused", "", regex=True)
                  .str.replace(".tiff", ""), dice=df.dice.round(3))
print(short.drop(columns=["case"]).to_string(index=False))
for split, d in df.groupby("split"):
    pooled = 2 * (d.dice.fillna(0) * (d.gt_vox + d.pred_vox) / 2).sum() / (d.gt_vox.sum() + d.pred_vox.sum())
    print(f"\n{split}: {len(d)} chunks | mean Dice (chunks with objects) {d.loc[d.gt_vox > 0, 'dice'].mean():.3f} | "
          f"pooled Dice {pooled:.3f} | objects found {d.gt_objects_found.sum()}/{d.gt_objects.sum()} | "
          f"false objects {d.pred_objects_false.sum()} | chunks not fully predicted {(d.predicted < 1).sum()}")
print(f"\nsaved {CSV} and {OUT}")
