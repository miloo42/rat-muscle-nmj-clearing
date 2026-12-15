"""Fill 3_Labeling/to_check/ with the chunks listed in the Disagreements section of 3_Labeling/todo.txt.

For every chunk (e.g. '17B r3bright z22_y6_x4') under the 'Validation:' / 'Training:' headings:
  to_check/<val|train>/<chunk>.tiff                    image chunk (copy)
  to_check/<val|train>/prediction - <chunk>.tif        full-volume prediction (5_Inference/out_labels) at the chunk
  to_check/<val|train>/disagreement - <chunk>.tif      vs your current label (round*/..gt_chunks):
        1 = both, 2 = only in the label (missed by the model), 3 = only in the prediction
Your labels are NOT copied: correct them in round*/..gt_chunks as usual.
The folder is emptied first, so rerun after editing the list in todo.txt.

Run in daskenv or nnunet-env:  python make_to_check.py
"""
import re
import shutil
from pathlib import Path

import cc3d
import numpy as np
import tifffile
import zarr

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "3_Labeling"
OUT = LAB / "to_check"
SOURCES = [  # (chunk folder, semantic map folder), as in 4_nnUNet/prepare_ratmus8_d6.py
    (LAB / "round1" / "chosen_chunks", LAB / "round1" / "gt_chunks"),
    (LAB / "round2" / "chunks", LAB / "round2" / "round2_gt_chunks"),
    (LAB / "round3" / "chunks", LAB / "round3" / "round3_gt_chunks"),
]
CHUNK_REF = re.compile(r"\b(\d+[A-Z]) (\w+) (z\d+_y\d+_x\d+)\b")
NAME = re.compile(r"^\d+_(\d{4}_\d\d_\d\d_[^_]+)_.*_z(\d+)_y(\d+)_x(\d+)$")


def todo_chunks():
    """{'val': [...], 'train': [...]} of (sample, tag, zyx) from the Disagreements section."""
    text = (LAB / "todo.txt").read_text(encoding="utf-8")
    section = text[text.index("Disagreements"):text.index("Not yet labelled")]
    out, split = {"val": [], "train": []}, None
    for line in section.splitlines():
        if line.startswith("Validation:"):
            split = "val"
        elif line.startswith("Training:"):
            split = "train"
        elif split:
            out[split] += [m for m in CHUNK_REF.findall(line) if m not in out[split]]
    return out


def find_chunk(sample, tag, zyx):
    for chunk_dir, gt_dir in SOURCES:
        hits = [p for p in chunk_dir.glob(f"*_{tag}_{zyx}.tiff") if f"_{sample}_" in p.name]
        if hits:
            assert len(hits) == 1, hits
            return hits[0], gt_dir / f"semantic map - {hits[0].stem}.tif"
    raise FileNotFoundError(f"{sample} {tag} {zyx}")


if __name__ == "__main__":
    if OUT.exists():
        shutil.rmtree(OUT)
    data = {"_".join(p.name.split("_")[:4]): p for p in (ROOT / "1_Data").glob("*.zarr")}
    for split, chunks in todo_chunks().items():
        (OUT / split).mkdir(parents=True)
        for sample, tag, zyx in chunks:
            img, gt_path = find_chunk(sample, tag, zyx)
            sid, *idx = NAME.match(img.stem).groups()
            csize = zarr.open(str(data[sid] / "0"), mode="r").chunks[2:]   # chunks were cut on this grid
            sl = tuple(slice(int(i) * c, (int(i) + 1) * c) for i, c in zip(idx, csize))
            pred = np.asarray(zarr.open(str(ROOT / "5_Inference" / "out_labels" / f"{sid}_labels.zarr"), mode="r")[sl]) > 0
            gt = tifffile.imread(gt_path) > 0
            assert pred.shape == gt.shape
            d = np.zeros(pred.shape, np.uint8)
            d[gt & pred] = 1
            d[gt & ~pred] = 2
            d[pred & ~gt] = 3
            shutil.copy2(img, OUT / split / img.name)
            tifffile.imwrite(OUT / split / f"prediction - {img.stem}.tif", pred.astype(np.uint8), compression="zlib")
            tifffile.imwrite(OUT / split / f"disagreement - {img.stem}.tif", d, compression="zlib")
            gl, gn = cc3d.connected_components(gt.astype(np.uint8), connectivity=6, return_N=True)
            pl, pn = cc3d.connected_components(pred.astype(np.uint8), connectivity=6, return_N=True)
            missed = gn - len(set(np.unique(gl[pred])) - {0})
            extra = pn - len(set(np.unique(pl[gt])) - {0})
            print(f"{split:5s} {sample} {tag} {zyx}: both {int((d == 1).sum())}, label only {int((d == 2).sum())}, "
                  f"pred only {int((d == 3).sum())} | objects: label {gn}, pred {pn}, missed {missed}, extra {extra}")
    print(f"-> {OUT}")
