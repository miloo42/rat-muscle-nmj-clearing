"""Score a trained model on the Dataset006 validation chunks (fold 0 'val' in splits_final.json).

Voxel Dice per chunk + object counts (connected components, 6-connectivity like ratmus7):
an object counts as detected if any of its voxels is predicted.
Run in nnunet-env:  python evaluate_on_val.py <name> <model_folder> <fold|all> [checkpoint] [val|train|all]
Output: 4_nnUNet/evaluation/<name>_<split>.csv
"""
import json, os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
from pathlib import Path
import cc3d, numpy as np, pandas as pd, tifffile, torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

root = Path(__file__).resolve().parent
raw = root / "nnUNet_raw" / "Dataset006_ratmus8NMJ"
name, model_dir, fold = sys.argv[1], sys.argv[2], sys.argv[3]
ckpt = sys.argv[4] if len(sys.argv) > 4 else "checkpoint_final.pth"
split = sys.argv[5] if len(sys.argv) > 5 else "val"   # val | train | all
folds = 'all' if fold == 'all' else (int(fold),)

_sp = json.loads((root / "nnUNet_preprocessed" / "Dataset006_ratmus8NMJ" / "splits_final.json").read_text())[0]
val_ids = _sp["val"] if split == "val" else _sp["train"] if split == "train" else _sp["train"] + _sp["val"]
mapping = json.loads((raw / "chunk_mapping.json").read_text())

mirror = os.environ.get("NNUNET_MIRROR", "1") == "1"   # set NNUNET_MIRROR=0 to test without test-time mirroring
step = float(os.environ.get("NNUNET_STEP", "0.5"))     # sliding-window step (fraction of the patch)
p = nnUNetPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=mirror, perform_everything_on_device=True,
                    device=torch.device('cuda', 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
p.initialize_from_trained_model_folder(model_dir, use_folds=folds, checkpoint_name=ckpt)

def objects(m):
    lab, n = cc3d.connected_components(m.astype(np.uint8), connectivity=6, return_N=True)
    return lab, n

rows = []
for c in val_ids:
    img = tifffile.imread(str(raw / "imagesTr" / f"{c}_0000.tif")).astype(np.float32)
    gt = tifffile.imread(str(raw / "labelsTr" / f"{c}.tif")) > 0
    seg = p.predict_single_npy_array(img[None], {'spacing': (1, 1, 1)}, None, None, False) > 0
    tp = int((seg & gt).sum())
    gl, gn = objects(gt); pl, pn = objects(seg)
    gt_hit = len(set(np.unique(gl[seg])) - {0})          # gt objects touched by the prediction
    pred_hit = len(set(np.unique(pl[gt])) - {0})         # predicted objects touching a gt object
    rows.append({"case": c, "chunk": mapping[c]["chunk"], "gt_vox": int(gt.sum()), "pred_vox": int(seg.sum()),
                 "dice": 2 * tp / (gt.sum() + seg.sum()) if (gt.sum() + seg.sum()) else np.nan,
                 "gt_objects": gn, "gt_objects_found": gt_hit, "pred_objects": pn, "pred_objects_false": pn - pred_hit})
    print(rows[-1] | {"chunk": rows[-1]["chunk"][:40]})

df = pd.DataFrame(rows)
out = root / "evaluation" / f"{name}_{split}.csv"; df.to_csv(out, index=False)
tot = df[["gt_vox", "pred_vox", "gt_objects", "gt_objects_found", "pred_objects", "pred_objects_false"]].sum()
pooled = 2 * sum(r["dice"] * (r["gt_vox"] + r["pred_vox"]) / 2 for r in rows if r["dice"] == r["dice"]) / (tot.gt_vox + tot.pred_vox)
print(f"\n{name}: mean Dice (chunks with objects) {df.loc[df.gt_vox > 0, 'dice'].mean():.3f} | pooled Dice {pooled:.3f} | "
      f"objects found {tot.gt_objects_found}/{tot.gt_objects} | false objects {tot.pred_objects_false} | saved {out}")
