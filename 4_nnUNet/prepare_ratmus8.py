"""Convert the labeled chunks from 3_Labeling into an nnU-Net raw dataset.

Adapted from D:\\Data\\nnunet_test\\prepareratmus7.py.
Images:  3_Labeling/chosen_chunks/*.tiff
Labels:  3_Labeling/gt_chunks/semantic map - <image stem>.tif  (binarized to 0/1)
Chunks without a label go to imagesTs.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import tifffile

nnunet_root = Path(__file__).resolve().parent
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
os.environ['nnUNet_raw'] = str(nnunet_root / "nnUNet_raw")
os.environ['nnUNet_preprocessed'] = str(nnunet_root / "nnUNet_preprocessed")
os.environ['nnUNet_results'] = str(nnunet_root / "nnUNet_results")

from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from nnunetv2.paths import nnUNet_raw

labeling_dir = nnunet_root.parent / "3_Labeling"
chosen_chunks_dir = labeling_dir / "chosen_chunks"
gt_chunks_dir = labeling_dir / "gt_chunks"

task_id = 5
task_name = "ratmus8NMJ"
dataset_name = "Dataset%03.0d_%s" % (task_id, task_name)

imagestr = join(nnUNet_raw, dataset_name, 'imagesTr')
imagests = join(nnUNet_raw, dataset_name, 'imagesTs')
labelstr = join(nnUNet_raw, dataset_name, 'labelsTr')
maybe_mkdir_p(imagestr)
maybe_mkdir_p(imagests)
maybe_mkdir_p(labelstr)

spacing = [1, 1, 1]

# chunk_id -> gt_path ; gt filenames: "semantic map - {chunk_id}.tif"
gt_lookup = {
    f.name.replace("semantic map - ", "").replace(".tif", ""): f
    for f in gt_chunks_dir.glob("semantic map - *.tif")
}

all_images = sorted(chosen_chunks_dir.glob("*.tiff"), key=lambda f: f.stem)
train_pairs = [(img, gt_lookup[img.stem]) for img in all_images if img.stem in gt_lookup]
test_images = [img for img in all_images if img.stem not in gt_lookup]

# keep a record of which original chunk became which image_XXX
mapping = {}

for i, (img_path, gt_path) in enumerate(train_pairs):
    target_name = f"image_{i:03d}"

    shutil.copy(img_path, join(imagestr, target_name + "_0000.tif"))
    save_json({'spacing': spacing}, join(imagestr, target_name + '.json'))

    label = tifffile.imread(str(gt_path))
    label_bin = (label > 0).astype(np.uint8)
    tifffile.imwrite(join(labelstr, target_name + ".tif"), label_bin, compression='zlib')
    save_json({'spacing': spacing}, join(labelstr, target_name + '.json'))

    mapping[f"Tr/{target_name}"] = img_path.name
    print(f"  Tr {target_name}: {img_path.name}  (label voxels: {int(label_bin.sum())})")

for i, img_path in enumerate(test_images):
    target_name = f"image_{i:03d}"

    shutil.copy(img_path, join(imagests, target_name + "_0000.tif"))
    save_json({'spacing': spacing}, join(imagests, target_name + '.json'))

    mapping[f"Ts/{target_name}"] = img_path.name
    print(f"  Ts {target_name}: {img_path.name}")

save_json(mapping, join(nnUNet_raw, dataset_name, 'chunk_mapping.json'), sort_keys=False)

generate_dataset_json(
    join(nnUNet_raw, dataset_name),
    {0: 'CT'},
    {'background': 0, 'NMJ': 1},
    len(train_pairs),
    '.tif',
    dataset_name=dataset_name,
)

print(f'done: {len(train_pairs)} training, {len(test_images)} test')
