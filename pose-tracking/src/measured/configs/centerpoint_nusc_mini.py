"""mmdet3d config override: CenterPoint pillar @ 0.2 m, nuScenes-mini.

We don't fine-tune; just point mmdet3d at the stock CenterPoint config and
swap the dataset root + version to v1.0-mini.  This file is loaded by
`run_inference.py --config <this file>`.
"""
_base_ = [
    "mmdet3d::_base_/datasets/nus-3d.py",
    "mmdet3d::centerpoint/centerpoint_pillar02_second_secfpn_8xb4-cyclic-20e_nus-3d.py",
]

# Point the dataset at the volume mount.
data_root = "/data/v1.0-mini/"
dataset_type = "NuScenesDataset"

# Use the official mini split.
train_dataloader = dict(dataset=dict(ann_file="nuscenes_infos_mini_train.pkl",
                                     data_root=data_root))
val_dataloader = dict(dataset=dict(ann_file="nuscenes_infos_mini_val.pkl",
                                   data_root=data_root))
test_dataloader = val_dataloader
val_evaluator = dict(data_root=data_root,
                     ann_file=data_root + "nuscenes_infos_mini_val.pkl")
test_evaluator = val_evaluator

# Inference-only: skip optimizer / schedule.
train_cfg = None
optim_wrapper = None
param_scheduler = None
