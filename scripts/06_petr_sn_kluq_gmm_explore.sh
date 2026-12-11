#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Image crops of val objects with the lowest / highest GMM density, one figure per class.
# Output: <work_dir>/gmm_explore/{gmm_explore_<class>.png,gmm_explore_<class>.pdf,objects.csv}
CONFIG_PATH="projects/PETR/configs/petr_head_kluq_vovnet_gridmask_p4_800x320_density_train_gmm.py"
WEIGHT_PATH="work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/epoch_12.pth"
GMM_MODEL_PATH="work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/train_gmm_data_0.01.pt"

python tools/gmm_explore.py $CONFIG_PATH $WEIGHT_PATH $GMM_MODEL_PATH --num-frames 600 --k 8
