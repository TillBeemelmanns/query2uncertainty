#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Image crops of val objects with the lowest / highest NF density, one figure per class.
# Output: <work_dir>/nf_explore/{nf_explore_<class>.png,nf_explore_<class>.pdf,objects.csv}
CONFIG_PATH="projects/PETR/configs/petr_head_kluq_vovnet_gridmask_p4_800x320_density_train_gmm.py"
WEIGHT_PATH="work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/epoch_12.pth"
NF_MODEL_PATH="work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/train_nf_data_0.01.pt"

python tools/nf_explore.py $CONFIG_PATH $WEIGHT_PATH $NF_MODEL_PATH --num-frames 600 --k 8
