#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Image crops of val objects with the lowest / highest NF density, one figure per class.
# Output: <work_dir>/nf_explore/{nf_explore_<class>.png,nf_explore_<class>.pdf,objects.csv}
CONFIG_PATH="projects/SECONDETR/configs/secondetr_head_kluq_SN_q900_l6_density_train_gmm.py"
WEIGHT_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/epoch_12.pth"
NF_MODEL_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/train_nf_data_0.01.pt"

python tools/nf_explore.py $CONFIG_PATH $WEIGHT_PATH $NF_MODEL_PATH --num-frames 600 --k 8
