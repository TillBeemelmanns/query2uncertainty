#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=0

# Add the KL-divergence UQ head (PETRHeadKLUQ) to the spectral-norm PETR from
# 01_petr_sn_train.sh and train only the UQ branches (train_uq_branches=True freezes
# everything else). Output: work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/epoch_12.pth
python tools/train.py \
projects/PETR/configs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3.py \
--cfg-options load_from=work_dirs/petr_vovnet_SN_gridmask_p4_800x320/epoch_32.pth
