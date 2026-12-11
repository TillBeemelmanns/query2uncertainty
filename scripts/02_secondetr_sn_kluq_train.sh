#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=0

# Add the KL-divergence UQ head (SECONDETRHeadKLUQ) to the spectral-norm SECONDETR from
# 01_secondetr_sn_train.sh and train only the UQ branches (train_uq_branches=True freezes
# everything else). Output: work_dirs/secondetr_head_kluq_SN_q900_l6/epoch_12.pth
python tools/train.py \
projects/SECONDETR/configs/secondetr_head_kluq_SN_q900_l6.py \
--cfg-options load_from=work_dirs/secondetr_SN_q900_l6/epoch_32.pth
