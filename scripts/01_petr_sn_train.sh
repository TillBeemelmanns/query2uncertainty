#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Train PETR with spectral normalization (use_spectral_norm=True) for 32 epochs on 4 GPUs
# (batch size 12 per GPU), starting from the converted checkpoint of 00_petr_add_spectral_norm.sh
# (load_from in the config: petr_vovnet_gridmask_p4_800x320normal/epoch_12_sn.pth).
# Output: work_dirs/petr_vovnet_SN_gridmask_p4_800x320/epoch_32.pth

bash tools/dist_train.sh \
projects/PETR/configs/petr_vovnet_SN_gridmask_p4_800x320.py \
4