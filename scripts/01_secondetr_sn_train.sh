#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES=0,1

# Train SECONDETR with spectral normalization (use_spectral_norm=True) for 32 epochs on 2 GPUs
# (batch size 8 per GPU), starting from the converted checkpoint of 00_secondetr_add_spectral_norm.sh
# (load_from in the config: secondetr_q900_l6/epoch_24_sn.pth).
# Output: work_dirs/secondetr_SN_q900_l6/epoch_32.pth

bash tools/dist_train.sh \
projects/SECONDETR/configs/secondetr_SN_q900_l6.py \
2
