#!/usr/bin/env bash

# Convert a trained SECONDETR checkpoint (without spectral normalization, same model as
# projects/SECONDETR/configs/secondetr_q900_l6.py) into the
# parametrization used with use_spectral_norm=True. The renamed weights are taken from the
# spectral-norm model of the SN config (sparse middle encoder, backbone, neck, head shared_conv).
# The output is the load_from of 01_secondetr_sn_train.sh. The published base checkpoint
# (Hugging Face) was trained for 24 epochs with CBGS; the architecture is the same.
python tools/spectral_norm_from_config.py \
projects/SECONDETR/configs/secondetr_SN_q900_l6.py \
work_dirs/secondetr_q900_l6/epoch_24.pth \
work_dirs/secondetr_q900_l6/epoch_24_sn.pth
