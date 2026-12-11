#!/usr/bin/env bash

# Convert a trained PETR checkpoint (without spectral normalization) into the
# parametrization used with use_spectral_norm=True: conv / linear weights of the image
# backbone, neck and input_proj are renamed to *.parametrizations.weight.original.
# The output is the load_from of 01_petr_sn_train.sh.
python tools/spectral_norm_to_weights.py \
--input_path work_dirs/petr_vovnet_gridmask_p4_800x320normal/epoch_12.pth \
--output_path work_dirs/petr_vovnet_gridmask_p4_800x320normal/epoch_12_sn.pth
