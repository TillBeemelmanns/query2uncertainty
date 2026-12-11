#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Config used for feature extraction (spectral-norm SECONDETR with KLUQ head, no train augmentation)
CONFIG_PATH="projects/SECONDETR/configs/secondetr_head_kluq_SN_q900_l6_density_train_gmm.py"
WEIGHT_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/epoch_12.pth"
IOU_THRESHOLD=0.01

# Fit one Normalizing Flow per class on the matched object-query features.
# Outputs are written next to WEIGHT_PATH:
#   features_cache.pt            (extracted features; reused if present, delete to re-extract)
#   train_nf_data_<thr>.pt       (fitted NF models, used by NMSFreeCoderKLUQNF)
#   *_uncertainty_*.png          (train/val uncertainty histograms)
python tools/nf_fit.py \
$CONFIG_PATH \
$WEIGHT_PATH \
$IOU_THRESHOLD \
--num-layers 16 \
--epochs 60
