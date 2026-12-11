#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Config used for feature extraction (spectral-norm PETR with KLUQ head, no train augmentation)
CONFIG_PATH="projects/PETR/configs/petr_head_kluq_vovnet_gridmask_p4_800x320_density_train_gmm.py"
WEIGHT_PATH="work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/epoch_12.pth"
IOU_THRESHOLD=0.01

# Fit one Gaussian per class (mean + full covariance) on the matched object-query features.
# Outputs are written next to WEIGHT_PATH:
#   features_cache.pt            (extracted features, shared with nf_fit.py; reused if present)
#   train_gmm_data_<thr>.pt      (fitted GMM, used by the GMM density coders)
#   *_uncertainty_*.png          (train/val uncertainty histograms)
python tools/gmm_fit.py \
$CONFIG_PATH \
$WEIGHT_PATH \
$IOU_THRESHOLD
