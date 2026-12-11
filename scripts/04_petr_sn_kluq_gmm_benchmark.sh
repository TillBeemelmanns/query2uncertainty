#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Benchmark GMM inference speed (CPU as in the detector vs. GPU / CUDA graph) on cached val features.
# Requires features_cache.pt next to the GMM checkpoint (created by 03_petr_sn_kluq_gmm_train.sh).
GMM_MODEL_PATH="work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/train_gmm_data_0.01.pt"

python tools/gmm_benchmark.py \
$GMM_MODEL_PATH \
--batch-size 300
