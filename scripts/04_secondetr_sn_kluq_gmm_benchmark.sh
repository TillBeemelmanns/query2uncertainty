#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Benchmark GMM inference speed (CPU as in the detector vs. GPU / CUDA graph) on cached val features.
# Requires features_cache.pt next to the GMM checkpoint (created by 03_secondetr_sn_kluq_gmm_train.sh).
GMM_MODEL_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/train_gmm_data_0.01.pt"

python tools/gmm_benchmark.py \
$GMM_MODEL_PATH \
--batch-size 300
