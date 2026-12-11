#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# Benchmark NF inference speed (per-class loop vs. stacked flows) on cached val features.
# Requires features_cache.pt next to the NF checkpoint (created by 03_secondetr_sn_kluq_nf_train.sh).
NF_MODEL_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/train_nf_data_0.01.pt"

python tools/nf_benchmark.py \
$NF_MODEL_PATH \
--batch-size 300 \
--fp16
