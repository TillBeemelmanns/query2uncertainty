#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=0

# GMM density of train / val object queries (selected as in gmm_fit.py): plots + statistics.
# Train features: features_cache.pt next to the GMM checkpoint (created by 03_secondetr_sn_kluq_gmm_train.sh).
# Val features: extracted on the first run and cached in <work_dir>/val_features_cache.pt
# Output: <work_dir>/gmm_predict/{gmm_density.png,gmm_density.pdf,summary.csv,densities_*.csv}
CONFIG_PATH="projects/SECONDETR/configs/secondetr_head_kluq_SN_q900_l6_density_train_gmm.py"
WEIGHT_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/epoch_12.pth"
GMM_MODEL_PATH="work_dirs/secondetr_head_kluq_SN_q900_l6/train_gmm_data_0.01.pt"

python tools/gmm_predict.py $CONFIG_PATH $WEIGHT_PATH $GMM_MODEL_PATH --tp-threshold 0.01
