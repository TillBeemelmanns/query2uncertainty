# Reproducing the results

Scripts to reproduce the pipelines of the paper for the camera detector PETR (VoVNet, 800x320,
`*_petr_*.sh`) and the LiDAR detector SECONDETR (`*_secondetr_*.sh`, see [SECONDETR](#secondetr)): a
spectral-normalized detector with a KL-divergence uncertainty head (KLUQ), and a feature density
model on its object queries — either a Normalizing Flow (NF) or a Gaussian Mixture Model (GMM) —
for epistemic uncertainty. The PETR steps are described first; SECONDETR follows the same steps.

Run all scripts from the repository root inside the Docker container:

```bash
bash docker/build.sh                                    # once: builds the image "query2uncertainty"
bash docker/run.sh /path/to/nuscenes /path/to/work_dirs # starts the container "query2uncertainty"
docker exec -it query2uncertainty bash                  # opens a shell in /query2uncertainty
bash scripts/00_petr_add_spectral_norm.sh
```

The image contains [MMDetection3D v1.4.0](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0) in `/opt/mmdetection3d`; this repository adds the PETR (`projects/PETR`) and SECONDETR (`projects/SECONDETR`) projects and the tools on top.

## Prerequisites

- **nuScenes** (v1.0-trainval) in `<nuscenes_dir>`, preprocessed once inside the container with
  `python /opt/mmdetection3d/tools/create_data.py nuscenes --root-path data/nuscenes --out-dir data/nuscenes --extra-tag nuscenes`.
- **Pretrained PETR** (VoVNet, 800x320, without spectral normalization) at
  `work_dirs/petr_vovnet_gridmask_p4_800x320normal/epoch_12.pth`. It and the outputs of steps 01-03 are on
  [Hugging Face](https://huggingface.co/TillBeemelmanns/query2uncertainty):
  `hf download TillBeemelmanns/query2uncertainty --local-dir <work_dir>`.

## Pipeline

| Script | Step | Input | Output (in `work_dirs/`) |
|---|---|---|---|
| `00_petr_add_spectral_norm.sh` | Rename the backbone / neck / `input_proj` weights to the spectral-norm parametrization | `petr_vovnet_gridmask_p4_800x320normal/epoch_12.pth` | `petr_vovnet_gridmask_p4_800x320normal/epoch_12_sn.pth` |
| `01_petr_sn_train.sh` | Train PETR with spectral normalization, 32 epochs, 4 GPUs x batch size 12 | `epoch_12_sn.pth` | `petr_vovnet_SN_gridmask_p4_800x320/epoch_32.pth` |
| `02_petr_sn_kluq_train.sh` | Add the KL-divergence head (`PETRHeadKLUQ`) and train only its UQ branches, 12 epochs, 1 GPU | `petr_vovnet_SN_gridmask_p4_800x320/epoch_32.pth` | `petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/epoch_12.pth` |

Then, for each density model (all outputs next to the KLUQ checkpoint in
`petr_head_kluq_vovnet_SN_gridmask_p4_800x320_v3/`):

| Normalizing Flow | GMM | Step | Output |
|---|---|---|---|
| `03_petr_sn_kluq_nf_train.sh` | `03_petr_sn_kluq_gmm_train.sh` | Fit one density per class on the features of matched train object queries (`tools/nf_fit.py`: 32 affine coupling layers, 60 epochs; `tools/gmm_fit.py`: mean + full covariance) | `train_nf_data_0.01.pt` / `train_gmm_data_0.01.pt`, `features_cache.pt` |
| `04_petr_sn_kluq_nf_benchmark.sh` | `04_petr_sn_kluq_gmm_benchmark.sh` | Inference speed per batch of 300 objects and per object | printed table |
| `05_petr_sn_kluq_nf_predict.sh` | `05_petr_sn_kluq_gmm_predict.sh` | Log density and normalized density of train / val object queries: plots and statistics | `nf_predict/`, `gmm_predict/` |
| `06_petr_sn_kluq_nf_explore.sh` | `06_petr_sn_kluq_gmm_explore.sh` | Camera crops of the val objects with the lowest / highest density, one figure per class | `nf_explore/`, `gmm_explore/` |

Scripts 04-06 only analyse the fitted model; the detector itself uses the density checkpoint
through its bbox coder (`NMSFreeCoderKLUQFeatureDensity` for the GMM, `NMSFreeCoderKLUQNF` for the NF).

## SECONDETR

The LiDAR detector SECONDETR (`projects/SECONDETR`) combines a sparse voxel encoder, the SECOND
backbone / FPN and a DETR-style transformer decoder with 900 queries. The scripts
mirror the PETR ones; all outputs are in `work_dirs/secondetr_head_kluq_SN_q900_l6/` except
those of steps 00 / 01.

| Script | Step | Input | Output (in `work_dirs/`) |
|---|---|---|---|
| `00_secondetr_add_spectral_norm.sh` | Rename the weights of all spectral-normalized convolutions (sparse middle encoder, backbone, neck, head `shared_conv`), taken from the SN model of the config (`tools/spectral_norm_from_config.py`) | `secondetr_q900_l6/epoch_24.pth` | `secondetr_q900_l6/epoch_24_sn.pth` |
| `01_secondetr_sn_train.sh` | Train SECONDETR with spectral normalization, 32 epochs, 2 GPUs x batch size 8 | `epoch_24_sn.pth` | `secondetr_SN_q900_l6/epoch_32.pth` |
| `02_secondetr_sn_kluq_train.sh` | Add the KL-divergence head (`SECONDETRHeadKLUQ`) and train only its UQ branches, 12 epochs, 1 GPU | `secondetr_SN_q900_l6/epoch_32.pth` | `secondetr_head_kluq_SN_q900_l6/epoch_12.pth` |
| `03_secondetr_sn_kluq_{nf,gmm}_train.sh` | Fit the densities as for PETR (NF: 16 affine coupling layers, 60 epochs) | KLUQ checkpoint | `train_nf_data_0.01.pt` / `train_gmm_data_0.01.pt`, `features_cache.pt` |
| `04`–`06_secondetr_sn_kluq_{nf,gmm}_*.sh` | Benchmark, predict, explore as for PETR | | `nf_predict/`, `gmm_predict/`, `nf_explore/`, `gmm_explore/` |

The base SECONDETR (input of 00) has the model of `projects/SECONDETR/configs/secondetr_q900_l6.py`;
the published checkpoint was trained from scratch for 24 epochs with CBGS (the config trains 32 epochs
without CBGS). It and all later outputs are on Hugging Face.

SECONDETR inference is not bit-wise deterministic: the test pipeline shuffles the points
(`PointShuffle`) and the voxelization keeps at most 10 points per voxel, and the sparse convolutions
on the GPU add small differences. mAP / NDS vary by about 1e-4 between runs.

## Density and normalization

For an object-query feature `z`, both models compute the mixture log density
`log q(z) = log sum_y p(z|y) p(y)` with the class prior `p(y)` from the train set, and normalize it
with train-set quantiles stored in the checkpoint: `clip((log q(z) - min) / (max - min), 0, 1)`
(NF: 0.1% / 99.9% quantiles, GMM: 0.25% / 99.9%). High density means a typical object, low density
means high epistemic uncertainty.

Object queries used for fitting and analysis (IoU threshold 0.01, `BboxOverlapsNearest3D`):

- **train**: predictions matched to a GT box of the same class (labelled with the GT class)
- **val**: predictions matched to any GT box (the per-class plots use the predicted class)

## Notes

- `features_cache.pt` is shared by `nf_fit.py` and `gmm_fit.py` and reused if present. Delete it
  when the detector checkpoint changes. The predict scripts cache the val features in
  `val_features_cache.pt` (first run ~7 min).
- The feature extraction uses the datasets with `test_mode=False` (needed for the GT boxes).
  In this mode mmengine replaces frames without any GT box by a random other frame, so repeated
  extractions differ slightly in the selected frames (not in the matching).
- `01_petr_sn_train.sh` uses 4 GPUs and `01_secondetr_sn_train.sh` 2 GPUs (`tools/dist_train.sh`); with
  fewer GPUs the effective batch size changes. All other scripts use a single GPU.
- Approximate runtimes on one RTX PRO 6000: feature extraction ~40 min (train + val), NF fit
  depends on the number of epochs, GMM fit a few minutes, scripts 04-06 about 1 min each with
  cached features.
