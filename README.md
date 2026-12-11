<div align="center">

# Query2Uncertainty: Robust Uncertainty Quantification and Calibration for 3D Object Detection under Distribution Shift

**CVPR 2026**

Till Beemelmanns<sup>1</sup>, Alexey Nekrasov<sup>2</sup>, Stefan Vilceanu<sup>1</sup>, Jonas Steinhaus<sup>1</sup>, Timo Woopen<sup>1</sup>, Bastian Leibe<sup>2</sup>, Lutz Eckstein<sup>1</sup>

<sup>1</sup>Institute for Automotive Engineering, RWTH Aachen University<br>
<sup>2</sup>Computer Vision Institute, RWTH Aachen University

[![arXiv](https://img.shields.io/badge/arXiv-2605.05328-b31b1b.svg)](https://arxiv.org/abs/2605.05328)
[![Conference](https://img.shields.io/badge/CVPR-2026-1565C0.svg)](https://openaccess.thecvf.com/content/CVPR2026/html/Beemelmanns_Query2Uncertainty_Robust_Uncertainty_Quantification_and_Calibration_for_3D_Object_Detection_CVPR_2026_paper.html)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/TillBeemelmanns/query2uncertainty)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://tillbeemelmanns.github.io/query2uncertainty/)
[![Video](https://img.shields.io/badge/YouTube-Video-red.svg?logo=youtube)](https://www.youtube.com/watch?v=T6Kw_-2f01A)
[![Demo](https://img.shields.io/badge/YouTube-Inference%20Example-red.svg?logo=youtube)](https://www.youtube.com/watch?v=zslsOI4uy8w)

<img src="assets/teaser.png" alt="Query2Uncertainty teaser figure" width="100%">

</div>

> This is the official repository of Query2Uncertainty. The code is released step by step:
> currently the PETR (camera) and SECONDETR (LiDAR) training and the feature density models
> (Normalizing Flow and GMM); the calibration follows.

## Abstract

Reliable uncertainty estimation for 3D object detection is critical for deploying safe autonomous systems, yet modern detectors remain poorly calibrated, especially under distribution shifts. Although post-hoc calibration methods address this issue and provide improved calibration for in-distribution tests, they fail to adapt in distribution-shifted scenarios. In this work, we address this issue and introduce a density-aware calibration method that couples post-hoc calibrators with the feature density of latent object queries from DETR-style 3D object detectors. These queries form a compact, location and class-aware feature, ideal for density estimation, allowing our approach to adjust model confidences in distribution-shift scenarios. By fitting a density estimator on these query features, our approach jointly recalibrates both classification and bounding box regression uncertainties. On both a multi-view camera and LiDAR-based detector, our approach consistently outperforms standard post-hoc methods in both in-distribution and distribution-shifted scenarios.

## What does low feature density look like?

Every object query of a DETR-style detector ends in a 256-d feature. A Normalizing Flow, fitted on the
features of the train-set detections, measures how *familiar* a new feature is: its log-density, normalized
to [0, 1] with the range seen on the train set. A low density means the detector has seen few similar
objects during training, so its prediction carries high epistemic uncertainty.

<img src="assets/nf_density_gallery.jpg" alt="Camera crops of PETR detections with the lowest and highest normalized feature density per class" width="100%">

In (b), each row shows the three true-positive PETR detections of one class with the lowest (left) and highest (right)
density on nuScenes val (one object per scene, 3D IoU ≥ 0.3 with the ground truth). The badge is the
normalized density, the number at the bottom right the distance to the ego vehicle. Low-density objects are
typically occluded (the car behind a pole, the bus behind a barrier), truncated, in crowds or in unusual
situations (a worker in front of a truck), or far away. High-density objects are fully visible at typical
distances and viewpoints. Panel (a) shows the density of all detections; the triangles mark where the examples of (b) sit.

<img src="assets/nf_density_factors.png" alt="Normalized feature density versus distance and versus detector confidence" width="100%">

The density drops with distance for every class. It is also lower for the closest objects, likely because they
are often only partly visible in the camera. It correlates only moderately with the detector's confidence
(Spearman ρ = 0.42): a confident detection can still have an unfamiliar feature. This is the extra
information that the density-aware calibration uses.

The figures are made with [tools/nf_readme_figure.py](tools/nf_readme_figure.py), from the outputs of steps `02` and `03`:

```bash
python tools/nf_readme_figure.py \
  projects/PETR/configs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320_density_train_gmm.py \
  work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320/epoch_12.pth \
  work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320/train_nf_data_0.01.pt
```

## Getting started

The pipeline runs in Docker on top of [MMDetection3D v1.4.0](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0).
Details for every step are in [scripts/README.md](scripts/README.md).

**1. Build the image and start the container**

```bash
bash docker/build.sh                                     # image "query2uncertainty"
bash docker/run.sh /path/to/nuscenes /path/to/work_dirs  # container "query2uncertainty"
docker exec -it query2uncertainty bash                   # shell in /query2uncertainty
```

**2. Set up nuScenes**

Download [nuScenes](https://www.nuscenes.org/nuscenes#download) v1.0-trainval (`samples`, `sweeps`, `maps`,
`v1.0-trainval`) into `/path/to/nuscenes` and create the info files once inside the container:

```bash
python /opt/mmdetection3d/tools/create_data.py nuscenes \
    --root-path data/nuscenes --out-dir data/nuscenes --extra-tag nuscenes
```

**3. Download the checkpoints** from [Hugging Face](https://huggingface.co/TillBeemelmanns/query2uncertainty)
(on the host, into the work dir mounted as `work_dirs/`):

```bash
hf download TillBeemelmanns/query2uncertainty --local-dir /path/to/work_dirs
```

This gives, for PETR and SECONDETR, the spectral-normalized detector (output of `01`), the KLUQ checkpoint
(output of `02`), the NF / GMM density models and the object-query feature cache (output of `03`, 1.5 GB each,
read by `04` / `05`), plus the pretrained PETR and SECONDETR (input of `00`), so you can start at any step.
To only evaluate, run `python /opt/mmdetection3d/tools/test.py <config> <checkpoint>` with
`projects/PETR/configs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320.py work_dirs/petr_head_kluq_vovnet_SN_gridmask_p4_800x320/epoch_12.pth` (PETR) or
`projects/SECONDETR/configs/secondetr_head_kluq_SN_q900_l6.py work_dirs/secondetr_head_kluq_SN_q900_l6/epoch_12.pth` (SECONDETR).

**4. Run the scripts** (from the repository root inside the container)

| Step | Scripts (`<det>` = `petr` or `secondetr`) | GPUs |
|---|---|---|
| Spectral-normalized detector | `00_<det>_add_spectral_norm.sh`, `01_<det>_sn_train.sh` | PETR 4, SECONDETR 2 |
| KL-divergence uncertainty head | `02_<det>_sn_kluq_train.sh` | 1 |
| Feature density: fit | `03_<det>_sn_kluq_nf_train.sh`, `03_<det>_sn_kluq_gmm_train.sh` | 1 |
| Feature density: benchmark, predict, explore | `04`–`06_<det>_sn_kluq_{nf,gmm}_*.sh` | 1 |

```bash
bash scripts/00_petr_add_spectral_norm.sh
bash scripts/01_petr_sn_train.sh
# ...
bash scripts/06_petr_sn_kluq_gmm_explore.sh
```

**Expected results** (nuScenes val, IoU threshold 0.01 for matching object queries)

| | PETR | SECONDETR |
|---|---|---|
| Detector + KLUQ head (`02`), mAP / NDS (score threshold 0.05) | 0.384 / 0.450 | 0.544 / 0.637 |
| NF: mean normalized density train / val (`05`) | 0.510 / 0.431 | 0.488 / 0.389 |
| GMM: mean normalized density train / val (`05`) | 0.789 / 0.715 | 0.707 / 0.614 |
| NF inference, 300 queries (`04`, RTX PRO 6000): per-class loop / stacked (FP32) | 14.3 ms / 1.6 ms | 7.3 ms / 0.8 ms |
| GMM inference, 300 queries (`04`, RTX PRO 6000): CPU / GPU (CUDA graph) | 0.5 ms / 0.18 ms | 0.5 ms / 0.18 ms |

The densities vary slightly between runs (see the notes in [scripts/README.md](scripts/README.md)).

## Roadmap

- [x] PETR with spectral normalization and KL-divergence uncertainty head
- [x] Feature density models on the object queries: Normalizing Flow and GMM (fit, benchmark, analysis)
- [x] SECONDETR (LiDAR, SECOND backbone + DETR-style decoder) detector with spectral normalization, KL-divergence uncertainty head and feature density
- [x] Pretrained checkpoints (PETR, SECONDETR, KLUQ heads, NF / GMM) on [Hugging Face](https://huggingface.co/TillBeemelmanns/query2uncertainty)
- [ ] Density-aware calibration of classification and bounding box regression uncertainties
- [ ] Calibration evaluation on nuScenes (uncertainty metrics)
- [ ] Evaluation under distribution shift ([MultiCorrupt](https://github.com/ika-rwth-aachen/MultiCorrupt))

## Related work

Check out our related work:

- [**MultiCorrupt**](https://github.com/ika-rwth-aachen/MultiCorrupt): A Multi-Modal Robustness Dataset and Benchmark of LiDAR-Camera Fusion for 3D Object Detection (IV 2024). Corruption benchmark used for the distribution-shift experiments.
- [**OCCUQ**](https://github.com/ika-rwth-aachen/OCCUQ): Exploring Efficient Uncertainty Quantification for 3D Occupancy Prediction (ICRA 2025). Feature density (GMM) based uncertainty for 3D occupancy prediction.

## License and acknowledgements

This project is released under the [Apache 2.0 license](LICENSE).

We thank [OpenMMLab](https://github.com/open-mmlab) for [MMDetection3D](https://github.com/open-mmlab/mmdetection3d),
[MMDetection](https://github.com/open-mmlab/mmdetection), [MMCV](https://github.com/open-mmlab/mmcv) and
[MMEngine](https://github.com/open-mmlab/mmengine), on which this code is built. Our PETR implementation extends the
PETR project of MMDetection3D, which is based on [PETR](https://github.com/megvii-research/PETR) and
[DETR3D](https://github.com/WangYueFt/detr3d). SECONDETR builds on the [SECOND](https://github.com/traveller59/second.pytorch) backbone and the sparse convolutions of
[spconv](https://github.com/traveller59/spconv). The original copyright notices are kept in the file headers.

## Citation

```bibtex
@InProceedings{Beemelmanns_2026_CVPR,
    author    = {Beemelmanns, Till and Nekrasov, Alexey and Vilceanu, Stefan and Steinhaus, Jonas and Woopen, Timo and Leibe, Bastian and Eckstein, Lutz},
    title     = {Query2Uncertainty: Robust Uncertainty Quantification and Calibration for 3D Object Detection under Distribution Shift},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {4677-4686}
}
```
