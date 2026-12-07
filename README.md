<div align="center">

# Query2Uncertainty: Robust Uncertainty Quantification and Calibration for 3D Object Detection under Distribution Shift

**CVPR 2026**

Till Beemelmanns<sup>1</sup>, Alexey Nekrasov<sup>2</sup>, Stefan Vilceanu<sup>1</sup>, Jonas Steinhaus<sup>1</sup>, Timo Woopen<sup>1</sup>, Bastian Leibe<sup>2</sup>, Lutz Eckstein<sup>1</sup>

<sup>1</sup>Institute for Automotive Engineering, RWTH Aachen University<br>
<sup>2</sup>Computer Vision Institute, RWTH Aachen University

[![arXiv](https://img.shields.io/badge/arXiv-2605.05328-b31b1b.svg)](https://arxiv.org/abs/2605.05328)
[![Conference](https://img.shields.io/badge/CVPR-2026-1565C0.svg)](https://openaccess.thecvf.com/content/CVPR2026/html/Beemelmanns_Query2Uncertainty_Robust_Uncertainty_Quantification_and_Calibration_for_3D_Object_Detection_CVPR_2026_paper.html)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://tillbeemelmanns.github.io/query2uncertainty/)
[![Video](https://img.shields.io/badge/YouTube-Video-red.svg?logo=youtube)](https://www.youtube.com/watch?v=T6Kw_-2f01A)
[![Demo](https://img.shields.io/badge/YouTube-Inference%20Example-red.svg?logo=youtube)](https://www.youtube.com/watch?v=zslsOI4uy8w)

<img src="assets/teaser.png" alt="Query2Uncertainty teaser figure" width="100%">

</div>

> **🚧 Code coming soon.** This is the official repository of Query2Uncertainty.

## Abstract

Reliable uncertainty estimation for 3D object detection is critical for deploying safe autonomous systems, yet modern detectors remain poorly calibrated, especially under distribution shifts. Although post-hoc calibration methods address this issue and provide improved calibration for in-distribution tests, they fail to adapt in distribution-shifted scenarios. In this work, we address this issue and introduce a density-aware calibration method that couples post-hoc calibrators with the feature density of latent object queries from DETR-style 3D object detectors. These queries form a compact, location and class-aware feature, ideal for density estimation, allowing our approach to adjust model confidences in distribution-shift scenarios. By fitting a density estimator on these query features, our approach jointly recalibrates both classification and bounding box regression uncertainties. On both a multi-view camera and LiDAR-based detector, our approach consistently outperforms standard post-hoc methods in both in-distribution and distribution-shifted scenarios.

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
