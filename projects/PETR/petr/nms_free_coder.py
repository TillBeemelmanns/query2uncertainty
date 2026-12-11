# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression

from mmdet.models.task_modules import BaseBBoxCoder

from mmdet3d.registry import TASK_UTILS
from projects.PETR.petr.nf_stacked import StackedNF
from projects.PETR.petr.utils import denormalize_bbox


@TASK_UTILS.register_module()
class NMSFreeCoderUQ(BaseBBoxCoder):
    """Bbox coder for NMS-free detector.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds):
        """Decode bboxes.

        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """

        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        denormalized_topk_bbox_preds = denormalize_bbox(all_bbox_preds[:, bbox_index, :], self.pc_range)
        final_box_preds = denormalized_topk_bbox_preds[-1, :, :]
        
        logits = logits[bbox_index, :]
        
        final_preds = labels[bbox_index]
        final_scores = scores

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
        if self.post_center_range is not None:
            post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            mask = (final_box_preds[..., :3] >=
                    post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <=
                     post_center_range[3:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            boxes3d_layer = denormalized_topk_bbox_preds[:, mask, :]
            scores = final_scores[mask]
            labels = final_preds[mask]
            logits = logits[mask]
            
            predictions_dict = {
                'bboxes': boxes3d,
                'bboxes_per_layer': boxes3d_layer,
                'scores': scores,
                'labels': labels,
                'logits': logits
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')

        return predictions_dict
    

    def decode(self, preds_dicts):
        """Decode bboxes.

        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']

        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                    all_cls_scores[:, i, :, :],
                    all_bbox_preds[:, i, :, :])
                )
        return predictions_list



@TASK_UTILS.register_module()
class NMSFreeCoderKLUQ(BaseBBoxCoder):
    """Bbox coder for NMS-free detector with KL UQ Head.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """
    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds, all_kluq_preds):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            all_kluq_preds (Tensor): Outputs from the uncertainty head, \
                shape [num_query, 3].
        Returns:
            list[dict]: Decoded boxes.
        """

        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        denormalized_topk_bbox_preds = denormalize_bbox(all_bbox_preds[:, bbox_index, :], self.pc_range)
        final_box_preds = denormalized_topk_bbox_preds[-1, :, :]
        
        logits = logits[bbox_index, :]

        all_kluq_preds = all_kluq_preds[-1, bbox_index, :]

        final_preds = labels[bbox_index]
        final_scores = scores

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold

        post_center_range = torch.tensor(
            self.post_center_range, device=scores.device)

        mask = (final_box_preds[..., :3] >=
                post_center_range[:3]).all(1)
        mask &= (final_box_preds[..., :3] <=
                 post_center_range[3:]).all(1)

        if self.score_threshold:
            mask &= thresh_mask

        boxes3d = final_box_preds[mask]
        boxes3d_kluq = all_kluq_preds[mask]
        scores = final_scores[mask]
        labels = final_preds[mask]
        logits = logits[mask]
        
        predictions_dict = {
            'bboxes': boxes3d,
            'bboxes_kluq': boxes3d_kluq,
            'scores': scores,
            'labels': labels,
            'logits': logits
        }
        return predictions_dict
    
    def decode(self, preds_dicts):
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_kluq_preds = preds_dicts['all_kluq_preds']
        
        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                    all_cls_scores[:, i, :, :],
                    all_bbox_preds[:, i, :, :],
                    all_kluq_preds[:, i, :, :])
                )
        return predictions_list



@TASK_UTILS.register_module()
class NMSFreeCoderFeatureDensity(BaseBBoxCoder):
    """Bbox coder for NMS-free detector with KL UQ Head.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """
    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10,
                 gmm_model_path=None,
                 ):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes
        
        gmm_model = torch.load(gmm_model_path, weights_only=False)  # pickled MultivariateNormal
        self.gmm = gmm_model['gmm']
        self.prior_log_prob = gmm_model['prior_log_prob']
        self.max_log_prob = gmm_model['max_log_prob']
        self.min_log_prob = gmm_model['min_log_prob']

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds, all_feature_vec):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            all_kluq_preds (Tensor): Outputs from the uncertainty head, \
                shape [num_query, 3].
        Returns:
            list[dict]: Decoded boxes.
        """
        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        all_bbox_preds = all_bbox_preds[-1, bbox_index, :]
        final_box_preds = denormalize_bbox(all_bbox_preds, self.pc_range)

        all_feature_vec = all_feature_vec[-1, bbox_index, :]
        logits = logits[bbox_index, :]

        final_preds = labels[bbox_index]
        final_scores = scores

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold

        post_center_range = torch.tensor(
            self.post_center_range, device=scores.device)

        mask = (final_box_preds[..., :3] >=
                post_center_range[:3]).all(1)
        mask &= (final_box_preds[..., :3] <=
                 post_center_range[3:]).all(1)

        if self.score_threshold:
            mask &= thresh_mask
        
        boxes3d = final_box_preds[mask]
        scores = final_scores[mask]
        labels = final_preds[mask]
        logits = logits[mask]
        
        if mask.any():
            # GMM feature density estimation
            feature = all_feature_vec[mask]
            
            log_prob = self.gmm.log_prob(feature[:, None, :].cpu())
        
            # log(z,y) + log(y)
            log_prob = log_prob + self.prior_log_prob
        
            # log q(z)
            feature_density = torch.logsumexp(log_prob, dim=-1)
        
            # Normalize feature_density based on train min and max
            feature_density_normalized = (feature_density - self.min_log_prob) \
                / (self.max_log_prob - self.min_log_prob)
            feature_density_normalized = torch.clamp(
                feature_density_normalized, 0., 1.)
        else:
            feature_density_normalized = torch.tensor([])
            feature = torch.tensor([])
        
        predictions_dict = {
            'bboxes': boxes3d,
            'feature_density': feature_density_normalized,
            'feature': feature,
            'scores': scores,
            'labels': labels,
            'logits': logits
        }
        return predictions_dict

    def decode(self, preds_dicts):
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_feature_vec = preds_dicts['all_feature_vec']
        
        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                    all_cls_scores[:, i, :, :],
                    all_bbox_preds[:, i, :, :],
                    all_feature_vec[:, i, :, :])
                )
        return predictions_list


@TASK_UTILS.register_module()
class NMSFreeCoderKLUQFeatureDensity(BaseBBoxCoder):
    """Bbox coder for NMS-free detector with KL UQ Head.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """
    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10,
                 gmm_model_path=None,
                 ):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes
        
        gmm_model = torch.load(gmm_model_path, weights_only=False)  # pickled MultivariateNormal
        self.gmm = gmm_model['gmm']
        self.prior_log_prob = gmm_model['prior_log_prob']
        self.max_log_prob = gmm_model['max_log_prob']
        self.min_log_prob = gmm_model['min_log_prob']

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds, all_feature_vec, all_kluq_preds):
        """Decode bboxes.
        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            all_kluq_preds (Tensor): Outputs from the uncertainty head, \
                shape [num_query, 3].
        Returns:
            list[dict]: Decoded boxes.
        """
        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        all_bbox_preds = all_bbox_preds[-1, bbox_index, :]
        final_box_preds = denormalize_bbox(all_bbox_preds, self.pc_range)

        all_feature_vec = all_feature_vec[-1, bbox_index, :]
        all_kluq_preds = all_kluq_preds[-1, bbox_index, :]
        logits = logits[bbox_index, :]

        final_preds = labels[bbox_index]
        final_scores = scores

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold

        post_center_range = torch.tensor(
            self.post_center_range, device=scores.device)

        mask = (final_box_preds[..., :3] >=
                post_center_range[:3]).all(1)
        mask &= (final_box_preds[..., :3] <=
                 post_center_range[3:]).all(1)

        if self.score_threshold:
            mask &= thresh_mask
        
        boxes3d = final_box_preds[mask]
        boxes3d_uq = all_kluq_preds[mask]
        scores = final_scores[mask]
        labels = final_preds[mask]
        logits = logits[mask]
        
        
        if mask.any():
            # GMM feature density estimation
            feature = all_feature_vec[mask]
            
            log_prob = self.gmm.log_prob(feature[:, None, :].cpu())
        
            # log(z,y) + log(y)
            log_prob = log_prob + self.prior_log_prob
        
            # log q(z)
            feature_density = torch.logsumexp(log_prob, dim=-1)
        
            # Normalize feature_density based on train min and max
            feature_density_normalized = (feature_density - self.min_log_prob) \
                / (self.max_log_prob - self.min_log_prob)
            feature_density_normalized = torch.clamp(
                feature_density_normalized, 0., 1.)
        else:
            feature_density_normalized = torch.tensor([])
            feature = torch.tensor([])
        
        predictions_dict = {
            'bboxes': boxes3d,
            'bboxes_kluq': boxes3d_uq,
            'feature_density': feature_density_normalized,
            'feature': feature,
            'scores': scores,
            'labels': labels,
            'logits': logits
        }
        return predictions_dict

    def decode(self, preds_dicts):
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_feature_vec = preds_dicts['all_feature_vec']
        all_kluq_preds = preds_dicts['all_kluq_preds']
        
        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                        all_cls_scores[:, i, :, :],
                        all_bbox_preds[:, i, :, :],
                        all_feature_vec[:, i, :, :],
                        all_kluq_preds[:, i, :, :]
                    )
                )
        return predictions_list





@TASK_UTILS.register_module()
class NMSFreeCoderKLUQNF(BaseBBoxCoder):
    """Bbox coder for NMS-free detector with Normalizing Flow Head.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
        num_classes (int): Number of classes.
        gmm_model_path (str): Path to the trained Normalizing Flow model data.
    """
    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10,
                 gmm_model_path=None,
                 ):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes
        
        # Load the Normalizing Flow model data
        nf_model_data = torch.load(gmm_model_path, weights_only=False)
        self.nf_models = nf_model_data['nf_models'].eval().cuda()
        self.nf_device = next(self.nf_models.parameters()).device
        self.prior_log_prob = nf_model_data['prior_log_prob'].to(self.nf_device)
        # All class flows evaluated together (same result as looping over self.nf_models, ~9x faster)
        self.stacked_nf = StackedNF(self.nf_models, self.prior_log_prob).to(self.nf_device)
        self.max_log_prob = nf_model_data['max_log_prob'].to(self.nf_device)
        self.min_log_prob = nf_model_data['min_log_prob'].to(self.nf_device)
        self.log_prob_range = (self.max_log_prob - self.min_log_prob).clamp_min(1e-6)

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds, all_feature_vec, all_kluq_preds):
        """Decode bboxes for a single sample.
        Args:
            all_cls_scores (Tensor): Classification scores from all decoder layers.
            all_bbox_preds (Tensor): Bounding box predictions from all decoder layers.
            all_feature_vec (Tensor): Feature vectors from all decoder layers.
            all_kluq_preds (Tensor): Uncertainty predictions from all decoder layers.

        Returns:
            dict: A dictionary containing the decoded predictions.
        """
        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        final_box_preds_normalized = all_bbox_preds[-1, bbox_index, :]
        final_box_preds = denormalize_bbox(final_box_preds_normalized, self.pc_range)

        feature_vecs = all_feature_vec[-1, bbox_index, :]
        kluq_preds = all_kluq_preds[-1, bbox_index, :]
        logits = logits[bbox_index, :]

        final_labels = labels[bbox_index]
        final_scores = scores

        # Apply score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold

        post_center_range = torch.tensor(
            self.post_center_range, device=scores.device)

        mask = (final_box_preds[..., :3] >= post_center_range[:3]).all(1)
        mask &= (final_box_preds[..., :3] <= post_center_range[3:]).all(1)

        if self.score_threshold:
            mask &= thresh_mask
        
        boxes3d = final_box_preds[mask]
        boxes3d_uq = kluq_preds[mask]
        scores = final_scores[mask]
        labels = final_labels[mask]
        logits = logits[mask]
        
        
        feature_dim = feature_vecs.shape[-1]
        feature_density_normalized = scores.new_empty((0,), dtype=final_scores.dtype)
        features = feature_vecs.new_empty((0, feature_dim))
        if mask.any():
            features = feature_vecs[mask]
            features_device = features.to(self.nf_device, non_blocking=True)

            with torch.no_grad():
                # log q(z) = log sum_y p(z|y) p(y)
                feature_density = self.stacked_nf(features_device)

            feature_density_normalized = (feature_density - self.min_log_prob) / self.log_prob_range
            feature_density_normalized = feature_density_normalized.clamp_(0.0, 1.0)
            feature_density_normalized = feature_density_normalized.to(scores.device)

        
        predictions_dict = {
            'bboxes': boxes3d,
            'bboxes_kluq': boxes3d_uq,
            'feature_density': feature_density_normalized,
            'feature': features,
            'scores': scores,
            'labels': labels,
            'logits': logits
        }
        return predictions_dict

    def decode(self, preds_dicts):
        """Decode bboxes for a batch of predictions.
        
        Args:
            preds_dicts (dict): A dictionary of prediction tensors.

        Returns:
            list[dict]: A list of decoded prediction dictionaries, one for each sample in the batch.
        """
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_feature_vec = preds_dicts['all_feature_vec']
        all_kluq_preds = preds_dicts['all_kluq_preds']
        
        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                        all_cls_scores[:, i, :, :],
                        all_bbox_preds[:, i, :, :],
                        all_feature_vec[:, i, :, :],
                        all_kluq_preds[:, i, :, :]
                    )
                )
        return predictions_list


@TASK_UTILS.register_module()
class NMSFreeCoderKLUQNFCalibrated(NMSFreeCoderKLUQNF):
    """Normalizing Flow coder with calibration."""

    DEFAULT_CLASS_NAMES = [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
        'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ]

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10,
                 gmm_model_path=None,
                 calibration_dir=None,
                 class_names=None):

        super().__init__(
            pc_range=pc_range,
            voxel_size=voxel_size,
            post_center_range=post_center_range,
            max_num=max_num,
            score_threshold=score_threshold,
            num_classes=num_classes,
            gmm_model_path=gmm_model_path,
        )
        self.calibration_dir = calibration_dir
        self.class_names = class_names or self.DEFAULT_CLASS_NAMES
        self.cls_calibrators = self._load_classification_calibrators()
        self.reg_calibrators = self._load_regression_calibrators()
        self.min_variance = 1e-4
        self.min_kappa = 1e-3

    def _load_classification_calibrators(self):
        if not self.calibration_dir:
            return None
        cls_dir = os.path.join(self.calibration_dir, 'uq_cls_calib')
        if not os.path.isdir(cls_dir):
            return None

        calibrators = [None] * self.num_classes
        for idx, class_name in enumerate(self.class_names):
            calib_path = os.path.join(cls_dir, f"{class_name}_calibration.json")
            if not os.path.isfile(calib_path):
                continue
            with open(calib_path, 'r') as f:
                calib_data = json.load(f)
            params = calib_data.get('nll_ir_density')
            if not params:
                continue

            ir = IsotonicRegression(y_min=0., y_max=1., out_of_bounds='clip', increasing=True)
            ir.X_min_ = params['ir_X_min_']
            ir.X_max_ = params['ir_X_max_']
            ir.X_thresholds_ = np.array(params['ir_X_thresholds_'])
            ir.y_thresholds_ = np.array(params['ir_y_thresholds_'])
            ir._build_f(ir.X_thresholds_, ir.y_thresholds_)

            calibrators[idx] = {
                'scaler_mean': np.array(params['scaler_mean_']),
                'scaler_scale': np.array(params['scaler_scale_']),
                'w_score': params['w_score'],
                'w_density': params['w_density'],
                'bias': params['bias'],
                'ir': ir
            }
        return calibrators

    def _load_regression_calibrators(self):
        if not self.calibration_dir:
            return None
        reg_dir = os.path.join(self.calibration_dir, 'uq_reg_calib')
        if not os.path.isdir(reg_dir):
            return None

        calibrators = [None] * self.num_classes
        for idx, class_name in enumerate(self.class_names):
            calib_path = os.path.join(reg_dir, f"{class_name}_calibration.json")
            if not os.path.isfile(calib_path):
                continue
            with open(calib_path, 'r') as f:
                calib_data = json.load(f)

            center_base = calib_data.get('nll_cov_affine_scaling', {}).get('params')
            center_density = calib_data.get('nll_bounded_additive_correction', {}).get('params')
            size_base = calib_data.get('nll_box_size_affine_scaling', {}).get('params')
            size_density = calib_data.get('nll_bounded_additive_correction_size', {}).get('params')
            yaw_base = calib_data.get('nll_yaw_affine_scaling', {}).get('params')
            yaw_density = calib_data.get('nll_bounded_additive_correction_yaw', {}).get('params')

            if not (center_base and center_density and size_base and size_density and yaw_base and yaw_density):
                continue

            calibrators[idx] = {
                'center_base': np.array(center_base, dtype=np.float64),
                'center_density': np.array(center_density, dtype=np.float64),
                'size_base': np.array(size_base, dtype=np.float64),
                'size_density': np.array(size_density, dtype=np.float64),
                'yaw_base': np.array(yaw_base, dtype=np.float64),
                'yaw_density': np.array(yaw_density, dtype=np.float64),
                'mean_density': calib_data.get('train_mean_log_prob_normalized', 0.0)
            }
        return calibrators

    def decode_single(self, all_cls_scores, all_bbox_preds, all_feature_vec, all_kluq_preds):
        predictions = super().decode_single(
            all_cls_scores, all_bbox_preds, all_feature_vec, all_kluq_preds
        )
        predictions = self._apply_classification_calibration(predictions)
        predictions = self._apply_regression_calibration(predictions)
        return predictions

    def _apply_classification_calibration(self, predictions):
        if not self.cls_calibrators:
            return predictions
        scores = predictions['scores']
        labels = predictions['labels']
        densities = predictions.get('feature_density')
        if scores.numel() == 0 or densities is None or densities.numel() == 0:
            return predictions

        device = scores.device
        scores_np = scores.detach().cpu().numpy()
        densities_np = densities.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()

        calibrated_scores = scores_np.copy()
        unique_labels = np.unique(labels_np)
        for class_idx in unique_labels:
            if class_idx >= len(self.cls_calibrators):
                continue
            calibrator = self.cls_calibrators[class_idx]
            if calibrator is None:
                continue
            mask = labels_np == class_idx
            feats = np.stack([scores_np[mask], densities_np[mask]], axis=1)
            feats_scaled = (feats - calibrator['scaler_mean']) / calibrator['scaler_scale']
            combined = (
                calibrator['w_score'] * feats_scaled[:, 0] +
                calibrator['w_density'] * feats_scaled[:, 1] +
                calibrator['bias']
            )
            calibrated = calibrator['ir'].predict(combined)
            calibrated_scores[mask] = np.clip(calibrated, 0.0, 1.0)

        predictions['scores'] = torch.from_numpy(calibrated_scores).to(device=device, dtype=scores.dtype)
        return predictions

    @staticmethod
    def _center_calibration(vars_diag, rel_density, base_params, density_params, max_corr=0.20, min_variance=1e-4):
        sx, sy, sz, bx_aff, by_aff, bz_aff = base_params
        scale_sq = np.array([sx ** 2, sy ** 2, sz ** 2])
        bias = np.array([bx_aff, by_aff, bz_aff])
        base = vars_diag * scale_sq + bias

        ax, bx_density, ay, by_density, az, bz_density = density_params
        unbounded = np.stack([
            ax * rel_density + bx_density,
            ay * rel_density + by_density,
            az * rel_density + bz_density
        ], axis=1)
        correction_pct = np.tanh(unbounded)
        max_abs = max_corr * base
        corrected = base + max_abs * correction_pct
        return np.maximum(corrected, min_variance)

    @staticmethod
    def _size_calibration(vars_diag, rel_density, base_params, density_params, max_corr=0.25, min_variance=1e-4):
        sl, sw, sh, bl_aff, bw_aff, bh_aff = base_params
        scale_sq = np.array([sl ** 2, sw ** 2, sh ** 2])
        bias = np.array([bl_aff, bw_aff, bh_aff])
        base = vars_diag * scale_sq + bias

        al, bl_density, aw, bw_density, ah, bh_density = density_params
        unbounded = np.stack([
            al * rel_density + bl_density,
            aw * rel_density + bw_density,
            ah * rel_density + bh_density
        ], axis=1)
        correction_pct = np.tanh(unbounded)
        max_abs = max_corr * base
        corrected = base + max_abs * correction_pct
        return np.maximum(corrected, min_variance)

    @staticmethod
    def _yaw_calibration(kappas, rel_density, base_params, density_params, max_corr=0.25, min_kappa=1e-3):
        s_affine, b_affine = base_params
        base = kappas * s_affine + b_affine
        s_density, b_density = density_params
        unbounded = s_density * rel_density + b_density
        corr_pct = np.tanh(unbounded)
        max_abs = max_corr * base
        corrected = base - max_abs * corr_pct
        return np.clip(corrected, min_kappa, None)

    def _apply_regression_calibration(self, predictions):
        if not self.reg_calibrators:
            return predictions

        boxes_uq = predictions['bboxes_kluq']
        labels = predictions['labels']
        densities = predictions.get('feature_density')

        if boxes_uq.numel() == 0 or densities is None or densities.numel() == 0:
            return predictions

        device = boxes_uq.device
        boxes_np = boxes_uq.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        densities_np = densities.detach().cpu().numpy()

        unique_labels = np.unique(labels_np)
        for class_idx in unique_labels:
            if class_idx >= len(self.reg_calibrators):
                continue
            calibrator = self.reg_calibrators[class_idx]
            if calibrator is None:
                continue

            mask = labels_np == class_idx
            if not np.any(mask):
                continue

            subset = boxes_np[mask]
            center_var = np.exp(subset[:, 0:3])
            size_var = np.exp(subset[:, 3:6])
            yaw_kappa = np.exp(-subset[:, 6])
            rel_density = calibrator['mean_density'] - densities_np[mask]

            center_cal = self._center_calibration(
                center_var, rel_density,
                calibrator['center_base'], calibrator['center_density'],
                max_corr=0.20, min_variance=self.min_variance
            )
            size_cal = self._size_calibration(
                size_var, rel_density,
                calibrator['size_base'], calibrator['size_density'],
                max_corr=0.25, min_variance=self.min_variance
            )
            yaw_cal = self._yaw_calibration(
                yaw_kappa, rel_density,
                calibrator['yaw_base'], calibrator['yaw_density'],
                max_corr=0.25, min_kappa=self.min_kappa
            )

            subset[:, 0:3] = np.log(center_cal)
            subset[:, 3:6] = np.log(size_cal)
            subset[:, 6] = -np.log(yaw_cal)
            boxes_np[mask] = subset

        predictions['bboxes_kluq'] = torch.from_numpy(boxes_np).to(device=device, dtype=boxes_uq.dtype)
        return predictions


@TASK_UTILS.register_module()
class NMSFreeCoderFeature(BaseBBoxCoder):
    """Bbox coder for NMS-free detector with KL UQ Head.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """
    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10,
                 ):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds, all_feature_vec):
        """Decode bboxes.

        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
            all_kluq_preds (Tensor): Outputs from the uncertainty head, \
                shape [num_query, 3].
        Returns:
            list[dict]: Decoded boxes.
        """

        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        all_bbox_preds = all_bbox_preds[-1, bbox_index, :]
        final_box_preds = denormalize_bbox(all_bbox_preds, self.pc_range)

        all_feature_vec = all_feature_vec[-1, bbox_index, :]
        logits = logits[bbox_index, :]

        final_preds = labels[bbox_index]
        final_scores = scores

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
        if self.post_center_range is not None:
            post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            
            mask = (final_box_preds[..., :3] >=
                    post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <=
                     post_center_range[3:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask
            
            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            labels = final_preds[mask]
            logits = logits[mask]
            feature = all_feature_vec[mask]
            
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'logits': logits,
                'feature': feature
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')

        return predictions_dict


    def decode(self, preds_dicts):
        """Decode bboxes.

        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_feature_vec = preds_dicts['all_feature_vec']
        
        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                    all_cls_scores[:, i, :, :],
                    all_bbox_preds[:, i, :, :],
                    all_feature_vec[:, i, :, :])
                )
        return predictions_list



@TASK_UTILS.register_module()
class NMSFreeCoderKLUQFeature(BaseBBoxCoder):
    """Bbox coder for NMS-free detector with KL UQ Head and feature output.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        num_classes (int): Number of classes. Default: 10.
    """
    def __init__(self,
                    pc_range,
                    voxel_size=None,
                    post_center_range=None,
                    max_num=100,
                    score_threshold=None,
                    num_classes=10,
                    ):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, all_cls_scores, all_bbox_preds, all_feature_vec, all_kluq_preds):
        """Decode bboxes.
        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [num_layers, num_query, cls_out_channels].
            all_bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_layers, num_query, 9].
            all_feature_vec (Tensor): Outputs from the feature head, \
                shape [num_layers, num_query, feature_dim].
            all_kluq_preds (Tensor): Outputs from the uncertainty head, \
                shape [num_layers, num_query, 3].
        Returns:
            list[dict]: Decoded boxes.
        """
        logits = all_cls_scores[-1]
        
        cls_scores = logits.sigmoid()
        scores, labels = cls_scores.max(dim=-1)
        scores, bbox_index = scores.topk(self.max_num)
        
        # Select topk predictions from the last layer
        final_bbox_preds_normalized = all_bbox_preds[-1, bbox_index, :]
        final_box_preds = denormalize_bbox(final_bbox_preds_normalized, self.pc_range)

        final_feature_vec = all_feature_vec[-1, bbox_index, :]
        final_uq_preds = all_kluq_preds[-1, bbox_index, :]
        final_logits = logits[bbox_index, :]

        final_preds_labels = labels[bbox_index] # Corrected: use labels from max operation
        final_scores_values = scores # Corrected: use scores from topk operation

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores_values > self.score_threshold
        else:
            thresh_mask = torch.ones_like(final_scores_values, dtype=torch.bool)
        post_center_range = torch.tensor(
            self.post_center_range, device=scores.device)

        mask = (final_box_preds[..., :3] >=
                post_center_range[:3]).all(1)
        mask &= (final_box_preds[..., :3] <=
                 post_center_range[3:]).all(1)
        
        mask &= thresh_mask
        
        boxes3d = final_box_preds[mask]
        boxes3d_uq = final_uq_preds[mask]
        scores_out = final_scores_values[mask]
        labels_out = final_preds_labels[mask]
        logits_out = final_logits[mask]
        feature_out = final_feature_vec[mask]
        
        predictions_dict = {
            'bboxes': boxes3d,
            'bboxes_kluq': boxes3d_uq,
            'feature': feature_out,
            'scores': scores_out,
            'labels': labels_out,
            'logits': logits_out
        }
        return predictions_dict

    def decode(self, preds_dicts):
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_feature_vec = preds_dicts['all_feature_vec']
        all_kluq_preds = preds_dicts['all_kluq_preds']
        
        batch_size = all_cls_scores.size()[1]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(
                        all_cls_scores[:, i, :, :],
                        all_bbox_preds[:, i, :, :],
                        all_feature_vec[:, i, :, :],
                        all_kluq_preds[:, i, :, :]
                    )
                )
        return predictions_list


@TASK_UTILS.register_module()
class NMSFreeCoder(BaseBBoxCoder):
    """Bbox coder for NMS-free detector.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, cls_scores, bbox_preds):
        """Decode bboxes.

        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num

        cls_scores_sigmoid = cls_scores.sigmoid()

        scores, indexes = cls_scores_sigmoid.view(-1).topk(max_num)
        labels = indexes % self.num_classes
        bbox_index = indexes // self.num_classes
        bbox_preds = bbox_preds[bbox_index]

        final_box_preds = denormalize_bbox(bbox_preds, self.pc_range)
        final_scores = scores
        final_preds = labels

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
        if self.post_center_range is not None:
            post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)
            mask = (final_box_preds[..., :3] >=
                    post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <=
                     post_center_range[3:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            labels = final_preds[mask]
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels,
                'logits': cls_scores
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict

    def decode(self, preds_dicts):
        """Decode bboxes.

        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]

        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(all_cls_scores[i], all_bbox_preds[i]))
        return predictions_list


@TASK_UTILS.register_module()
class NMSFreeClsCoder(BaseBBoxCoder):
    """Bbox coder for NMS-free detector.

    Args:
        pc_range (list[float]): Range of point cloud.
        post_center_range (list[float]): Limit of the center.
            Default: None.
        max_num (int): Max number to be kept. Default: 100.
        score_threshold (float): Threshold to filter boxes based on score.
            Default: None.
        code_size (int): Code size of bboxes. Default: 9
    """

    def __init__(self,
                 pc_range,
                 voxel_size=None,
                 post_center_range=None,
                 max_num=100,
                 score_threshold=None,
                 num_classes=10):

        self.pc_range = pc_range
        self.voxel_size = voxel_size
        self.post_center_range = post_center_range
        self.max_num = max_num
        self.score_threshold = score_threshold
        self.num_classes = num_classes

    def encode(self):
        pass

    def decode_single(self, cls_scores, bbox_preds):
        """Decode bboxes.

        Args:
            cls_scores (Tensor): Outputs from the classification head, \
                shape [num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            bbox_preds (Tensor): Outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        max_num = self.max_num

        # cls_scores = cls_scores.sigmoid()
        # scores, indexes = cls_scores.view(-1).topk(max_num)
        # labels = indexes % self.num_classes
        # bbox_index = indexes // self.num_classes
        # bbox_preds = bbox_preds[bbox_index]

        cls_scores, labels = F.softmax(cls_scores, dim=-1)[..., :-1].max(-1)
        scores, indexes = cls_scores.view(-1).topk(max_num)
        labels = labels[indexes]
        bbox_preds = bbox_preds[indexes]

        final_box_preds = denormalize_bbox(bbox_preds, self.pc_range)
        final_scores = scores
        final_preds = labels

        # use score threshold
        if self.score_threshold is not None:
            thresh_mask = final_scores > self.score_threshold
        if self.post_center_range is not None:
            post_center_range = torch.tensor(
                self.post_center_range, device=scores.device)

            mask = (final_box_preds[..., :3] >=
                    post_center_range[:3]).all(1)
            mask &= (final_box_preds[..., :3] <=
                     post_center_range[3:]).all(1)

            if self.score_threshold:
                mask &= thresh_mask

            boxes3d = final_box_preds[mask]
            scores = final_scores[mask]
            labels = final_preds[mask]
            predictions_dict = {
                'bboxes': boxes3d,
                'scores': scores,
                'labels': labels
            }

        else:
            raise NotImplementedError(
                'Need to reorganize output as a batch, only '
                'support post_center_range is not None for now!')
        return predictions_dict

    def decode(self, preds_dicts):
        """Decode bboxes.

        Args:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, rot_sine, rot_cosine, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        Returns:
            list[dict]: Decoded boxes.
        """
        all_cls_scores = preds_dicts['all_cls_scores'][-1]
        all_bbox_preds = preds_dicts['all_bbox_preds'][-1]

        batch_size = all_cls_scores.size()[0]
        predictions_list = []
        for i in range(batch_size):
            predictions_list.append(
                self.decode_single(all_cls_scores[i], all_bbox_preds[i]))
        return predictions_list
