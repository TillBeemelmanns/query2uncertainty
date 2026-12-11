from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv import ops
from spconv.pytorch import SparseConv3d, SparseInverseConv3d, SubMConv3d
from torch import Tensor
from torch.nn.utils.parametrizations import spectral_norm as sn

from mmdet3d.models.detectors.mvx_two_stage import MVXTwoStageDetector
from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from mmdet3d.utils import OptConfigType
from projects.PETR.petr.utils import dbscan, dbscan_second

from .spconv_voxelize import SPConvVoxelization


@MODELS.register_module()
class SECONDETR(MVXTwoStageDetector):

    def __init__(self,
                 data_preprocessor: OptConfigType = None,
                 mc_dropout=False,
                 mc_dropout_fw_passes=None,
                 eps=1.0,
                 use_spectral_norm=False,
                 train_uq_branches=False,
                 **kwargs):
        pts_voxel_cfg = kwargs.pop('pts_voxel_layer', None)
        super(SECONDETR, self).__init__(**kwargs)

        self.mc_dropout = mc_dropout
        self.mc_dropout_fw_passes = mc_dropout_fw_passes
        self.mc_eps = eps

        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)
        
        self.use_spectral_norm = use_spectral_norm
        self.train_uq_branches = train_uq_branches
        
        if self.use_spectral_norm:
            for module in self.pts_middle_encoder.modules():
                if isinstance(module, (nn.Conv2d, SparseConv3d, SparseInverseConv3d,
                                       SubMConv3d, ops.sparse_conv.SubMConv3d,
                                       ops.SparseConv3d, ops.SparseInverseConv3d)):
                    sn(module)

            for module in self.pts_backbone.modules():
                if isinstance(module, (nn.Conv2d)):
                    sn(module)

            for module in self.pts_neck.modules():
                if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                    sn(module)

            for module in self.pts_bbox_head.shared_conv.modules():
                if isinstance(module, (nn.Conv2d)):
                    sn(module)

            # for module in self.pts_bbox_head.cls_branches.modules():
            #     if isinstance(module, (nn.Linear)):
            #         sn(module)
                    
            # for module in self.pts_bbox_head.reg_branches.modules():
            #     if isinstance(module, (nn.Linear)):
            #         sn(module)


    def extract_pts_feat(
            self,
            voxel_dict: Dict[str, Tensor],
            points: Optional[List[Tensor]] = None,
            img_feats: Optional[Sequence[Tensor]] = None,
            batch_input_metas: Optional[List[dict]] = None
    ) -> Sequence[Tensor]:
        """Extract features of points."""
        if not self.with_pts_bbox:
            return None
        if points is None:
            return None
        voxels, num_points, coors = self.voxelize(points)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        batch_size = coors[-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x

    @torch.no_grad()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        return voxels, num_points, coors_batch

    def init_weights(self):
        """Freeze all parameters except for the uq branches"""
        if self.train_uq_branches:
            for param in self.parameters():
                param.requires_grad = False

            for param in self.pts_bbox_head.uq_branches.parameters():
                param.requires_grad = True

    # Freeze Batch Norm Layers using .train()
    def train(self, mode=True):
        super(SECONDETR, self).train(mode)
        if self.train_uq_branches:
            from torch.nn.modules.batchnorm import _BatchNorm
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

    def loss(self, batch_inputs_dict: Dict[List, Tensor],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """
        Args:
            batch_inputs_dict (dict): The model input dict which include
                `imgs` keys.
                - imgs (torch.Tensor): Tensor of batched multi-view  images.
                    It has shape (B, N, C, H ,W)
            batch_data_samples (List[obj:`Det3DDataSample`]): The Data Samples
                It usually includes information such as `gt_instance_3d`.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.

        """
        # batch_input_metas = [item.metainfo for item in batch_data_samples]
        batch_gt_instances_3d = [item.gt_instances_3d for item in batch_data_samples]
        pts_feats = self.extract_feat(
            batch_inputs_dict, batch_gt_instances_3d)
        outs = self.pts_bbox_head(
            pts_feats, batch_gt_instances_3d, batch_inputs_dict, **kwargs)

        batch_gt_instances_3d = [
            item.gt_instances_3d for item in batch_data_samples
        ]
        loss_inputs = [batch_gt_instances_3d, outs]
        losses_pts = self.pts_bbox_head.loss_by_feat(*loss_inputs)

        return losses_pts

    # overwrites parent method
    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
        """Forward of testing.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                `imgs` keys.

                - imgs (torch.Tensor): Tensor of batched multi-view images.
                    It has shape (B, N, C, H ,W)
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input sample. Each Det3DDataSample usually contain
            'pred_instances_3d'. And the ``pred_instances_3d`` usually
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
                (num_instances, )
            - labels_3d (Tensor): Labels of bboxes, has a shape
                (num_instances, ).
            - bbox_3d (:obj:`BaseInstance3DBoxes`): Prediction of bboxes,
                contains a tensor with shape (num_instances, 9).
        """

        batch_input_metas = [item.metainfo for item in batch_data_samples]

        # Monte Carlo Dropout
        if self.mc_dropout:
            for m in self.modules():
               if m.__class__.__name__.startswith('Dropout'):
                       m.train()
            
            bbox_results_list = []
            for _ in range(self.mc_dropout_fw_passes):
                pts_feats = self.extract_feat(batch_inputs_dict, batch_input_metas)
                outs = self.pts_bbox_head(pts_feats, batch_input_metas, batch_inputs_dict, **kwargs)
                boxes_per_fw_pass = self.pts_bbox_head.predict_by_feat(
                    outs, batch_input_metas, **kwargs)
                bbox_results_list.append(boxes_per_fw_pass)
            results_list_3d = dbscan_second(bbox_results_list, self.mc_dropout_fw_passes, eps=self.mc_eps)
        else:
            pts_feats = self.extract_feat(batch_inputs_dict, batch_input_metas)
            outs = self.pts_bbox_head(pts_feats, batch_input_metas, batch_inputs_dict, **kwargs)

            results_list_3d = self.pts_bbox_head.predict_by_feat(
                outs, batch_input_metas, **kwargs)

        # change the bboxes' format
        detsamples = self.add_pred_to_datasample(batch_data_samples,
                                                 results_list_3d)
        return detsamples


@MODELS.register_module()
class SECONDETRDeepEnsembles(SECONDETR):
    """
    Class Implementation for evaluating the Deep Ensembles technique
    """
    def __init__(self,
                 data_preprocessor: OptConfigType = None,
                 model_pathes=None,
                 eps=1.0,
                 **kwargs):
        pts_voxel_cfg = kwargs.pop('pts_voxel_layer', None)
        super(SECONDETRDeepEnsembles, self).__init__(**kwargs)

        if pts_voxel_cfg:
            self.pts_voxel_layer = SPConvVoxelization(**pts_voxel_cfg)

        self.model_pathes = model_pathes
        self.eps = eps

        self.state_dicts = []
        for model_path in self.model_pathes:
            self.state_dicts.append(torch.load(model_path, map_location='cuda')['state_dict'])

    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
    
        batch_input_metas = [item.metainfo for item in batch_data_samples]
        bbox_results_list = []
        for state_dict in self.state_dicts:
            self.load_state_dict(state_dict, strict=False)
            pts_feats = self.extract_feat(batch_inputs_dict, batch_input_metas)
            outs = self.pts_bbox_head(pts_feats, batch_input_metas, batch_inputs_dict, **kwargs)
            #is the get bboxes
            model_bboxes = self.pts_bbox_head.predict_by_feat(
                outs, batch_input_metas, **kwargs)
            
            bbox_results_list.append(model_bboxes)
        
        results_list_3d = dbscan_second(bbox_results_list, len(self.state_dicts), eps=self.eps)
        # change the bboxes' format
        detsamples = self.add_pred_to_datasample(batch_data_samples,
                                                 results_list_3d)
        return detsamples



@MODELS.register_module()
class PointPillarsDETR(MVXTwoStageDetector):

    def __init__(self,
                 data_preprocessor: OptConfigType = None,
                 **kwargs):
        super(PointPillarsDETR, self).__init__(**kwargs, data_preprocessor=data_preprocessor)

    # def init_weights(self):
    #     """Initialize model weights."""
    #     super(PointPillarsDETR, self).init_weights()

    # def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
    #                           missing_keys, unexpected_keys, error_msgs):
    #     """load checkpoints."""

    #     convert_dict = {
    #         'backbone': 'pts_backbone',
    #         'neck': 'pts_neck',
    #         'voxel_encoder': 'pts_voxel_encoder',
    #     }
    #     state_dict_keys = list(state_dict.keys())
    #     for k in state_dict_keys:
    #         for ori_key, convert_key in convert_dict.items():
    #             if ori_key in k:
    #                 convert_key = k.replace(ori_key, convert_key)
    #                 state_dict[convert_key] = state_dict[k]
    #                 del state_dict[k]

    #     super(PointPillarsDETR, self)._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      proposals=None,
                      gt_bboxes_ignore=None):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            img (torch.Tensor optional): Images of each sample with shape
                (N, C, H, W). Defaults to None.
            proposals ([list[torch.Tensor], optional): Predicted proposals
                used for training Fast RCNN. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """

        img_feats, pts_feats = self.extract_feat(
            points, img=img, img_metas=img_metas)
        losses = dict()
        if pts_feats or img_feats:
            losses_pts = self.forward_pts_train(
                pts_feats,
                img_feats,
                gt_bboxes_3d,
                gt_labels_3d,
                img_metas,
                gt_bboxes_ignore)
            losses.update(losses_pts)
        return losses

    def forward_pts_train(self,
                          pts_feats,
                          img_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None):
        """Forward function for point cloud branch.

        Args:
            pts_feats (list[torch.Tensor]): Features of point cloud branch
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`]): Ground truth
                boxes for each sample.
            gt_labels_3d (list[torch.Tensor]): Ground truth labels for
                boxes of each sampole
            img_metas (list[dict]): Meta information of samples.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                boxes to be ignored. Defaults to None.

        Returns:
            dict: Losses of each branch.
        """
        if pts_feats is None:
            pts_feats = [None]
        if img_feats is None:
            img_feats = [None]
        outs = self.pts_bbox_head(pts_feats, img_feats, img_metas)
        loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs]
        losses = self.pts_bbox_head.loss(*loss_inputs)
        return losses

    
    
    # overwrites parent method
    def loss(self, batch_inputs_dict: Dict[List, Tensor],
             batch_data_samples: List[Det3DDataSample],
             **kwargs) -> List[Det3DDataSample]:
        """
        Args:
            batch_inputs_dict (dict): The model input dict which include
                `imgs` keys.
                - imgs (torch.Tensor): Tensor of batched multi-view  images.
                    It has shape (B, N, C, H ,W)
            batch_data_samples (List[obj:`Det3DDataSample`]): The Data Samples
                It usually includes information such as `gt_instance_3d`.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.

        """
        # batch_input_metas = [item.metainfo for item in batch_data_samples]
        batch_gt_instances_3d = [item.gt_instances_3d for item in batch_data_samples]
        pts_feats = self.extract_feat(
            batch_inputs_dict, batch_gt_instances_3d)
        outs = self.pts_bbox_head(
            pts_feats, batch_gt_instances_3d, batch_inputs_dict, **kwargs)

        batch_gt_instances_3d = [
            item.gt_instances_3d for item in batch_data_samples
        ]
        loss_inputs = [batch_gt_instances_3d, outs]
        losses_pts = self.pts_bbox_head.loss_by_feat(*loss_inputs)

        return losses_pts

    # overwrites parent method
    def predict(self, batch_inputs_dict: Dict[str, Optional[Tensor]],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> List[Det3DDataSample]:
        """Forward of testing.

        Args:
            batch_inputs_dict (dict): The model input dict which include
                `imgs` keys.

                - imgs (torch.Tensor): Tensor of batched multi-view images.
                    It has shape (B, N, C, H ,W)
            batch_data_samples (List[:obj:`Det3DDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance_3d`.

        Returns:
            list[:obj:`Det3DDataSample`]: Detection results of the
            input sample. Each Det3DDataSample usually contain
            'pred_instances_3d'. And the ``pred_instances_3d`` usually
            contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
                (num_instances, )
            - labels_3d (Tensor): Labels of bboxes, has a shape
                (num_instances, ).
            - bbox_3d (:obj:`BaseInstance3DBoxes`): Prediction of bboxes,
                contains a tensor with shape (num_instances, 9).
        """
        batch_input_metas = [item.metainfo for item in batch_data_samples]

        pts_feats = self.extract_feat(batch_inputs_dict, batch_input_metas)
        outs = self.pts_bbox_head(pts_feats, batch_input_metas, batch_inputs_dict, **kwargs)

        results_list_3d = self.pts_bbox_head.predict_by_feat(
            outs, batch_input_metas, **kwargs)

        # change the bboxes' format
        detsamples = self.add_pred_to_datasample(batch_data_samples,
                                                 results_list_3d)
        return detsamples

