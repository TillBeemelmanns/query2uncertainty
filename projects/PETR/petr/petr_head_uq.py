# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions

from mmcv.cnn import Conv2d, Linear

from mmdet.models.layers import NormedLinear
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.utils.memory import cast_tensor_type
from mmdet.models.utils import multi_apply

from mmdet3d.structures.bbox_3d.utils import limit_period

from mmdet3d.registry import MODELS, TASK_UTILS
from projects.PETR.petr.petr_head import PETRHead, pos2posemb3d
from projects.PETR.petr.utils import normalize_bbox



def covariance_output_to_cholesky(pred_bbox_cov, event_size):
    """
    Transforms predicted log-variance (and optional covariance) parameters into a
    lower-triangular Cholesky factor that can be consumed by MultivariateNormal.
    """
    if pred_bbox_cov.size(-1) < event_size:
        raise ValueError(
            f"Expected at least {event_size} covariance parameters, "
            f"got {pred_bbox_cov.size(-1)}."
        )

    diag_log_vars = pred_bbox_cov[..., :event_size]
    diag_scale = torch.exp(0.5 * diag_log_vars)
    scale_tril = torch.diag_embed(diag_scale)

    num_lower_params = pred_bbox_cov.size(-1) - event_size
    if num_lower_params > 0:
        tril_indices = torch.tril_indices(
            row=event_size,
            col=event_size,
            offset=-1,
            device=pred_bbox_cov.device,
        )
        lower_params = pred_bbox_cov[..., event_size:event_size + num_lower_params]
        scale_tril[..., tril_indices[0], tril_indices[1]] = lower_params

    return scale_tril

@MODELS.register_module()
class PETRHeadKLUQ(PETRHead):
    """Implements the DETR transformer head. See `paper: End-to-End Object
    Detection with Transformers.

    <https://arxiv.org/pdf/2005.12872>`_ for details.
    Args:
        num_classes (int): Number of categories excluding the background.
        in_channels (int): Number of channels in the input feature map.
        num_query (int): Number of query in Transformer.
        num_reg_fcs (int, optional): Number of fully-connected layers used in
            `FFN`, which is then used for the regression head. Default 2.
        transformer (obj:`mmcv.ConfigDict`|dict): Config for transformer.
            Default: None.
        sync_cls_avg_factor (bool): Whether to sync the avg_factor of
            all ranks. Default to False.
        positional_encoding (obj:`mmcv.ConfigDict`|dict):
            Config for position encoding.
        loss_cls (obj:`mmcv.ConfigDict`|dict): Config of the
            classification loss. Default `CrossEntropyLoss`.
        loss_bbox (obj:`mmcv.ConfigDict`|dict): Config of the
            regression loss. Default `L1Loss`.
        loss_iou (obj:`mmcv.ConfigDict`|dict): Config of the
            regression iou loss. Default `GIoULoss`.
        tran_cfg (obj:`mmcv.ConfigDict`|dict): Training config of
            transformer head.
        test_cfg (obj:`mmcv.ConfigDict`|dict): Testing config of
            transformer head.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """
    _version = 2

    def __init__(self,
                 num_classes,
                 in_channels,
                 num_query=100,
                 num_reg_fcs=2,
                 transformer=None,
                 sync_cls_avg_factor=False,
                 positional_encoding=dict(
                     type='SinePositionalEncoding',
                     num_feats=128,
                     normalize=True),
                 code_weights=None,
                 bbox_coder=None,
                 loss_cls=dict(
                    type='mmdet.FocalLoss',
                    use_sigmoid=True,
                    gamma=2.0,
                    alpha=0.25,
                    loss_weight=2.0),
                 loss_bbox=dict(type='L1Loss', loss_weight=5.0),
                 loss_iou=dict(type='GIoULoss', loss_weight=2.0),
                 train_cfg=dict(
                     assigner=dict(
                         type='HungarianAssigner',
                         cls_cost=dict(type='ClassificationCost', weight=1.),
                         reg_cost=dict(type='BBoxL1Cost', weight=5.0),
                         iou_cost=dict(
                             type='IoUCost', iou_mode='giou', weight=2.0))),
                 test_cfg=dict(max_per_img=100),
                 with_position=True,
                 with_multiview=False,
                 depth_step=0.8,
                 depth_num=64,
                 LID=False,
                 depth_start=1,
                 position_range=[-65, -65, -8.0, 65, 65, 8.0],
                 init_cfg=None,
                 normedlinear=False,
                 **kwargs):
        # NOTE here use `AnchorFreeHead` instead of `TransformerHead`,
        # since it brings inconvenience when the initialization of
        # `AnchorFreeHead` is called.
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']
        else:
            self.code_size = 10
        if code_weights is not None:
            self.code_weights = code_weights
        else:
            self.code_weights = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2
            ]
        self.code_weights = self.code_weights[:self.code_size]
        self.bg_cls_weight = 0
        self.sync_cls_avg_factor = sync_cls_avg_factor
        class_weight = loss_cls.get('class_weight', None)
        if class_weight is not None and (self.__class__ is PETRHead):
            assert isinstance(class_weight, float), 'Expected ' \
                'class_weight to have type float. Found ' \
                f'{type(class_weight)}.'
            # NOTE following the official DETR rep0, bg_cls_weight means
            # relative classification weight of the no-object class.
            bg_cls_weight = loss_cls.get('bg_cls_weight', class_weight)
            assert isinstance(bg_cls_weight, float), 'Expected ' \
                'bg_cls_weight to have type float. Found ' \
                f'{type(bg_cls_weight)}.'
            class_weight = torch.ones(num_classes + 1) * class_weight
            # set background class as the last indice
            class_weight[num_classes] = bg_cls_weight
            loss_cls.update({'class_weight': class_weight})
            if 'bg_cls_weight' in loss_cls:
                loss_cls.pop('bg_cls_weight')
            self.bg_cls_weight = bg_cls_weight

        if train_cfg:
            assert 'assigner' in train_cfg, 'assigner should be provided '\
                'when train_cfg is set.'
            assigner = train_cfg['assigner']
            assert loss_cls['loss_weight'] == assigner['cls_cost']['weight'], \
                'The classification weight for loss and matcher should be' \
                'exactly the same.'
            assert loss_bbox['loss_weight'] == assigner['reg_cost'][
                'weight'], 'The regression L1 weight for loss and matcher ' \
                'should be exactly the same.'
            # assert loss_iou['loss_weight'] == assigner['iou_cost'][
            #   'weight'], \
            # 'The regression iou weight for loss and matcher should be' \
            # 'exactly the same.'
            self.assigner = TASK_UTILS.build(assigner)
            # DETR sampling=False, so use PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            self.sampler = TASK_UTILS.build(sampler_cfg)

        self.num_query = num_query
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_reg_fcs = num_reg_fcs
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.fp16_enabled = False
        self.embed_dims = 256
        self.depth_step = depth_step
        self.depth_num = depth_num
        self.position_dim = 3 * self.depth_num
        self.position_range = position_range
        self.LID = LID
        self.depth_start = depth_start
        self.position_level = 0
        self.with_position = with_position
        self.with_multiview = with_multiview
        assert 'num_feats' in positional_encoding
        num_feats = positional_encoding['num_feats']
        assert num_feats * 2 == self.embed_dims, 'embed_dims should' \
            f' be exactly 2 times of num_feats. Found {self.embed_dims}' \
            f' and {num_feats}.'
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.num_pred = 6
        self.normedlinear = normedlinear
        super(PETRHead, self).__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            bbox_coder=bbox_coder,
            init_cfg=init_cfg)

        self.loss_cls = MODELS.build(loss_cls)
        self.loss_bbox = MODELS.build(loss_bbox)
        self.loss_iou = MODELS.build(loss_iou)

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1
        # self.activate = build_activation_layer(self.act_cfg)
        # if self.with_multiview or not self.with_position:
        #     self.positional_encoding = build_positional_encoding(
        #         positional_encoding)
        self.positional_encoding = TASK_UTILS.build(positional_encoding)
        self.transformer = MODELS.build(transformer)
        self.code_weights = nn.Parameter(
            torch.tensor(self.code_weights, requires_grad=False),
            requires_grad=False)
        self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.pc_range = self.bbox_coder.pc_range
        self._init_layers()

    def _init_layers(self):
        """Initialize layers of the transformer head."""
        if self.with_position:
            self.input_proj = Conv2d(
                self.in_channels, self.embed_dims, kernel_size=1)
        else:
            self.input_proj = Conv2d(
                self.in_channels, self.embed_dims, kernel_size=1)

        cls_branch = []
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))
            cls_branch.append(nn.LayerNorm(self.embed_dims))
            cls_branch.append(nn.ReLU(inplace=True))
        if self.normedlinear:
            cls_branch.append(
                NormedLinear(self.embed_dims, self.cls_out_channels))
        else:
            cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))
        fc_cls = nn.Sequential(*cls_branch)

        reg_branch = []
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))
            reg_branch.append(nn.ReLU())
        reg_branch.append(Linear(self.embed_dims, self.code_size))
        reg_branch = nn.Sequential(*reg_branch)

        uq_branch = []
        for _ in range(self.num_reg_fcs):
            uq_branch.append(Linear(self.embed_dims, self.embed_dims))
            uq_branch.append(nn.ReLU())
        uq_branch.append(Linear(self.embed_dims, 7))  # xyz + hwl + angular
        uq_branch = nn.Sequential(*uq_branch)

        self.cls_branches = nn.ModuleList(
            [fc_cls for _ in range(self.num_pred)])
        self.reg_branches = nn.ModuleList(
            [reg_branch for _ in range(self.num_pred)])
        self.uq_branches = nn.ModuleList(
            [uq_branch for _ in range(self.num_pred)])

        if self.with_multiview:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(
                    self.embed_dims * 3 // 2,
                    self.embed_dims * 4,
                    kernel_size=1,
                    stride=1,
                    padding=0),
                nn.ReLU(),
                nn.Conv2d(
                    self.embed_dims * 4,
                    self.embed_dims,
                    kernel_size=1,
                    stride=1,
                    padding=0),
            )
        else:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(
                    self.embed_dims,
                    self.embed_dims,
                    kernel_size=1,
                    stride=1,
                    padding=0),
                nn.ReLU(),
                nn.Conv2d(
                    self.embed_dims,
                    self.embed_dims,
                    kernel_size=1,
                    stride=1,
                    padding=0),
            )

        if self.with_position:
            self.position_encoder = nn.Sequential(
                nn.Conv2d(
                    self.position_dim,
                    self.embed_dims * 4,
                    kernel_size=1,
                    stride=1,
                    padding=0),
                nn.ReLU(),
                nn.Conv2d(
                    self.embed_dims * 4,
                    self.embed_dims,
                    kernel_size=1,
                    stride=1,
                    padding=0),
            )

        self.reference_points = nn.Embedding(self.num_query, 3)
        self.query_embedding = nn.Sequential(
            nn.Linear(self.embed_dims * 3 // 2, self.embed_dims),
            nn.ReLU(),
            nn.Linear(self.embed_dims, self.embed_dims),
        )


    def forward(self, mlvl_feats, img_metas):
        """Forward function.

        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        mlvl_feats = cast_tensor_type(mlvl_feats, dst_type=torch.float32)
        x = mlvl_feats[0]
        batch_size, num_cams = x.size(0), x.size(1)
        input_img_h, input_img_w = img_metas[0]['pad_shape']
        masks = x.new_ones((batch_size, num_cams, input_img_h, input_img_w))
        for img_id in range(batch_size):
            for cam_id in range(num_cams):
                img_h, img_w = img_metas[img_id]['img_shape'][cam_id]
                masks[img_id, cam_id, :img_h, :img_w] = 0
        x = self.input_proj(x.flatten(0, 1))
        x = x.view(batch_size, num_cams, *x.shape[-3:])
        # interpolate masks to have the same spatial shape with x
        masks = F.interpolate(masks, size=x.shape[-2:]).to(torch.bool)

        if self.with_position:
            coords_position_embeding, _ = self.position_embeding(
                mlvl_feats, img_metas, masks)
            pos_embed = coords_position_embeding
            if self.with_multiview:
                sin_embed = self.positional_encoding(masks)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0, 1)).view(
                    x.size())
                pos_embed = pos_embed + sin_embed
            else:
                pos_embeds = []
                for i in range(num_cams):
                    xy_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(xy_embed.unsqueeze(1))
                sin_embed = torch.cat(pos_embeds, 1)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0, 1)).view(
                    x.size())
                pos_embed = pos_embed + sin_embed
        else:
            if self.with_multiview:
                pos_embed = self.positional_encoding(masks)
                pos_embed = self.adapt_pos3d(pos_embed.flatten(0, 1)).view(
                    x.size())
            else:
                pos_embeds = []
                for i in range(num_cams):
                    pos_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(pos_embed.unsqueeze(1))
                pos_embed = torch.cat(pos_embeds, 1)

        reference_points = self.reference_points.weight
        query_embeds = self.query_embedding(pos2posemb3d(reference_points))
        reference_points = reference_points.unsqueeze(0).repeat(
            batch_size, 1, 1)  # .sigmoid()

        outs_dec, _ = self.transformer(x, masks, query_embeds, pos_embed,
                                       self.reg_branches)
        outs_dec = torch.nan_to_num(outs_dec)
        outputs_classes = []
        outputs_coords = []
        outputs_kluqs = []
        for lvl in range(outs_dec.shape[0]):
            reference = inverse_sigmoid(reference_points.clone())
            assert reference.shape[-1] == 3
            outputs_class = self.cls_branches[lvl](outs_dec[lvl]).to(torch.float32)
            tmp = self.reg_branches[lvl](outs_dec[lvl]).to(torch.float32)
            outputs_kluq = self.uq_branches[lvl](outs_dec[lvl]).to(torch.float32)

            tmp[..., 0:2] += reference[..., 0:2]
            tmp[..., 0:2] = tmp[..., 0:2].sigmoid()
            tmp[..., 4:5] += reference[..., 2:3]
            tmp[..., 4:5] = tmp[..., 4:5].sigmoid()

            outputs_coord = tmp
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
            outputs_kluqs.append(outputs_kluq)

        all_cls_scores = torch.stack(outputs_classes)
        all_bbox_preds = torch.stack(outputs_coords)
        all_kluq_preds = torch.stack(outputs_kluqs)

        all_bbox_preds[..., 0:1] = (
            all_bbox_preds[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) +
            self.pc_range[0])
        all_bbox_preds[..., 1:2] = (
            all_bbox_preds[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) +
            self.pc_range[1])
        all_bbox_preds[..., 4:5] = (
            all_bbox_preds[..., 4:5] * (self.pc_range[5] - self.pc_range[2]) +
            self.pc_range[2])

        outs = {
            'all_cls_scores': all_cls_scores,
            'all_bbox_preds': all_bbox_preds,
            'all_kluq_preds': all_kluq_preds,
            'all_feature_vec': outs_dec,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
        }
        return outs


    def loss_by_feat_single(self,
                            cls_scores,
                            bbox_preds,
                            kluq_preds,
                            gt_bboxes_list,
                            gt_labels_list,
                            gt_bboxes_ignore_list=None):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.

        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images. Shape [bs, num_query, cls_out_channels].
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate (cx, cy, w, h) and
                shape [bs, num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in
                [tl_x, tl_y, br_x,loss_by_feat_single br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs
                from a single decoder layer.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           gt_bboxes_list, gt_labels_list,
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg, pos_inds_list) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        # if self.sync_cls_avg_factor:
        #     cls_avg_factor = reduce_mean(
        #         cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        # num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        num_total_pos = torch.clamp(num_total_pos, min=1).item()

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
            bbox_preds[isnotnan, :10],
            normalized_bbox_targets[isnotnan, :10],
            bbox_weights[isnotnan, :10],
            avg_factor=num_total_pos
        )

        kluq_preds = kluq_preds.reshape(-1, kluq_preds.size(-1))
        loss_kluq_xyz = self.loss_uq_xyz_nll(
            bbox_preds[isnotnan, :10],
            kluq_preds[isnotnan, 0:3],
            normalized_bbox_targets[isnotnan, :10],
            weight=1.0,
            avg_factor=num_total_pos
        )
        
        loss_kluq_lwh = self.loss_uq_lwh_nll(
            bbox_preds[isnotnan, :10],
            kluq_preds[isnotnan, 3:6],
            normalized_bbox_targets[isnotnan, :10],
            weight=1.0,
            avg_factor=num_total_pos
        )
        
        loss_kluq_angular = self.loss_uq_angular_nll(
            bbox_preds[isnotnan, :10],
            kluq_preds[isnotnan, 6:7],
            normalized_bbox_targets[isnotnan, :10],
            lambda_V=0.001,
            s0=1,
            weight=1.0,
            avg_factor=num_total_pos
        )

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_kluq_xyz = torch.nan_to_num(loss_kluq_xyz)
        loss_kluq_lwh = torch.nan_to_num(loss_kluq_lwh)
        loss_kluq_angular = torch.nan_to_num(loss_kluq_angular)

        return loss_cls, loss_bbox, loss_kluq_xyz, loss_kluq_lwh, loss_kluq_angular

    @staticmethod
    def loss_uq_xyz_nll(pred, uq, target, weight=0.25, avg_factor=1.0):
        """ 
        Computes the Gaussian Negative Log-Likelihood (NLL) loss for bounding
        box dimensions (x, y, z) to facilitate uncertainty estimation.
        
        The loss for a single dimension is derived from the Gaussian NLL:
        L = 0.5 * ( (x_pred - x_gt)^2 / sigma^2 + log(sigma^2) )
        with
        uq = log(sigma^2)
        => sigma^2 = exp(uq)
        """
        x_diff = pred[..., 0:1] - target[..., 0:1]
        y_diff = pred[..., 1:2] - target[..., 1:2]
        z_diff = pred[..., 4:5] - target[..., 4:5]
        
        xyz_diff = torch.cat((x_diff, y_diff, z_diff), dim=-1)
        
        loss = 0.5 * (xyz_diff.square() * torch.exp(-uq) + uq)
        
        return (loss.sum() / avg_factor) * weight

    @staticmethod
    def loss_uq_lwh_nll(pred, uq, target, weight=0.25, avg_factor=1.0):
        """
        Computes the Gaussian Negative Log-Likelihood (NLL) loss for bounding
        box dimensions (l, w, h) to facilitate uncertainty estimation.
    
        The l, w, h predictions and targets are in log-space and are exponentiated
        before the difference is computed.
    
        The loss for a single dimension is derived from the Gaussian NLL:
        L = 0.5 * ( (x_pred - x_gt)^2 / sigma^2 + log(sigma^2) )
        with
        uq = log(sigma^2)
        => sigma^2 = exp(uq)
        """
        l_diff = pred[..., 2:3].exp() - target[..., 2:3].exp()
        w_diff  = pred[..., 3:4].exp() - target[..., 3:4].exp()
        h_diff = pred[..., 5:6].exp() - target[..., 5:6].exp()
        
        lwh_diff = torch.cat((l_diff, w_diff, h_diff), dim=-1)
        
        loss = 0.5 * (lwh_diff.square() * torch.exp(-uq) + uq)
        
        return (loss.sum() / avg_factor) * weight

    @staticmethod
    def loss_uq_angular_nll(pred, uq, target, lambda_V=0.001, s0=1, weight=0.25, avg_factor=1.0):
        """
        KL Divergence loss for angular uncertainty estimation via von-Mises distribution
        s:= -log(kappa) <=> kappa = exp(-s)
        L = log(I0(kappa)) - kappa * cos(phi - phi_t) + lambda_V * ELU(s - s0)
        <=> L = log(I0E(kappa)*exp(kappa)) - kappa * cos(phi - phi_t) + lambda_V * ELU(s - s0)
        <=> L = log(I0E(kappa)) + kappa - kappa * cos(phi - phi_t) + lambda_V * ELU(s - s0)
        """
        pred_sine = pred[..., 6:7]
        pred_cosine = pred[..., 7:8]
        pred_yaw = torch.atan2(pred_sine, pred_cosine)
        pred_yaw = -pred_yaw - np.pi / 2
        pred_yaw = limit_period(pred_yaw, period=np.pi * 2)
        
        target_sine = target[..., 6:7]
        target_cosine = target[..., 7:8]
        target_yaw = torch.atan2(target_sine, target_cosine)
        target_yaw = -target_yaw - np.pi / 2
        target_yaw = limit_period(target_yaw, period=np.pi * 2)
        
        diff = pred_yaw - target_yaw
        
        # torch.abs(torch.cos(diff)) leads to bad results
        cos_diff = torch.cos(diff)
        
        kappa = torch.exp(-uq)
        loss = torch.log(torch.special.i0e(kappa)) + kappa - kappa * cos_diff + lambda_V * F.elu(uq-s0)

        return (loss.sum() / avg_factor) * weight


    def loss_by_feat(self,
                     gt_bboxes_list,
                     gt_labels_list,
                     preds_dicts,
                     gt_bboxes_ignore=None):
        """"Loss function.
        Args:
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            preds_dicts:
                all_cls_scores (Tensor): Classification score of all
                    decoder layers, has shape
                    [nb_dec, bs, num_query, cls_out_channels].
                all_bbox_preds (Tensor): Sigmoid regression
                    outputs of all decode layers. Each is a 4D-tensor with
                    normalized coordinate format (cx, cy, w, h) and shape
                    [nb_dec, bs, num_query, 4].
                enc_cls_scores (Tensor): Classification scores of
                    points on encode feature map , has shape
                    (N, h*w, num_classes). Only be passed when as_two_stage is
                    True, otherwise is None.
                enc_bbox_preds (Tensor): Regression results of each points
                    on the encode feature map, has shape (N, h*w, 4). Only be
                    passed when as_two_stage is True, otherwise is None.
            gt_bboxes_ignore (list[Tensor], optional): Bounding boxes
                which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_kluq_preds = preds_dicts['all_kluq_preds']

        num_dec_layers = len(all_cls_scores)
        device = gt_labels_list[0].device

        gt_bboxes_list = [
            torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
                      dim=1).to(device) for gt_bboxes in gt_bboxes_list
        ]
        
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [[gt_labels_list] for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [gt_bboxes_ignore for _ in range(num_dec_layers)]

        losses_cls, losses_bbox, losses_kl_xyz, losses_kl_lwh, losses_kl_angular = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores,
            all_bbox_preds,
            all_kluq_preds,
            all_gt_bboxes_list,
            all_gt_labels_list,
            all_gt_bboxes_ignore_list
        )

        loss_dict = dict()

        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_kl_xyz'] = losses_kl_xyz[-1]
        loss_dict['loss_kl_lwh'] = losses_kl_lwh[-1]
        loss_dict['loss_kl_angular'] = losses_kl_angular[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_kl_xyz_i, loss_kl_lwh_i, loss_kl_angular_i in \
            zip(losses_cls[:-1], losses_bbox[:-1], losses_kl_xyz[:-1], losses_kl_lwh[:-1],losses_kl_angular[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_kl_xyz'] = loss_kl_xyz_i
            loss_dict[f'd{num_dec_layer}.loss_kl_lwh'] = loss_kl_lwh_i
            loss_dict[f'd{num_dec_layer}.loss_kl_angular'] = loss_kl_angular_i
            num_dec_layer += 1

        return loss_dict

    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """Generate bboxes from bbox head predictions.

        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.
        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)

        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            
            scores = preds['scores']
            labels = preds['labels']
            
            bboxes_3d_kluq = torch.zeros_like(preds['bboxes_kluq'])
            
            # uncertainty on x, y, z via Gaussian distribution with sigma^2 = exp(s)
            bboxes_3d_kluq[..., 0:3] = torch.exp(preds['bboxes_kluq'][..., 0:3])
            
            # uncertainty on l, w, h via Gaussian distribution with sigma^2 = exp(s)
            bboxes_3d_kluq[..., 3:6] = torch.exp(preds['bboxes_kluq'][..., 3:6])
            
            # angular uncertainty on yaw via von-Mises distribution with kappa = exp(-s)
            bboxes_3d_kluq[..., 6:7] = torch.exp(-preds['bboxes_kluq'][..., 6:7])
            
            result_dict = dict(
                bboxes_3d=bboxes.cpu(),
                bboxes_3d_kluq=bboxes_3d_kluq.cpu(),
                scores_3d=scores.cpu(),
                labels_3d=labels.cpu(),
            )
            
            if 'feature_density' in preds:
                result_dict['feature_density'] = preds['feature_density'].cpu()

            if 'logits' in preds:
                result_dict['logits'] = preds['logits'].cpu()
            
            if 'feature' in preds:
                result_dict['feature'] = preds['feature'].cpu()
            
            ret_list.append(result_dict)

        return ret_list


@MODELS.register_module()
class PETRHeadEnergy(PETRHeadKLUQ):
    """
    Implements the PETR transformer head but uses Energy Score for uncertainty-based
    bounding box regression loss instead of Negative Log-Likelihood (NLL) or
    Kullback-Leibler divergence. This approach is based on the paper "Estimating
    and Evaluating Regression Predictive Uncertainty in Deep Object Detectors".

    The energy score is a proper scoring rule that is calculated using Monte Carlo
    sampling from the predicted distribution.

    Args:
        bbox_cov_num_samples (int): The number of Monte Carlo samples to use for
            estimating the energy score. Defaults to 10.
    """

    def __init__(self, *args, bbox_cov_num_samples=1000, **kwargs):
        super(PETRHeadEnergy, self).__init__(*args, **kwargs)
        self.bbox_cov_num_samples = bbox_cov_num_samples

    def loss_by_feat_single(self,
                            cls_scores,
                            bbox_preds,
                            kluq_preds, # Note: this now represents params for energy score
                            gt_bboxes_list,
                            gt_labels_list,
                            gt_bboxes_ignore_list=None):
        """
        Loss function for outputs from a single decoder layer, using Energy Score
        for the uncertainty-aware regression loss.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           gt_bboxes_list, gt_labels_list,
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg, pos_inds_list) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        # if self.sync_cls_avg_factor:
        #     cls_avg_factor = reduce_mean(
        #         cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        # num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        num_total_pos = torch.clamp(num_total_pos, min=1).item()

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
            bbox_preds[isnotnan, :10],
            normalized_bbox_targets[isnotnan, :10],
            bbox_weights[isnotnan, :10],
            avg_factor=num_total_pos
        )

        kluq_preds = kluq_preds.reshape(-1, kluq_preds.size(-1))
        kluq_preds = torch.nan_to_num(kluq_preds)
        loss_energy_xyz = self.loss_uq_xyz_energy(
            bbox_preds[isnotnan, :10],
            kluq_preds[isnotnan, 0:3],
            normalized_bbox_targets[isnotnan, :10],
            weight=0.1,
            avg_factor=num_total_pos
        )

        loss_energy_lwh = self.loss_uq_lwh_energy(
            bbox_preds[isnotnan, :10],
            kluq_preds[isnotnan, 3:6],
            normalized_bbox_targets[isnotnan, :10],
            weight=0.1,
            avg_factor=num_total_pos
        )

        loss_energy_angular = self.loss_uq_angular_energy(
            bbox_preds[isnotnan, :10],
            kluq_preds[isnotnan, 6:7],
            normalized_bbox_targets[isnotnan, :10],
            weight=0.1,
            avg_factor=num_total_pos
        )

        # Final cleanup to prevent NaNs
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_energy_xyz = torch.nan_to_num(loss_energy_xyz)
        loss_energy_lwh = torch.nan_to_num(loss_energy_lwh)
        loss_energy_angular = torch.nan_to_num(loss_energy_angular)

        return loss_cls, loss_bbox, loss_energy_xyz, loss_energy_lwh, loss_energy_angular

    def _calculate_energy_score(self, samples, target, dist_func):
        """Helper to calculate the energy score with a specified distance function."""
        num_samples = self.bbox_cov_num_samples
        samples_1 = samples[0:num_samples, ...]
        samples_2 = samples[1:num_samples + 1, ...]

        # Second term: -E[d(X, X')]
        loss_cov_reg = - dist_func(samples_1, samples_2) / num_samples

        # First term: 2 * E[d(X, y)]
        gt_repeated = target.unsqueeze(0).repeat_interleave(num_samples, dim=0)
        loss_first_moment = 2 * dist_func(samples_1, gt_repeated) / num_samples

        return loss_first_moment + loss_cov_reg

    def loss_uq_xyz_energy(self, pred, uq_params, target, weight, avg_factor):
        """Computes the Energy Score for bounding box center (x, y, z)."""
        mean_xyz = torch.cat((pred[..., 0:1], pred[..., 1:2], pred[..., 4:5]), dim=-1)
        target_xyz = torch.cat((target[..., 0:1], target[..., 1:2], target[..., 4:5]), dim=-1)

        # uq_params are log(sigma^2), so variances are exp(uq_params)
        uq_params = torch.clamp(uq_params, min=-7.0, max=7.0)
        scale_tril = covariance_output_to_cholesky(uq_params, event_size=3)

        dist = distributions.multivariate_normal.MultivariateNormal(mean_xyz, scale_tril=scale_tril)
        samples = dist.rsample((self.bbox_cov_num_samples + 1,))

        loss = self._calculate_energy_score(samples, target_xyz, dist_func=lambda a, b: F.l1_loss(a, b, reduction='sum'))
        return (loss / avg_factor) * weight

    def loss_uq_lwh_energy(self, pred, uq_params, target, weight, avg_factor):
        """Computes the Energy Score for bounding box dimensions (l, w, h)."""
        mean_lwh = torch.cat((pred[..., 2:3].exp() , pred[..., 3:4].exp() , pred[..., 5:6].exp()), dim=-1)
        target_lwh = torch.cat((target[..., 2:3].exp(), target[..., 3:4].exp(), target[..., 5:6].exp()), dim=-1)

        uq_params = torch.clamp(uq_params, min=-7.0, max=7.0)
        scale_tril = covariance_output_to_cholesky(uq_params, event_size=3)

        dist = distributions.multivariate_normal.MultivariateNormal(mean_lwh, scale_tril=scale_tril)
        samples = dist.rsample((self.bbox_cov_num_samples + 1,))
        # samples = torch.exp(samples_log) # Transform samples to linear space

        loss = self._calculate_energy_score(samples, target_lwh, dist_func=lambda a, b: F.l1_loss(a, b, reduction='sum'))
        return (loss / avg_factor) * weight

    def _angular_l1_distance(self, a, b):
        """Calculates the sum of shortest angular distances |a - b|."""
        diff = a - b
        return torch.atan2(torch.sin(diff), torch.cos(diff)).abs().sum()

    def _vector_l2_distance(self, a, b):
        """Calculates the sum of L2 (Euclidean) distances between vectors."""
        return torch.linalg.vector_norm(a - b, ord=2, dim=-1).sum()

    def loss_uq_angular_energy(self, pred, uq_params, target, weight, avg_factor):
        """
        Computes the Energy Score for the yaw angle by modeling uncertainty
        on the 2D [cos, sin] unit vector representation using a fast
        bivariate Normal distribution.
        """
        # 1. Define the mean and target in the physically meaningful space (2D unit vectors)
        # The network predicts [..., sin, cos], so we use that order.
        mean_sincos = torch.cat((pred[..., 6:7], pred[..., 7:8]), dim=-1)
        target_sincos = torch.cat((target[..., 6:7], target[..., 7:8]), dim=-1)

        # For stability, ensure the mean vector lies on the unit circle.
        mean_sincos = F.normalize(mean_sincos, p=2, dim=-1)

        # 2. Define the isotropic covariance for the 2D Normal distribution
        uq_params = torch.clamp(uq_params, min=-7.0, max=7.0)
        # variance = sigma^2
        variance = torch.exp(uq_params)

        # Create a batch of 2x2 isotropic covariance matrices: [[var, 0], [0, var]]
        # This is much faster than creating a full covariance matrix.
        # The scale_tril is the Cholesky decomposition, which for this is [[std, 0], [0, std]]
        std_dev = torch.sqrt(variance)
        scale_tril_diag = std_dev.repeat(1, 2)
        scale_tril = torch.diag_embed(scale_tril_diag)

        # 3. Instantiate the fast MultivariateNormal distribution
        dist = distributions.multivariate_normal.MultivariateNormal(
            loc=mean_sincos, scale_tril=scale_tril
        )

        # 4. Sample 2D vectors and project them onto the unit circle
        num_samples = self.bbox_cov_num_samples + 1
        # rsample() will return tensors of shape [num_samples, batch, 2]
        samples_vec = dist.rsample((num_samples,))
        # Project the samples to be valid orientations
        samples_vec_normalized = F.normalize(samples_vec, p=2, dim=-1)

        # 5. Calculate the energy score using the L2 vector distance
        loss = self._calculate_energy_score(
            samples_vec_normalized, target_sincos, dist_func=self._vector_l2_distance
        )
        
        return (loss / avg_factor) * weight


    def loss_by_feat(self,
                    gt_bboxes_list,
                    gt_labels_list,
                    preds_dicts,
                    gt_bboxes_ignore=None):
        """
        Main loss function. Overrides the parent method to use the new single-layer
        loss function and rename the loss dictionary keys accordingly.
        
        **This corrected version includes the crucial conversion from LiDARInstance3DBoxes
        to Tensors before calling the single-layer loss function.**
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_kluq_preds = preds_dicts['all_kluq_preds']

        num_dec_layers = len(all_cls_scores)
        device = gt_labels_list[0].device

        gt_bboxes_list = [
            torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
                      dim=1).to(device) for gt_bboxes in gt_bboxes_list
        ]
        
        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [[gt_labels_list] for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [gt_bboxes_ignore for _ in range(num_dec_layers)]

        losses_cls, losses_bbox, losses_energy_xyz, losses_energy_lwh, losses_energy_angular = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores,
            all_bbox_preds,
            all_kluq_preds,
            all_gt_bboxes_list,
            all_gt_labels_list,
            all_gt_bboxes_ignore_list
        )

        loss_dict = dict()
        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_energy_xyz'] = losses_energy_xyz[-1]
        loss_dict['loss_energy_lwh'] = losses_energy_lwh[-1]
        loss_dict['loss_energy_angular'] = losses_energy_angular[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_kl_xyz_i, loss_kl_lwh_i, loss_kl_angular_i in \
            zip(losses_cls[:-1], losses_bbox[:-1], losses_energy_xyz[:-1], losses_energy_lwh[:-1], losses_energy_angular[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_energy_xyz'] = loss_kl_xyz_i
            loss_dict[f'd{num_dec_layer}.loss_energy_lwh'] = loss_kl_lwh_i
            loss_dict[f'd{num_dec_layer}.loss_energy_angular'] = loss_kl_angular_i
            num_dec_layer += 1

        return loss_dict


    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """
        Generate bboxes from bbox head predictions.
        
        **This corrected version interprets the angular uncertainty parameter as the
        variance of a Wrapped Normal distribution.**
        """
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)

        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, bboxes.size(-1))
            
            scores = preds['scores']
            labels = preds['labels']
            
            bboxes_3d_kluq = torch.zeros_like(preds['bboxes_kluq'])
            
            # uncertainty on x, y, z via Gaussian distribution with sigma^2 = exp(s)
            bboxes_3d_kluq[..., 0:3] = torch.exp(preds['bboxes_kluq'][..., 0:3])
            
            # uncertainty on l, w, h via Gaussian distribution with sigma^2 = exp(s)
            bboxes_3d_kluq[..., 3:6] = torch.exp(preds['bboxes_kluq'][..., 3:6])
            
            # The network learns s = log(sigma^2). We want kappa for a von Mises distribution.
            # We use the approximation kappa ≈ 1 / sigma^2 = 1 / exp(s) = exp(-s).
            bboxes_3d_kluq[..., 6:7] = torch.exp(-preds['bboxes_kluq'][..., 6:7])
            
            result_dict = dict(
                bboxes_3d=bboxes.cpu(),
                bboxes_3d_kluq=bboxes_3d_kluq.cpu(),
                scores_3d=scores.cpu(),
                labels_3d=labels.cpu(),
            )
            
            if 'feature_density' in preds:
                result_dict['feature_density'] = preds['feature_density'].cpu()
            if 'logits' in preds:
                result_dict['logits'] = preds['logits'].cpu()
            if 'feature' in preds:
                result_dict['feature'] = preds['feature'].cpu()
            
            ret_list.append(result_dict)

        return ret_list