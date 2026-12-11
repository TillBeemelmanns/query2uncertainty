# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR3D (https://github.com/WangYueFt/detr3d)
# Copyright (c) 2021 Wang, Yue
# ------------------------------------------------------------------------
# Modified from mmdetection3d (https://github.com/open-mmlab/mmdetection3d)
# Copyright (c) OpenMMLab. All rights reserved.
# ------------------------------------------------------------------------
import copy
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Conv2d, ConvModule, Linear
from mmdet.models.dense_heads.anchor_free_head import AnchorFreeHead
from mmdet.models.layers import NormedLinear
from mmdet.models.layers.transformer import inverse_sigmoid
from mmdet.models.utils import multi_apply
from mmdet.utils import InstanceList, OptInstanceList, reduce_mean
from mmengine.model.weight_init import bias_init_with_prob
from mmengine.structures import InstanceData
from torch import Tensor
from torch import distributions

from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.structures.bbox_3d.utils import limit_period
from projects.PETR.petr.utils import denormalize_bbox, normalize_bbox

from .anchor_alignment_module import AnchorAlignmentModule as AAM


def pos2embed(pos, num_pos_feats=128, temperature=10000):
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = 2 * (dim_t // 2) / num_pos_feats + 1
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x), dim=-1)
    return posemb


@MODELS.register_module()
class SECONDETRHead(AnchorFreeHead):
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
                 num_layers=6,
                 embed_dims=256,
                 transformer=None,
                 sync_cls_avg_factor=False,
                 logits_modulation=False,
                 logits_mixing=False,
                 logits_mixing_alpha=0.9,
                 positional_encoding=dict(
                     type='SinePositionalEncoding',
                     num_feats=128,
                     normalize=True),
                 code_weights=None,
                 bbox_coder=None,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
                 loss_logits_mixing=dict(
                     type='CrossEntropyLoss',
                     bg_cls_weight=0.1,
                     use_sigmoid=False,
                     loss_weight=1.0,
                     class_weight=1.0),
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
                 init_cfg=None,
                 normedlinear=False,
                 query_refinement=False,
                 separate_heads_per_layer=False,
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
        if class_weight is not None and (self.__class__ is SECONDETRHead):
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
        self.embed_dims = embed_dims
        assert 'num_feats' in positional_encoding
        num_feats = positional_encoding['num_feats']
        assert num_feats * 2 == self.embed_dims, 'embed_dims should' \
            f' be exactly 2 times of num_feats. Found {self.embed_dims}' \
            f' and {num_feats}.'
        self.act_cfg = transformer.get('act_cfg',
                                       dict(type='ReLU', inplace=True))
        self.num_layers = num_layers
        self.normedlinear = normedlinear
        self.query_refinement = query_refinement
        self.separate_heads_per_layer = separate_heads_per_layer
        self.logits_modulation = logits_modulation
        self.logits_mixing = logits_mixing
        self.logits_mixing_alpha = logits_mixing_alpha
        super(SECONDETRHead, self).__init__(
            num_classes=num_classes,
            in_channels=in_channels,
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            bbox_coder=bbox_coder,
            init_cfg=init_cfg)

        self.loss_cls = MODELS.build(loss_cls)
        self.loss_bbox = MODELS.build(loss_bbox)
        self.loss_iou = MODELS.build(loss_iou)
        self.loss_logits_mixing = MODELS.build(loss_logits_mixing)

        if self.loss_cls.use_sigmoid:
            self.cls_out_channels = num_classes
        else:
            self.cls_out_channels = num_classes + 1
        self.positional_encoding = MODELS.build(positional_encoding)
        self.transformer = MODELS.build(transformer)

        self.code_weights = nn.Parameter(
            torch.tensor(self.code_weights, requires_grad=False),
            requires_grad=False)
        self.bbox_coder = TASK_UTILS.build(bbox_coder)
        self.pc_range = self.bbox_coder.pc_range
        self._init_layers()
        
    def _init_layers(self):
        """Initialize layers of the transformer head."""
        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])
        
        self.shared_conv = ConvModule(
            self.in_channels,
            self.embed_dims,
            kernel_size=3,
            padding=1,
            conv_cfg=dict(type="Conv2d"),
            norm_cfg=dict(type="BN2d")
        )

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

        if self.separate_heads_per_layer:
            self.cls_branches = _get_clones(fc_cls, self.num_layers)
            self.reg_branches = _get_clones(reg_branch, self.num_layers)
        else:
            self.cls_branches = nn.ModuleList([fc_cls for _ in range(self.num_layers)])
            self.reg_branches = nn.ModuleList([reg_branch for _ in range(self.num_layers)])


        self.reference_points = nn.Embedding(self.num_query, 3)
        
        if self.query_refinement:
            self.anchor_alignment_module = AAM(self.embed_dims)
        else:
            self.anchor_alignment_module = None
        
        self.bev_embedding = nn.Sequential(
            nn.Linear(self.embed_dims * 2, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims)
        )

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, src in enumerate(indices)])
        src_idx = torch.cat([src for src in indices])
        return batch_idx, src_idx
    
    def init_weights(self):
        """Initialize weights of the transformer head."""
        # The initialization for transformer is important
        nn.init.uniform_(self.reference_points.weight.data, 0, 1)

        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)

    def coords_bev(self, height, width):
        x_size, y_size = height, width
        meshgrid = [[0, x_size - 1, x_size], [0, y_size - 1, y_size]]
        batch_y, batch_x = torch.meshgrid(*[torch.linspace(it[0], it[1], it[2]) for it in meshgrid])
        batch_x = (batch_x + 0.5) / x_size
        batch_y = (batch_y + 0.5) / y_size
        coord_base = torch.cat([batch_x[None], batch_y[None]], dim=0)
        coord_base = coord_base.view(2, -1).transpose(1, 0) # (H*W, 2)
        return coord_base

    def forward(self, feats: List[Tensor],
                batch_input_metas: List[Dict] = None,
                batch_inputs_dict: Dict[List, Tensor] = None,
                **kwargs) -> Dict[str, Tensor]:
        """Forward function.

        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 4D-tensor with shape
                (B, C, H, W).
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        x = feats[1][0]
        
        x = self.shared_conv(x)

        batch_size, num_feats, input_h, input_w = x.shape
        
        reference_points = self.reference_points.weight # [num_query, 3]
        reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1) # [bs, num_query, 256]

        query_embeds = self.bev_embedding(pos2embed(reference_points, num_pos_feats=self.embed_dims))

        masks = x.new_zeros((batch_size, input_h, input_w))
        bev_embed = self.bev_embedding(pos2embed(self.coords_bev(input_h, input_w).to(x.device), num_pos_feats=self.embed_dims))
        bev_embed = bev_embed.unsqueeze(0).reshape(1, input_h, input_w, self.embed_dims).repeat(batch_size, 1, 1, 1).permute(0, 3, 1, 2)

        outs_dec, inter_ref_pts = self.transformer(
            x, masks, query_embeds, bev_embed, 
            reg_branch=self.reg_branches, reference_points=reference_points,
            aam=self.anchor_alignment_module, encoding=self.bev_embedding, attn_masks=None, pts_feats=feats[1])

        # [num_layer, bs, num_query, 256]
        outs_dec = torch.nan_to_num(outs_dec)
        
        outputs_classes = []
        outputs_coords = []
        for lvl in range(self.num_layers):
            if lvl == 0:
                reference = reference_points
            else:
                reference = inter_ref_pts[lvl - 1]
            reference = inverse_sigmoid(reference.clone())

            outputs_class = self.cls_branches[lvl](outs_dec[lvl]).to(torch.float32)
            tmp = self.reg_branches[lvl](outs_dec[lvl]).to(torch.float32)

            tmp[..., 0:2] += reference[..., 0:2]
            tmp[..., 0:2] = tmp[..., 0:2].sigmoid()
            tmp[..., 4:5] += reference[..., 2:3]
            tmp[..., 4:5] = tmp[..., 4:5].sigmoid()

            outputs_coord = tmp
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

        all_cls_scores = torch.stack(outputs_classes)
        all_bbox_preds = torch.stack(outputs_coords)

        all_bbox_preds[..., 0:1] = (all_bbox_preds[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])
        all_bbox_preds[..., 1:2] = (all_bbox_preds[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])
        all_bbox_preds[..., 4:5] = (all_bbox_preds[..., 4:5] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])

        if self.logits_modulation:
            outs = {
                'all_cls_scores': all_cls_scores * (1. - torch.tanh(all_cls_scores.var(dim=0))),
                'all_bbox_preds': all_bbox_preds,
                'enc_cls_scores': None,
                'enc_bbox_preds': None,
            }
        else:
            outs = {
                'all_cls_scores': all_cls_scores,
                'all_bbox_preds': all_bbox_preds,
                'enc_cls_scores': None,
                'enc_bbox_preds': None,
            }
        return outs

    def _get_target_single(
            self,
            cls_score: Tensor,  # [query, num_cls]
            bbox_pred: Tensor,  # [query, 10]
            gt_instances_3d: InstanceList) -> Tuple[Tensor, ...]:
        """Compute regression and classification targets for a single image."""
        # turn bottm center into gravity center
        gt_bboxes = gt_instances_3d.bboxes_3d  # [num_gt, 9]
        gt_bboxes = torch.cat(
            (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]), dim=1)

        gt_labels = gt_instances_3d.labels_3d  # [num_gt, num_cls]
        # assigner and sampler: PseudoSampler
        assign_result = self.assigner.assign(bbox_pred, cls_score, gt_bboxes,
                                             gt_labels, gt_bboxes_ignore=None)
        sampling_result = self.sampler.sample(
            assign_result, InstanceData(priors=bbox_pred),
            InstanceData(bboxes_3d=gt_bboxes))
        pos_inds = sampling_result.pos_inds
        neg_inds = sampling_result.neg_inds

        # label targets
        num_bboxes = bbox_pred.size(0)
        labels = gt_bboxes.new_full((num_bboxes, ),
                                    self.num_classes,
                                    dtype=torch.long)
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_bboxes)

        # bbox targets
        # theta in gt_bbox here is still a single scalar
        bbox_targets = torch.zeros_like(bbox_pred)[..., :self.code_size - 1]
        bbox_weights = torch.zeros_like(bbox_pred)
        # only matched query will learn from bbox coord
        bbox_weights[pos_inds] = 1.0

        # fix empty gt bug in multi gpu training
        if sampling_result.pos_gt_bboxes.shape[0] == 0:
            sampling_result.pos_gt_bboxes = \
                sampling_result.pos_gt_bboxes.reshape(0, self.code_size - 1)

        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
        return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
                neg_inds)

    def get_targets(
            self,
            batch_cls_scores: List[Tensor],  # bs[num_q,num_cls]
            batch_bbox_preds: List[Tensor],  # bs[num_q,10]
            batch_gt_instances_3d: InstanceList) -> tuple:
        """"Compute regression and classification targets for a batch image for
        a single decoder layer.

        Args:
            batch_cls_scores (list[Tensor]): Box score logits from a single
                decoder layer for each image with shape [num_query,
                cls_out_channels].
            batch_bbox_preds (list[Tensor]): Sigmoid outputs from a single
                decoder layer for each image, with normalized coordinate
                (cx,cy,l,w,cz,h,sin(φ),cos(φ),v_x,v_y) and
                shape [num_query, 10]
            batch_gt_instances_3d (list[:obj:`InstanceData`]): Batch of
                gt_instance.  It usually includes ``bboxes_3d``、``labels_3d``.
        Returns:
            tuple: a tuple containing the following targets.
                - labels_list (list[Tensor]): Labels for all images.
                - label_weights_list (list[Tensor]): Label weights for all \
                    images.
                - bbox_targets_list (list[Tensor]): BBox targets for all \
                    images.
                - bbox_weights_list (list[Tensor]): BBox weights for all \
                    images.
                - num_total_pos (int): Number of positive samples in all \
                    images.
                - num_total_neg (int): Number of negative samples in all \
                    images.
        """
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         pos_inds_list, neg_inds_list) = multi_apply(self._get_target_single,
                                                     batch_cls_scores,
                                                     batch_bbox_preds,
                                                     batch_gt_instances_3d)

        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, num_total_pos, num_total_neg, pos_inds_list)

    def loss_by_feat_single(
        self,
        batch_cls_scores: Tensor,  # bs,num_q,num_cls
        batch_bbox_preds: Tensor,  # bs,num_q,10
        batch_gt_instances_3d: InstanceList
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """"Loss function for outputs from a single decoder layer of a single
        feature level.

        Args:
           batch_cls_scores (Tensor): Box score logits from a single
                decoder layer for batched images with shape [num_query,
                cls_out_channels].
            batch_bbox_preds (Tensor): Sigmoid outputs from a single
                decoder layer for batched images, with normalized coordinate
                (cx,cy,l,w,cz,h,sin(φ),cos(φ),v_x,v_y) and
                shape [num_query, 10]
            batch_gt_instances_3d (list[:obj:`InstanceData`]): Batch of
                gt_instance_3d. It usually has ``bboxes_3d``,``labels_3d``.
        Returns:
            tulple(Tensor, Tensor): cls and reg loss for outputs from
                a single decoder layer.
        """
        batch_size = batch_cls_scores.size(0)  # batch size
        # list of tensors [400, 10] with len batch_size
        cls_scores_list = [batch_cls_scores[i] for i in range(batch_size)]
        bbox_preds_list = [batch_bbox_preds[i] for i in range(batch_size)]
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           batch_gt_instances_3d)

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg, pos_inds_list) = cls_reg_targets
        
        self.associated_labels = labels_list
        
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        cls_scores_cloned = batch_cls_scores.clone()

        # classification loss
        batch_cls_scores = batch_cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                batch_cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)

        #Logits Mixing Implementation
        if self.logits_mixing:
            batch_indices, src_indices = self._get_src_permutation_idx(pos_inds_list)
            labels_mixing = torch.stack(labels_list, 0)
            gt_labels_mixing = labels[labels!=self.num_classes]
            labels_mixing_onehot = torch.zeros([cls_scores_cloned.shape[0], cls_scores_cloned.shape[1], cls_scores_cloned.shape[2] + 1], device=cls_scores_cloned.device)
            labels_mixing_onehot.scatter_(2, labels_mixing.unsqueeze(-1), 1)
            labels_mixing_onehot = labels_mixing_onehot[:,:,:-1]

            if src_indices.nelement()>0:
                mean_query = torch.zeros(cls_scores_cloned.shape[2], device=cls_scores_cloned.device)
                cls_scores_mixing = cls_scores_cloned.clone()
                labels_mixing_onehot_mixing = labels_mixing_onehot.clone()
                for i in range(src_indices.shape[0]):
                    each_class_occurrences = gt_labels_mixing[i] == gt_labels_mixing
                    mean_query += (cls_scores_mixing[batch_indices[i], src_indices[i], :]/each_class_occurrences.sum())
                mean_query = mean_query/(i+1)
                if (len(torch.unique(gt_labels_mixing))-1) == 0:
                    onehot_remainder = 0.0
                else:
                    #new reminder
                    onehot_remainder = (1-self.logits_mixing_alpha)/(len(torch.unique(gt_labels_mixing))-1) if i > 0 else (1-self.logits_mixing_alpha)  #new
                    
                    #orig reminder
                    #onehot_remainder = (1-self.logits_mixing_alpha)/i if i > 0 else (1-self.logits_mixing_alpha) #orig
                for i in range(src_indices.shape[0]):
                    cls_scores_mixing[batch_indices[i], src_indices[i], :] = (cls_scores_mixing[batch_indices[i], src_indices[i], :] * self.logits_mixing_alpha) + (mean_query * (1-self.logits_mixing_alpha))
                    labels_mixing_onehot_mixing[batch_indices[i], src_indices[i],:][labels_mixing_onehot_mixing[batch_indices[i], src_indices[i],:]==1] = self.logits_mixing_alpha
                    oc = torch.cat([gt_labels_mixing[0:i], gt_labels_mixing[i+1:]])
                    oc[oc == gt_labels_mixing[i]] = self.num_classes
                    oc = oc[oc!=self.num_classes]
                    labels_mixing_onehot_mixing[batch_indices[i], src_indices[i],:][oc] = onehot_remainder
            
            cls_scores_mixing = cls_scores_mixing.reshape(-1, self.cls_out_channels)
            labels_mixing_onehot_mixing = labels_mixing_onehot_mixing.reshape(-1, self.cls_out_channels)
            loss_logits_mixing = self.loss_logits_mixing(cls_scores_mixing, labels_mixing_onehot_mixing, label_weights, avg_factor=cls_avg_factor)


        loss_cls = self.loss_cls(
            batch_cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        batch_bbox_preds = batch_bbox_preds.reshape(-1, batch_bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets)
        
        # neg_query is all 0, log(0) is NaN
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        # loss_bbox parameter shapes: [529, 10], [529, 10], [529, 10], 529.0 -> out: loss_bbox shape: [] (0. dim tensor)
        loss_bbox = self.loss_bbox(
            batch_bbox_preds[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)

        if self.loss_iou.loss_weight > 0.0:
            bboxes3d = denormalize_bbox(batch_bbox_preds)
            loss_iou = self.loss_iou(
                bboxes3d[isnotnan],
                bbox_targets[isnotnan],
                avg_factor=num_total_pos
            )
        else:
            loss_iou = torch.zeros_like(loss_bbox)

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_iou = torch.nan_to_num(loss_iou)

        if self.logits_mixing:
            loss_logits_mixing = torch.nan_to_num(loss_logits_mixing)

            return loss_cls, loss_bbox, loss_iou, loss_logits_mixing
        else:
            return loss_cls, loss_bbox, loss_iou

    def loss_by_feat(
            self,
            batch_gt_instances_3d: InstanceList,
            preds_dicts: Dict[str, Tensor],
            batch_gt_instances_3d_ignore: OptInstanceList = None) -> Dict:
        """Compute loss of the head.

        Args:
            batch_gt_instances_3d (list[:obj:`InstanceData`]): Batch of
                gt_instance_3d.  It usually includes ``bboxes_3d``、`
                `labels_3d``、``depths``、``centers_2d`` and attributes.
                gt_instance.  It usually includes ``bboxes``、``labels``.
            batch_gt_instances_3d_ignore (list[:obj:`InstanceData`], Optional):
                NOT supported.
                Defaults to None.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert batch_gt_instances_3d_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for batch_gt_instances_3d_ignore setting to None.'
        
        # [6, bs, 400, 10]
        all_cls_scores = preds_dicts['all_cls_scores']  # num_dec,bs,num_q,num_cls
        all_bbox_preds = preds_dicts['all_bbox_preds']  # num_dec,bs,num_q,10

        # calculate loss for each decoder layer
        num_dec_layers = len(all_cls_scores)
        batch_gt_instances_3d_list = [
            batch_gt_instances_3d for _ in range(num_dec_layers)
        ]
        # list len 6
        if self.logits_mixing:
            losses_cls, losses_bbox, losses_iou, losses_logits_mixing = multi_apply(
                self.loss_by_feat_single,
                all_cls_scores, all_bbox_preds,
                batch_gt_instances_3d_list
            )
        else:
            losses_cls, losses_bbox, losses_iou = multi_apply(
                self.loss_by_feat_single,
                all_cls_scores, all_bbox_preds,
                batch_gt_instances_3d_list
            )

        loss_dict = dict()
        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_iou'] = losses_iou[-1]
        if self.logits_mixing:
            loss_dict['loss_logitsmix'] = losses_logits_mixing[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        if self.logits_mixing:
            for loss_cls_i, loss_bbox_i, loss_iou_i, loss_logitsmix_i in zip(losses_cls[:-1], losses_bbox[:-1], losses_iou[:-1], losses_logits_mixing[:-1]):
                # 0. dim tensor
                loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.loss_iou'] = loss_iou_i
                loss_dict[f'd{num_dec_layer}.loss_logitsmix'] = loss_logitsmix_i
                num_dec_layer += 1
        else:
            for loss_cls_i, loss_bbox_i, loss_iou_i in zip(losses_cls[:-1], losses_bbox[:-1], losses_iou[:-1]):
                # 0. dim tensor
                loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.loss_iou'] = loss_iou_i
                num_dec_layer += 1

        return loss_dict

    def predict_by_feat(self,
                        preds_dicts,
                        img_metas,
                        rescale=False) -> InstanceList:
        """Transform network output for a batch into bbox predictions.

        Args:
            preds_dicts (Dict[str, Tensor]):
                -all_cls_scores (Tensor): Outputs from the classification head,
                    shape [nb_dec, bs, num_query, cls_out_channels]. Note
                    cls_out_channels should includes background.
                -all_bbox_preds (Tensor): Sigmoid outputs from the regression
                    head with normalized coordinate format
                    (cx, cy, l, w, cz, h, rot_sine, rot_cosine, v_x, v_y).
                    Shape [nb_dec, bs, num_query, 10].
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.

        Returns:
            list[:obj:`InstanceData`]: Object detection results of each image
            after the post process. Each item usually contains following keys.

                - scores_3d (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels_3d (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes_3d (Tensor): Contains a tensor with shape
                  (num_instances, C), where C >= 7.
        """
        # sinθ & cosθ ---> θ
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)  # batch size
        ret_list = []

        for i in range(num_samples):
            results = InstanceData()
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, self.code_size - 1)

            if 'bboxes_per_layer' in preds:
                bboxes_per_layer = preds['bboxes_per_layer']
                bboxes_per_layer[:, :, 2] = bboxes_per_layer[:, :, 2] - \
                    bboxes_per_layer[:, :, 5] * 0.5
                reshaped_tensor = bboxes_per_layer.permute(1, 0, 2)
                results.bboxes_3d = bboxes
                results.bboxes_3d_per_layer = reshaped_tensor
                results.scores_3d = preds['scores']
                results.labels_3d = preds['labels']
                ret_list.append(results)
            else:
                results.bboxes_3d = bboxes
                results.scores_3d = preds['scores']
                results.labels_3d = preds['labels']
                ret_list.append(results)
                
        return ret_list


@MODELS.register_module()
class SECONDETRHeadKLUQ(SECONDETRHead):
    def _init_layers(self):
        """Initialize layers of the transformer head."""
        super()._init_layers()
        
        uq_branch = []
        for _ in range(self.num_reg_fcs):
            uq_branch.append(Linear(self.embed_dims, self.embed_dims))
            uq_branch.append(nn.ReLU())
        uq_branch.append(Linear(self.embed_dims, 7))  # xyz + angular + hwl
        uq_branch = nn.Sequential(*uq_branch)

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

        if self.separate_heads_per_layer:
            self.uq_branches = _get_clones(uq_branch, self.num_layers)
        else:
            self.uq_branches = nn.ModuleList(
            [uq_branch for _ in range(self.num_layers)])

    def forward(self, feats: List[Tensor],
                batch_input_metas: List[Dict] = None,
                batch_inputs_dict: Dict[List, Tensor] = None,
                **kwargs) -> Dict[str, Tensor]:
        """Forward function.

        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 4D-tensor with shape
                (B, C, H, W).
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format \
                (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        x = feats[1][0]
        
        x = self.shared_conv(x)

        batch_size, num_feats, input_h, input_w = x.shape
        
        reference_points = self.reference_points.weight # [num_query, 3]
        reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1) # [bs, num_query, 256]

        query_embeds = self.bev_embedding(pos2embed(reference_points, num_pos_feats=self.embed_dims))

        masks = x.new_zeros((batch_size, input_h, input_w))
        bev_embed = self.bev_embedding(pos2embed(self.coords_bev(input_h, input_w).to(x.device), num_pos_feats=self.embed_dims))
        bev_embed = bev_embed.unsqueeze(0).reshape(1, input_h, input_w, self.embed_dims).repeat(batch_size, 1, 1, 1).permute(0, 3, 1, 2)

        outs_dec, inter_ref_pts = self.transformer(
            x, masks, query_embeds, bev_embed, 
            reg_branch=self.reg_branches, reference_points=reference_points,
            aam=self.anchor_alignment_module, encoding=self.bev_embedding, attn_masks=None, pts_feats=feats[1])

        # [num_layer, bs, num_query, 256]
        outs_dec = torch.nan_to_num(outs_dec)
        
        outputs_classes = []
        outputs_coords = []
        outputs_kluqs = []
        for lvl in range(self.num_layers):
            if self.query_refinement:
                reference = inter_ref_pts[lvl]
            else:
                reference = reference_points
            
            reference = inverse_sigmoid(reference.clone())
            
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

        all_bbox_preds[..., 0:1] = (all_bbox_preds[..., 0:1] * (self.pc_range[3] - self.pc_range[0]) + self.pc_range[0])
        all_bbox_preds[..., 1:2] = (all_bbox_preds[..., 1:2] * (self.pc_range[4] - self.pc_range[1]) + self.pc_range[1])
        all_bbox_preds[..., 4:5] = (all_bbox_preds[..., 4:5] * (self.pc_range[5] - self.pc_range[2]) + self.pc_range[2])

        outs = {
            'all_cls_scores': all_cls_scores,
            'all_bbox_preds': all_bbox_preds,
            'all_kluq_preds': all_kluq_preds,
            'all_feature_vec': outs_dec,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
        }
        return outs

    def loss_by_feat_single(
        self,
        batch_cls_scores: Tensor,  # bs,num_q,num_cls
        batch_bbox_preds: Tensor,  # bs,num_q,10
        batch_kluq_preds: Tensor,
        batch_gt_instances_3d: InstanceList
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        """
        batch_size = batch_cls_scores.size(0)  # batch size

        cls_scores_list = [batch_cls_scores[i] for i in range(batch_size)]
        bbox_preds_list = [batch_bbox_preds[i] for i in range(batch_size)]
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           batch_gt_instances_3d)

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg, pos_inds_list) = cls_reg_targets
        
        self.associated_labels = labels_list
        
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        batch_cls_scores = batch_cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                batch_cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)

        loss_cls = self.loss_cls(
            batch_cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes across all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        batch_bbox_preds = batch_bbox_preds.reshape(-1, batch_bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
            batch_bbox_preds[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)

        batch_kluq_preds = batch_kluq_preds.reshape(-1, batch_kluq_preds.size(-1))
        loss_kluq_xyz = self.loss_uq_xyz_nll(
            batch_bbox_preds[isnotnan, :10],
            batch_kluq_preds[isnotnan, 0:3],
            normalized_bbox_targets[isnotnan, :10],
            weight=1.0,
            avg_factor=num_total_pos
        )
        
        loss_kluq_lwh = self.loss_uq_lwh_nll(
            batch_bbox_preds[isnotnan, :10],
            batch_kluq_preds[isnotnan, 3:6],
            normalized_bbox_targets[isnotnan, :10],
            weight=1.0,
            avg_factor=num_total_pos
        )
        
        loss_kluq_angular = self.loss_uq_angular_nll(
            batch_bbox_preds[isnotnan, :10],
            batch_kluq_preds[isnotnan, 6:7],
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

    def loss_by_feat(
            self,
            batch_gt_instances_3d: InstanceList,
            preds_dicts: Dict[str, Tensor],
            batch_gt_instances_3d_ignore: OptInstanceList = None) -> Dict:
        assert batch_gt_instances_3d_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for batch_gt_instances_3d_ignore setting to None.'
        
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_kluq_preds = preds_dicts['all_kluq_preds']

        num_dec_layers = len(all_cls_scores)
        batch_gt_instances_3d_list = [
            batch_gt_instances_3d for _ in range(num_dec_layers)
        ]

        losses_cls, losses_bbox, losses_kluq_xyz, losses_kluq_lwh, losses_kluq_angular = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores, all_bbox_preds, all_kluq_preds,
            batch_gt_instances_3d_list
        )

        loss_dict = dict()
        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_kluq_xyz'] = losses_kluq_xyz[-1]
        loss_dict['loss_kluq_lwh'] = losses_kluq_lwh[-1]
        loss_dict['loss_kluq_angular'] = losses_kluq_angular[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_kluq_xyz_i, loss_kluq_lwh_i, loss_kluq_angular_i in zip(
                losses_cls[:-1], losses_bbox[:-1], losses_kluq_xyz[:-1], losses_kluq_lwh[:-1], losses_kluq_angular[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_kluq_xyz'] = loss_kluq_xyz_i
            loss_dict[f'd{num_dec_layer}.loss_kluq_lwh'] = loss_kluq_lwh_i
            loss_dict[f'd{num_dec_layer}.loss_kluq_angular'] = loss_kluq_angular_i
            num_dec_layer += 1

        return loss_dict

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
    
    def predict_by_feat(self,
                        preds_dicts,
                        img_metas,
                        rescale=False) -> InstanceList:
        """Transform network output for a batch into bbox predictions.

        Args:
            preds_dicts (Dict[str, Tensor]):
                -all_cls_scores (Tensor): Outputs from the classification head,
                    shape [nb_dec, bs, num_query, cls_out_channels]. Note
                    cls_out_channels should includes background.
                -all_bbox_preds (Tensor): Sigmoid outputs from the regression
                    head with normalized coordinate format
                    (cx, cy, l, w, cz, h, rot_sine, rot_cosine, v_x, v_y).
                    Shape [nb_dec, bs, num_query, 10].
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.

        Returns:
            list[:obj:`InstanceData`]: Object detection results of each image
            after the post process. Each item usually contains following keys.

                - scores_3d (Tensor): Classification scores, has a shape
                  (num_instance, )
                - labels_3d (Tensor): Labels of bboxes, has a shape
                  (num_instances, ).
                - bboxes_3d (Tensor): Contains a tensor with shape
                  (num_instances, C), where C >= 7.
        """
        preds_dicts = self.bbox_coder.decode(preds_dicts)
        num_samples = len(preds_dicts)
        
        ret_list = []
        for i in range(num_samples):
            results = InstanceData()
            
            preds = preds_dicts[i]
            bboxes = preds['bboxes']
            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            bboxes = img_metas[i]['box_type_3d'](bboxes, self.code_size - 1)

            results.bboxes_3d = bboxes.cpu()
            results.scores_3d = preds['scores'].cpu()
            results.labels_3d = preds['labels'].cpu()

            bboxes_3d_kluq = torch.zeros_like(preds['bboxes_kluq'])

            # uncertainty on x, y, z via Gaussian distribution with sigma^2 = exp(s)
            bboxes_3d_kluq[..., 0:3] = torch.exp(preds['bboxes_kluq'][..., 0:3])
            
            # uncertainty on l, w, h via Gaussian distribution with sigma^2 = exp(s)
            bboxes_3d_kluq[..., 3:6] = torch.exp(preds['bboxes_kluq'][..., 3:6])
            
            # angular uncertainty on yaw via von-Mises distribution with kappa = exp(-s)
            bboxes_3d_kluq[..., 6:7] = torch.exp(-preds['bboxes_kluq'][..., 6:7])
            
            results.bboxes_3d_kluq = bboxes_3d_kluq.cpu()

            if 'feature_density' in preds:
                results.feature_density = preds['feature_density'].cpu()
                
            if 'logits' in preds:
                results.logits = preds['logits'].cpu()
                
            if 'feature' in preds:
                results.feature = preds['feature'].cpu()

            ret_list.append(results)
        
        return ret_list



@MODELS.register_module()
class SECONDETRHeadEnergy(SECONDETRHeadKLUQ):
    """SECONDETR head variant that trains uncertainty via energy scores."""

    def __init__(self, *args, bbox_cov_num_samples=1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.bbox_cov_num_samples = bbox_cov_num_samples

    def loss_by_feat_single(
        self,
        batch_cls_scores: Tensor,
        batch_bbox_preds: Tensor,
        batch_energy_preds: Tensor,
        batch_gt_instances_3d: InstanceList
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch_size = batch_cls_scores.size(0)

        cls_scores_list = [batch_cls_scores[i] for i in range(batch_size)]
        bbox_preds_list = [batch_bbox_preds[i] for i in range(batch_size)]
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           batch_gt_instances_3d)

        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg, pos_inds_list) = cls_reg_targets

        self.associated_labels = labels_list

        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        batch_cls_scores = batch_cls_scores.reshape(-1, self.cls_out_channels)
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                batch_cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)

        loss_cls = self.loss_cls(
            batch_cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        batch_bbox_preds = batch_bbox_preds.reshape(-1, batch_bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights

        loss_bbox = self.loss_bbox(
            batch_bbox_preds[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)

        batch_energy_preds = batch_energy_preds.reshape(-1, batch_energy_preds.size(-1))
        batch_energy_preds = torch.nan_to_num(batch_energy_preds)

        loss_energy_xyz = self.loss_uq_xyz_energy(
            batch_bbox_preds[isnotnan, :10],
            batch_energy_preds[isnotnan, 0:3],
            normalized_bbox_targets[isnotnan, :10],
            weight=0.1,
            avg_factor=num_total_pos
        )

        loss_energy_lwh = self.loss_uq_lwh_energy(
            batch_bbox_preds[isnotnan, :10],
            batch_energy_preds[isnotnan, 3:6],
            normalized_bbox_targets[isnotnan, :10],
            weight=0.1,
            avg_factor=num_total_pos
        )

        loss_energy_angular = self.loss_uq_angular_energy(
            batch_bbox_preds[isnotnan, :10],
            batch_energy_preds[isnotnan, 6:7],
            normalized_bbox_targets[isnotnan, :10],
            weight=0.1,
            avg_factor=num_total_pos
        )

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_energy_xyz = torch.nan_to_num(loss_energy_xyz)
        loss_energy_lwh = torch.nan_to_num(loss_energy_lwh)
        loss_energy_angular = torch.nan_to_num(loss_energy_angular)

        return (loss_cls, loss_bbox, loss_energy_xyz,
                loss_energy_lwh, loss_energy_angular)

    def loss_by_feat(
            self,
            batch_gt_instances_3d: InstanceList,
            preds_dicts: Dict[str, Tensor],
            batch_gt_instances_3d_ignore: OptInstanceList = None) -> Dict:
        assert batch_gt_instances_3d_ignore is None, (
            f'{self.__class__.__name__} only supports '
            f'for batch_gt_instances_3d_ignore setting to None.'
        )

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        all_energy_preds = preds_dicts['all_kluq_preds']

        num_dec_layers = len(all_cls_scores)
        batch_gt_instances_3d_list = [
            batch_gt_instances_3d for _ in range(num_dec_layers)
        ]

        losses_cls, losses_bbox, losses_energy_xyz, losses_energy_lwh, losses_energy_angular = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores, all_bbox_preds, all_energy_preds,
            batch_gt_instances_3d_list
        )

        loss_dict = dict()
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_energy_xyz'] = losses_energy_xyz[-1]
        loss_dict['loss_energy_lwh'] = losses_energy_lwh[-1]
        loss_dict['loss_energy_angular'] = losses_energy_angular[-1]

        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_energy_xyz_i, loss_energy_lwh_i, loss_energy_angular_i in zip(
                losses_cls[:-1], losses_bbox[:-1], losses_energy_xyz[:-1],
                losses_energy_lwh[:-1], losses_energy_angular[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_energy_xyz'] = loss_energy_xyz_i
            loss_dict[f'd{num_dec_layer}.loss_energy_lwh'] = loss_energy_lwh_i
            loss_dict[f'd{num_dec_layer}.loss_energy_angular'] = loss_energy_angular_i
            num_dec_layer += 1

        return loss_dict

    def _calculate_energy_score(self, samples: Tensor, target: Tensor, dist_func) -> Tensor:
        num_samples = self.bbox_cov_num_samples
        samples_1 = samples[0:num_samples, ...]
        samples_2 = samples[1:num_samples + 1, ...]

        loss_cov_reg = - dist_func(samples_1, samples_2) / num_samples

        gt_repeated = target.unsqueeze(0).repeat_interleave(num_samples, dim=0)
        loss_first_moment = 2 * dist_func(samples_1, gt_repeated) / num_samples

        return loss_first_moment + loss_cov_reg

    def loss_uq_xyz_energy(self, pred: Tensor, uq_params: Tensor, target: Tensor,
                           weight: float, avg_factor: float) -> Tensor:
        mean_xyz = torch.cat((pred[..., 0:1], pred[..., 1:2], pred[..., 4:5]), dim=-1)
        target_xyz = torch.cat((target[..., 0:1], target[..., 1:2], target[..., 4:5]), dim=-1)

        uq_params = torch.clamp(uq_params, min=-7.0, max=7.0)
        scale_tril = covariance_output_to_cholesky(uq_params, event_size=3)

        dist = distributions.multivariate_normal.MultivariateNormal(mean_xyz, scale_tril=scale_tril)
        samples = dist.rsample((self.bbox_cov_num_samples + 1,))

        loss = self._calculate_energy_score(
            samples, target_xyz,
            dist_func=lambda a, b: F.l1_loss(a, b, reduction='sum'))
        return (loss / avg_factor) * weight

    def loss_uq_lwh_energy(self, pred: Tensor, uq_params: Tensor, target: Tensor,
                           weight: float, avg_factor: float) -> Tensor:
        mean_lwh = torch.cat((pred[..., 2:3].exp(), pred[..., 3:4].exp(), pred[..., 5:6].exp()), dim=-1)
        target_lwh = torch.cat((target[..., 2:3].exp(), target[..., 3:4].exp(), target[..., 5:6].exp()), dim=-1)

        uq_params = torch.clamp(uq_params, min=-7.0, max=7.0)
        scale_tril = covariance_output_to_cholesky(uq_params, event_size=3)

        dist = distributions.multivariate_normal.MultivariateNormal(mean_lwh, scale_tril=scale_tril)
        samples = dist.rsample((self.bbox_cov_num_samples + 1,))

        loss = self._calculate_energy_score(
            samples, target_lwh,
            dist_func=lambda a, b: F.l1_loss(a, b, reduction='sum'))
        return (loss / avg_factor) * weight

    @staticmethod
    def _vector_l2_distance(a: Tensor, b: Tensor) -> Tensor:
        return torch.linalg.vector_norm(a - b, ord=2, dim=-1).sum()

    def loss_uq_angular_energy(self, pred: Tensor, uq_params: Tensor, target: Tensor,
                               weight: float, avg_factor: float) -> Tensor:
        mean_sincos = torch.cat((pred[..., 6:7], pred[..., 7:8]), dim=-1)
        target_sincos = torch.cat((target[..., 6:7], target[..., 7:8]), dim=-1)
        mean_sincos = F.normalize(mean_sincos, p=2, dim=-1)

        uq_params = torch.clamp(uq_params, min=-7.0, max=7.0)
        variance = torch.exp(uq_params)
        std_dev = torch.sqrt(variance)
        scale_tril = torch.diag_embed(std_dev.repeat(1, 2))

        dist = distributions.multivariate_normal.MultivariateNormal(
            loc=mean_sincos, scale_tril=scale_tril)
        num_samples = self.bbox_cov_num_samples + 1
        samples_vec = dist.rsample((num_samples,))
        samples_vec_normalized = F.normalize(samples_vec, p=2, dim=-1)

        loss = self._calculate_energy_score(
            samples_vec_normalized, target_sincos, dist_func=self._vector_l2_distance)
        return (loss / avg_factor) * weight


def covariance_output_to_cholesky(pred_bbox_cov: Tensor, event_size: int) -> Tensor:
    """Convert log-variance style covariance parameters to Cholesky factors."""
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
