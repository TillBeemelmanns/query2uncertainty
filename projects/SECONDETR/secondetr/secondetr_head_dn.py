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

from mmdet3d.registry import MODELS, TASK_UTILS
from mmdet3d.structures.ops.iou3d_calculator import (
    BboxOverlaps3D,
    BboxOverlapsNearest3D,
)
from projects.PETR.petr.utils import normalize_bbox, denormalize_bbox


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
class SECONDETRHeadDN(AnchorFreeHead):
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
                logits_modulation=False,
                logits_mixing=False,
                logits_mixing_alpha=0.9,
                loss_logits_mixing=dict(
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
                 init_cfg=None,
                 normedlinear=False,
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
        if class_weight is not None and (self.__class__ is SECONDETRHeadDN):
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
        self.separate_heads_per_layer = separate_heads_per_layer
        
        self.logits_modulation = logits_modulation
        self.logits_mixing = logits_mixing
        self.logits_mixing_alpha = logits_mixing_alpha
        
        super(SECONDETRHeadDN, self).__init__(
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

        self.bev_embedding = nn.Sequential(
            nn.Linear(self.embed_dims * 2, self.embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dims, self.embed_dims)
        )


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


    def prepare_for_dn(self, batch_size, reference_points, metas):
        self.scalar = 10
        self.bbox_noise_trans = 0
        self.bbox_noise_scale = 1.0
        self.split = 0.75
        if self.training:
            targets = [
                torch.cat((meta['bboxes_3d'].gravity_center,
                           meta['bboxes_3d'].tensor[:, 3:]),
                          dim=1) for meta in metas
            ]
            labels = [meta['labels_3d'] for meta in metas]
            known = [(torch.ones_like(t)).cuda() for t in labels]
            unmask_bbox = unmask_label = torch.cat(known)
            known_num = [t.size(0) for t in targets]
            labels = torch.cat([t for t in labels])
            boxes = torch.cat([t for t in targets])
            batch_idx = torch.cat([torch.full((t.size(0), ), i) for i, t in enumerate(targets)])

            known_indice = torch.nonzero(unmask_label + unmask_bbox)
            known_indice = known_indice.view(-1)
            # add noise
            groups = min(self.scalar, self.num_query // max(known_num))
            known_indice = known_indice.repeat(groups, 1).view(-1)
            known_labels = labels.repeat(groups, 1).view(-1).long().to(reference_points.device)
            known_bid = batch_idx.repeat(groups, 1).view(-1)
            known_bboxs = boxes.repeat(groups, 1).to(reference_points.device)
            known_bbox_center = known_bboxs[:, :3].clone()
            known_bbox_scale = known_bboxs[:, 3:6].clone()
            
            if self.bbox_noise_scale > 0:
                diff = known_bbox_scale / 2 + self.bbox_noise_trans
                rand_prob = torch.rand_like(known_bbox_center) * 2 - 1.0
                known_bbox_center += torch.mul(rand_prob, diff) * self.bbox_noise_scale
                known_bbox_center[..., 0:1] = (known_bbox_center[..., 0:1] - self.pc_range[0]) / (self.pc_range[3] - self.pc_range[0])
                known_bbox_center[..., 1:2] = (known_bbox_center[..., 1:2] - self.pc_range[1]) / (self.pc_range[4] - self.pc_range[1])
                known_bbox_center[..., 2:3] = (known_bbox_center[..., 2:3] - self.pc_range[2]) / (self.pc_range[5] - self.pc_range[2])
                known_bbox_center = known_bbox_center.clamp(min=0.0, max=1.0)
                mask = torch.norm(rand_prob, 2, 1) > self.split
                known_labels[mask] = self.num_classes

            single_pad = int(max(known_num))
            pad_size = int(single_pad * groups)
            padding_bbox = torch.zeros(pad_size, 3).to(reference_points.device)
            padded_reference_points = torch.cat([padding_bbox, reference_points], dim=0).unsqueeze(0).repeat(batch_size, 1, 1)

            if len(known_num):
                map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])  # [1,2, 1,2,3]
                map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(groups)]).long()
            if len(known_bid):
                padded_reference_points[(known_bid.long(), map_known_indice)] = known_bbox_center.to(reference_points.device)


            tgt_size = pad_size + self.num_query
            attn_mask = torch.ones(tgt_size, tgt_size).to(reference_points.device) < 0
            # match query cannot see the reconstruct
            attn_mask[pad_size:, :pad_size] = True
            # reconstruct cannot see each other
            for i in range(groups):
                if i == 0:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                if i == groups - 1:
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
                else:
                    attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                    attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True


            mask_dict = {
                'known_indice': torch.as_tensor(known_indice).long(),
                'batch_idx': torch.as_tensor(batch_idx).to(known_indice.device).long(),
                'map_known_indice': torch.as_tensor(map_known_indice).to(known_indice.device).long(),
                'known_lbs_bboxes': (known_labels, known_bboxs),
                'pad_size': pad_size
            }
        else:
            padded_reference_points = reference_points.unsqueeze(0).repeat(batch_size, 1, 1)
            attn_mask = None
            mask_dict = None

        return padded_reference_points, attn_mask, mask_dict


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

        batch_size, num_feats, input_h, input_w = x.size(0), x.size(1), x.size(2), x.size(3)
        
        reference_points = self.reference_points.weight # [num_query, 3]

        reference_points, attn_mask, mask_dict = self.prepare_for_dn(x.shape[0], reference_points, batch_input_metas)

        query_embeds = self.bev_embedding(pos2embed(reference_points, num_pos_feats=self.embed_dims))

        masks = x.new_zeros((batch_size, input_h, input_w))
        bev_embed = self.bev_embedding(pos2embed(self.coords_bev(input_h, input_w).to(x.device), num_pos_feats=self.embed_dims))
        bev_embed = bev_embed.unsqueeze(0).reshape(1, input_h, input_w, self.embed_dims).repeat(batch_size, 1, 1, 1).permute(0, 3, 1, 2)

        outs_dec, inter_ref_pts = self.transformer(
            x, masks, query_embeds, bev_embed, 
            reg_branch=self.reg_branches, reference_points=reference_points,
            aam=None, encoding=self.bev_embedding, attn_masks=attn_mask, pts_feats=feats[1])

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

        if mask_dict and mask_dict['pad_size'] > 0:
            output_known_class = all_cls_scores[:, :, :mask_dict['pad_size'], :]
            output_known_coord = all_bbox_preds[:, :, :mask_dict['pad_size'], :]
            outputs_class = all_cls_scores[:, :, mask_dict['pad_size']:, :]
            outputs_coord = all_bbox_preds[:, :, mask_dict['pad_size']:, :]
            mask_dict['output_known_lbs_bboxes'] = (output_known_class, output_known_coord)
            if self.logits_modulation:
                outputs_class = outputs_class * (1. - torch.tanh(outputs_class.var(dim=0)))
            outs = {
                'all_cls_scores': outputs_class,
                'all_bbox_preds': outputs_coord,
                'all_feature_vec': outs_dec,
                'enc_cls_scores': None,
                'enc_bbox_preds': None,
                'dn_mask_dict': mask_dict
            }
        else:
            if self.logits_modulation:
                all_cls_scores = all_cls_scores * (1. - torch.tanh(all_cls_scores.var(dim=0)))
            outs = {
                'all_cls_scores': all_cls_scores,
                'all_bbox_preds': all_bbox_preds,
                'all_feature_vec': outs_dec,
                'enc_cls_scores': None,
                'enc_bbox_preds': None,
                'dn_mask_dict': None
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

    def get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, src in enumerate(indices)])
        src_idx = torch.cat([src for src in indices])
        return batch_idx, src_idx

    def loss_by_feat_single(
        self,
        batch_cls_scores: Tensor,  # bs,num_q,num_cls
        batch_bbox_preds: Tensor,  # bs,num_q,10
        batch_gt_instances_3d: InstanceList
    ) -> Tuple[Tensor, Tensor]:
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

        batch_cls_scores_cloned = batch_cls_scores.clone()

        # classification loss
        batch_cls_scores = batch_cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                batch_cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        
        # Logits Mixing Implementation 
        batch_idx, src_idx = self.get_src_permutation_idx(pos_inds_list)  # [P], [P]
        P = src_idx.numel()
        loss_logits_mixing = batch_cls_scores_cloned.new_tensor(0.0)

        if P > 0 and self.logits_mixing:
            B, Q, C = batch_cls_scores_cloned.shape
            device = batch_cls_scores_cloned.device
            alpha = float(self.logits_mixing_alpha)

            # Gather positive logits
            pos_logits = batch_cls_scores_cloned[batch_idx, src_idx, :]   # [P, C]

            # Gather positive labels aligned with pos_inds_list (this fixes your mismatch)
            pos_labels = []
            for b in range(len(pos_inds_list)):
                if pos_inds_list[b].numel() > 0:
                    pos_labels.append(labels_list[b][pos_inds_list[b]])
            pos_labels = torch.cat(pos_labels, dim=0).to(device).long()    # [P]
            assert pos_labels.numel() == pos_logits.size(0), \
                f"Mismatch: pos_labels={pos_labels.numel()} vs pos_logits={pos_logits.size(0)}"

            # Per-class mean logits (rows: class k, values: mean logit vector in R^C)
            sums = pos_logits.new_zeros((C, C))                           # [C, C]
            sums.index_add_(0, pos_labels, pos_logits)                    # add each pos row to its class row
            counts = pos_logits.new_zeros(C)                              # [C]
            counts.index_add_(0, pos_labels, pos_logits.new_ones(P))      # counts per class
            mean_logits = sums / counts.clamp_min(1.0).unsqueeze(1)       # [C, C]
            mean_logits = mean_logits.detach()

            # Mixed predictions for positives (or set mixed_pos_logits = pos_logits to do "soft targets only")
            mixed_pos_logits = alpha * pos_logits + (1.0 - alpha) * mean_logits[pos_labels]

            # Soft targets: one-hot smoothed over seen classes, excluding the true class
            pos_targets = torch.nn.functional.one_hot(pos_labels, num_classes=C).to(pos_logits.dtype)  # [P, C]
            seen = (counts > 0).to(pos_logits.dtype)                           # [C]
            seen_wo_true = seen.unsqueeze(0).repeat(P, 1)                      # [P, C]
            seen_wo_true.scatter_(1, pos_labels.view(-1, 1), 0.0)
            denom = seen_wo_true.sum(dim=1, keepdim=True).clamp_min(1.0)       # [P, 1]
            soft = pos_targets * alpha + (1.0 - alpha) * (seen_wo_true / denom)

            # Mixing loss on positives only
            loss_logits_mixing = self.loss_logits_mixing(
                mixed_pos_logits, soft, avg_factor=max(P, 1)
            )
        else:
            loss_logits_mixing = batch_cls_scores_cloned.new_tensor(0.0)
        
        loss_cls = self.loss_cls(batch_cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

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

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_logits_mixing = torch.nan_to_num(loss_logits_mixing)

        return loss_cls, loss_bbox, loss_logits_mixing


    def prepare_for_loss(self, mask_dict):
        """
        prepare dn components to calculate loss
        Args:
            mask_dict: a dict that contains dn information
        """
        output_known_class, output_known_coord = mask_dict['output_known_lbs_bboxes']
        known_labels, known_bboxs = mask_dict['known_lbs_bboxes']
        map_known_indice = mask_dict['map_known_indice'].long()
        known_indice = mask_dict['known_indice'].long()
        batch_idx = mask_dict['batch_idx'].long()
        bid = batch_idx[known_indice]
        if len(output_known_class) > 0:
            output_known_class = output_known_class.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
            output_known_coord = output_known_coord.permute(1, 2, 0, 3)[(bid, map_known_indice)].permute(1, 0, 2)
        num_tgt = known_indice.numel()
        return known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt


    def dn_loss_single(self,
                       cls_scores,
                       bbox_preds,
                       known_bboxs,
                       known_labels,
                       num_total_pos=None):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images. Shape [bs, num_query, cls_out_channels].
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate (cx, cy, w, h) and
                shape [bs, num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs from
                a single decoder layer.
        """
        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 3.14159 / 6 * self.split * self.split * self.split  # positive rate
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))
        bbox_weights = torch.ones_like(bbox_preds)
        label_weights = torch.ones_like(known_labels)
        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores,
            known_labels.long(),
            label_weights,
            avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(known_bboxs)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights
        bbox_weights[:, 6:8] = 0  # dn alaways reduce the mAOE, which is useless when training for a long time.
        loss_bbox = self.loss_bbox(
            bbox_preds[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)

        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)

        return loss_cls, loss_bbox, torch.tensor(0.0, device=cls_scores.device)  # no mixing loss for dn head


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

        losses_cls, losses_bbox, losses_mix = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores, all_bbox_preds,
            batch_gt_instances_3d_list
        )

        loss_dict = dict()
        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_mix'] = losses_mix[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i, loss_mix_i in zip(losses_cls[:-1], losses_bbox[:-1], losses_mix[:-1]):
            # 0. dim tensor
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_mix'] = loss_mix_i
            num_dec_layer += 1
        
        if preds_dicts['dn_mask_dict'] is not None:
            known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt = \
                self.prepare_for_loss(preds_dicts['dn_mask_dict'])
            all_known_bboxs_list = [known_bboxs for _ in range(num_dec_layers)]
            all_known_labels_list = [known_labels for _ in range(num_dec_layers)]
            all_num_tgts_list = [num_tgt for _ in range(num_dec_layers)]
            dn_losses_cls, dn_losses_bbox, dn_losses_mix = multi_apply(
                self.dn_loss_single, output_known_class, output_known_coord,
                all_known_bboxs_list, all_known_labels_list, all_num_tgts_list)
            
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_mix'] = dn_losses_mix[-1]
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i, loss_mix_i in zip(dn_losses_cls[:-1], dn_losses_bbox[:-1], dn_losses_mix[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_mix'] = loss_mix_i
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
            
            if 'bboxes_per_layer' in preds:
                bboxes_per_layer = preds['bboxes_per_layer']
                bboxes_per_layer[:, :, 2] = bboxes_per_layer[:, :, 2] - \
                    bboxes_per_layer[:, :, 5] * 0.5
                bboxes_per_layer = bboxes_per_layer.permute(1, 0, 2) # TODO Why
                results.bboxes_3d_per_layer = bboxes_per_layer.cpu()

            if 'feature_density' in preds:
                results.feature_density = preds['feature_density'].cpu()
                
            if 'logits' in preds:
                results.logits = preds['logits'].cpu()
                
            if 'feature' in preds:
                results.feature = preds['feature'].cpu()

            ret_list.append(results)
        
        return ret_list



@MODELS.register_module()
class SECONDETRHeadDNTCD(SECONDETRHeadDN):
    """SECONDETRHeadDN with TCD (Task-aligned Calibration with Detection) Loss."""
    
    def __init__(self, *args, **kwargs):
        super(SECONDETRHeadDNTCD, self).__init__(*args, **kwargs)
        # Initialize IoU calculator for TCD loss
        self.iou = BboxOverlapsNearest3D('lidar')
    
    def loss_by_feat_single(self,
                            batch_cls_scores: Tensor,
                            batch_bbox_preds: Tensor,
                            batch_gt_instances_3d: InstanceList) -> Tuple[Tensor, ...]:
        """Loss function with TCD calibration loss added."""
        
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
        
        # Classification loss
        batch_cls_scores_flat = batch_cls_scores.reshape(-1, self.cls_out_channels)
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(batch_cls_scores_flat.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)
        
        loss_cls = self.loss_cls(
            batch_cls_scores_flat, labels, label_weights, avg_factor=cls_avg_factor)
        
        # Compute the average number of gt boxes across all gpus
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        
        # Regression L1 loss
        batch_bbox_preds_flat = batch_bbox_preds.reshape(-1, batch_bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights
        
        loss_bbox = self.loss_bbox(
            batch_bbox_preds_flat[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)
        
        # TCD Loss Calculation
        sigmoid_cls_scores = batch_cls_scores_flat.sigmoid()
        
        # d_cls component (Equation 7)
        # One-hot encode labels, handling background class
        one_hot_labels = F.one_hot(
            labels, num_classes=self.cls_out_channels + 1)[..., :-1].float()
        
        # Average confidence vs. average accuracy across the batch
        avg_pred_conf = torch.mean(sigmoid_cls_scores, dim=0)
        avg_gt_accur = torch.mean(one_hot_labels, dim=0)
        loss_tcd_cls = torch.abs(avg_pred_conf - avg_gt_accur).mean()
        
        # d_det component (Equation 8)
        # Calculate IoU for positive predictions
        iou = self.iou(
            batch_bbox_preds_flat[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            is_aligned=True
        ).detach()  # Detach as TCD should only calibrate confidence
        
        # Get the max confidence score for each positive prediction
        max_conf, _ = torch.max(sigmoid_cls_scores[isnotnan], 1)
        
        # Absolute difference between IoU and max confidence
        loss_tcd_det = torch.abs(iou - max_conf).mean()
        
        # Final TCD Loss (Equation 9)
        loss_tcd = 0.2 * (loss_tcd_cls + loss_tcd_det)
        
        # Handle NaN values
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_tcd = torch.nan_to_num(loss_tcd)
        
        return loss_cls, loss_bbox, loss_tcd

    def loss_by_feat(self,
                    batch_gt_instances_3d: InstanceList,
                    preds_dicts: Dict[str, Tensor],
                    batch_gt_instances_3d_ignore: OptInstanceList = None) -> Dict:
        """Compute loss of the head including TCD loss."""
        
        assert batch_gt_instances_3d_ignore is None
        
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        
        num_dec_layers = len(all_cls_scores)
        batch_gt_instances_3d_list = [
            batch_gt_instances_3d for _ in range(num_dec_layers)
        ]
        
        # Get losses from all decoder layers (only for main queries, not DN)
        losses_cls, losses_bbox, losses_tcd = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores, all_bbox_preds,
            batch_gt_instances_3d_list
        )
        
        loss_dict = dict()
        # Loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_tcd'] = losses_tcd[-1]
        
        # Loss from other decoder layers
        for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_tcd_i) in enumerate(
            zip(losses_cls[:-1], losses_bbox[:-1], losses_tcd[:-1])
        ):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_tcd'] = loss_tcd_i
        
        # Handle DN losses
        if preds_dicts['dn_mask_dict'] is not None:
            known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt = \
                self.prepare_for_loss(preds_dicts['dn_mask_dict'])
            all_known_bboxs_list = [known_bboxs for _ in range(num_dec_layers)]
            all_known_labels_list = [known_labels for _ in range(num_dec_layers)]
            all_num_tgts_list = [num_tgt for _ in range(num_dec_layers)]
            dn_losses_cls, dn_losses_bbox, dn_losses_tcd = multi_apply(
                self.dn_loss_single, output_known_class, output_known_coord,
                all_known_bboxs_list, all_known_labels_list, all_num_tgts_list)
            
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            loss_dict['dn_loss_tcd'] = dn_losses_tcd[-1]
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i, loss_tcd_i in zip(dn_losses_cls[:-1], dn_losses_bbox[:-1], dn_losses_tcd[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                loss_dict[f'd{num_dec_layer}.dn_loss_tcd'] = loss_tcd_i
                num_dec_layer += 1
        
        return loss_dict


@MODELS.register_module()
class SECONDETRHeadDNTCDv2(SECONDETRHeadDNTCD):
    """SECONDETRHeadDN with TCD (Task-aligned Calibration with Detection) Loss."""
    
    def __init__(self, *args, **kwargs):
        super(SECONDETRHeadDNTCDv2, self).__init__(*args, **kwargs)
        # Initialize IoU calculator for TCD loss
        self.iou = BboxOverlapsNearest3D('lidar')
        self.tcd_weight = 0.5

    def loss_by_feat_single(self,
                            batch_cls_scores: Tensor,
                            batch_bbox_preds: Tensor,
                            batch_gt_instances_3d: InstanceList) -> Tuple[Tensor, ...]:
        """Loss function with TCD calibration loss added."""
        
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
        
        # Classification loss
        batch_cls_scores_flat = batch_cls_scores.reshape(-1, self.cls_out_channels)
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(batch_cls_scores_flat.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)
        
        loss_cls = self.loss_cls(
            batch_cls_scores_flat, labels, label_weights, avg_factor=cls_avg_factor)
        
        # Compute the average number of gt boxes across all gpus
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        
        # Regression L1 loss
        batch_bbox_preds_flat = batch_bbox_preds.reshape(-1, batch_bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights
        
        loss_bbox = self.loss_bbox(
            batch_bbox_preds_flat[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)
        
        # TCD Loss Calculation
        sigmoid_cls_scores = batch_cls_scores_flat.sigmoid()
        
        # d_cls component (Equation 7)
        one_hot_labels = torch.zeros_like(sigmoid_cls_scores)
        pos_mask = labels < self.num_classes
        one_hot_labels[pos_mask] = F.one_hot(
            labels[pos_mask],
            num_classes=self.cls_out_channels
        ).float()
        
        avg_pred_conf = sigmoid_cls_scores.mean(dim=0)
        avg_gt_accur = one_hot_labels.mean(dim=0)
        loss_tcd_cls = torch.abs(avg_pred_conf - avg_gt_accur).mean()
        
        # d_det component (Equation 8)
        # Only for matched queries
        pos_bbox_preds = batch_bbox_preds_flat[pos_mask, :self.code_size]
        pos_bbox_targets = normalized_bbox_targets[pos_mask, :self.code_size]
        
        # Check for finite values
        valid = torch.isfinite(pos_bbox_targets).all(dim=-1)
        
        iou = self.iou(
            denormalize_bbox(pos_bbox_preds[valid]),
            denormalize_bbox(pos_bbox_targets[valid]),
            is_aligned=True
        )
        
        # Get confidence of assigned class
        pos_labels = labels[pos_mask][valid]
        pos_scores = sigmoid_cls_scores[pos_mask][valid]
        assigned_conf = pos_scores.gather(1, pos_labels.unsqueeze(1)).squeeze(1)
        
        loss_tcd_det = torch.abs(iou - assigned_conf).mean()
        
        # Final TCD Loss (Equation 9)
        loss_tcd = self.tcd_weight * (loss_tcd_cls + loss_tcd_det)
        
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        loss_tcd = torch.nan_to_num(loss_tcd)
        return loss_cls, loss_bbox, loss_tcd

    # def dn_loss_single(self,
    #                    cls_scores,
    #                    bbox_preds,
    #                    known_bboxs,
    #                    known_labels,
    #                    num_total_pos=None):
    #     """Loss function for DN branch with TCD calibration."""
        
    #     # Classification loss
    #     cls_scores_flat = cls_scores.reshape(-1, self.cls_out_channels)
    #     cls_avg_factor = num_total_pos * 3.14159 / 6 * self.split * self.split * self.split
    #     if self.sync_cls_avg_factor:
    #         cls_avg_factor = reduce_mean(cls_scores.new_tensor([cls_avg_factor]))
    #     cls_avg_factor = max(cls_avg_factor, 1)
        
    #     bbox_weights = torch.ones_like(bbox_preds)
    #     label_weights = torch.ones_like(known_labels)
        
    #     loss_cls = self.loss_cls(
    #         cls_scores_flat,
    #         known_labels.long(),
    #         label_weights,
    #         avg_factor=cls_avg_factor)
        
    #     # Compute the average number of gt boxes across all gpus
    #     num_total_pos = loss_cls.new_tensor([num_total_pos])
    #     num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        
    #     # Regression L1 loss
    #     bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(-1))
    #     normalized_bbox_targets = normalize_bbox(known_bboxs, self.pc_range)
    #     isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
    #     bbox_weights = bbox_weights * self.code_weights
    #     bbox_weights[:, 6:8] = 0  # DN always reduces the mAOE
        
    #     loss_bbox = self.loss_bbox(
    #         bbox_preds_flat[isnotnan, :self.code_size],
    #         normalized_bbox_targets[isnotnan, :self.code_size],
    #         bbox_weights[isnotnan, :self.code_size],
    #         avg_factor=num_total_pos)
        
    #     # TCD Loss for DN branch
    #     sigmoid_cls_scores = cls_scores_flat.sigmoid()
        
    #     # d_cls component
    #     one_hot_labels = torch.zeros_like(sigmoid_cls_scores)
    #     # In DN, some labels might be set to self.num_classes as negatives
    #     valid_mask = known_labels < self.num_classes
    #     if valid_mask.sum() > 0:
    #         one_hot_labels[valid_mask] = F.one_hot(
    #             known_labels[valid_mask].long(),
    #             num_classes=self.cls_out_channels
    #         ).float()
        
    #     avg_pred_conf = sigmoid_cls_scores.mean(dim=0)
    #     avg_gt_accur = one_hot_labels.mean(dim=0)
    #     loss_tcd_cls = torch.abs(avg_pred_conf - avg_gt_accur).mean()
        
    #     # d_det component - only for valid positive labels
    #     # Combine both conditions: finite values AND valid labels
    #     valid_labels_mask = known_labels < self.num_classes
    #     valid_combined = isnotnan & valid_labels_mask
        
    #     if valid_combined.sum() > 0:
    #         iou = self.iou(
    #             denormalize_bbox(bbox_preds_flat[valid_combined, :self.code_size]),
    #             denormalize_bbox(normalized_bbox_targets[valid_combined, :self.code_size]),
    #             is_aligned=True
    #         ).detach()
            
    #         # Get confidence of assigned class
    #         dn_labels = known_labels[valid_combined].long()
    #         dn_scores = sigmoid_cls_scores[valid_combined]
            
    #         assigned_conf = dn_scores.gather(1, dn_labels.unsqueeze(1)).squeeze(1)
            
    #         loss_tcd_det = torch.abs(iou - assigned_conf).mean()
    #     else:
    #         loss_tcd_det = torch.tensor(0.0, device=cls_scores.device)
        
    #     # Final TCD Loss
    #     loss_tcd = self.tcd_weight * (loss_tcd_cls + loss_tcd_det)
        
    #     # Handle NaN values
    #     loss_cls = torch.nan_to_num(loss_cls)
    #     loss_bbox = torch.nan_to_num(loss_bbox)
    #     loss_tcd = torch.nan_to_num(loss_tcd)
        
    #     return loss_cls, loss_bbox, loss_tcd


@MODELS.register_module()
class SECONDETRHeadDNBPC(SECONDETRHeadDN):
    """
    SECONDETRHeadDN with BPC (Bridging Precision and Confidence) Loss.
    
    Args:
        loss_bpc_weight (float): Weight for the BPC loss term. Defaults to 1.0.
        bpc_threshold (float): Confidence threshold to distinguish between
            confident and not-confident predictions. Defaults to 0.5.
    """
    
    def __init__(self,
                 *args,
                 loss_bpc_weight=1.0,
                 bpc_threshold=0.5,
                 **kwargs):
        super(SECONDETRHeadDNBPC, self).__init__(*args, **kwargs)
        self.loss_bpc_weight = loss_bpc_weight
        self.bpc_threshold = bpc_threshold
    
    def loss_by_feat_single(self,
                            batch_cls_scores: Tensor,
                            batch_bbox_preds: Tensor,
                            batch_gt_instances_3d: InstanceList) -> Tuple[Tensor, ...]:
        """Compute losses for a single decoder layer, including the BPC loss."""
        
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
        
        # Classification loss
        batch_cls_scores_flat = batch_cls_scores.reshape(-1, self.cls_out_channels)
        cls_avg_factor = num_total_pos * 1.0 + num_total_neg * self.bg_cls_weight
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(batch_cls_scores_flat.new_tensor([cls_avg_factor]))
        cls_avg_factor = max(cls_avg_factor, 1)
        
        loss_cls = self.loss_cls(
            batch_cls_scores_flat, labels, label_weights, avg_factor=cls_avg_factor)
        
        # Compute the average number of gt boxes across all gpus
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()
        
        # Regression L1 loss
        batch_bbox_preds_flat = batch_bbox_preds.reshape(-1, batch_bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights
        
        loss_bbox = self.loss_bbox(
            batch_bbox_preds_flat[isnotnan, :self.code_size],
            normalized_bbox_targets[isnotnan, :self.code_size],
            bbox_weights[isnotnan, :self.code_size],
            avg_factor=num_total_pos)
        
        # BPC Loss Calculation
        with torch.no_grad():
            confidences, _ = batch_cls_scores_flat.sigmoid().max(dim=1)
            accurate_mask = (labels != self.num_classes)
            inaccurate_mask = (labels == self.num_classes)
            conf_mask = confidences >= self.bpc_threshold
            not_conf_mask = confidences < self.bpc_threshold
        
        s = confidences
        s_ac = s[accurate_mask & conf_mask]
        s_an = s[accurate_mask & not_conf_mask]
        s_ic = s[inaccurate_mask & conf_mask]
        s_in = s[inaccurate_mask & not_conf_mask]
        
        # Differentiable proxies based on official BPC repository
        tAC = (s_ac * torch.tanh(s_ac)).sum()
        tAN = (s_an * (1 - torch.tanh(s_an))).sum()
        tIC = (s_ic * torch.tanh(s_ic)).sum()
        tIN = (s_in * (1 - torch.tanh(s_in))).sum()
        
        numerator = tAN + tIC
        denominator = tAC + tIN
        loss_bpc = torch.log(1 + numerator / (denominator + 1e-8))
        loss_bpc = torch.nan_to_num(loss_bpc)
        loss_bpc *= self.loss_bpc_weight
        
        # Handle NaN values
        loss_cls = torch.nan_to_num(loss_cls)
        loss_bbox = torch.nan_to_num(loss_bbox)
        
        return loss_cls, loss_bbox, loss_bpc
    
    def loss_by_feat(self,
                    batch_gt_instances_3d: InstanceList,
                    preds_dicts: Dict[str, Tensor],
                    batch_gt_instances_3d_ignore: OptInstanceList = None) -> Dict:
        """Compute loss of the head including BPC loss."""
        
        assert batch_gt_instances_3d_ignore is None
        
        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        
        num_dec_layers = len(all_cls_scores)
        batch_gt_instances_3d_list = [
            batch_gt_instances_3d for _ in range(num_dec_layers)
        ]
        
        # Get losses from all decoder layers (only for main queries, not DN)
        losses_cls, losses_bbox, losses_bpc = multi_apply(
            self.loss_by_feat_single,
            all_cls_scores, all_bbox_preds,
            batch_gt_instances_3d_list
        )
        
        loss_dict = dict()
        # Loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]
        loss_dict['loss_bpc'] = losses_bpc[-1]
        
        # Loss from other decoder layers
        for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_bpc_i) in enumerate(
            zip(losses_cls[:-1], losses_bbox[:-1], losses_bpc[:-1])
        ):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            loss_dict[f'd{num_dec_layer}.loss_bpc'] = loss_bpc_i
        
        # Handle DN losses (without BPC)
        if preds_dicts['dn_mask_dict'] is not None:
            known_labels, known_bboxs, output_known_class, output_known_coord, num_tgt = \
                self.prepare_for_loss(preds_dicts['dn_mask_dict'])
            all_known_bboxs_list = [known_bboxs for _ in range(num_dec_layers)]
            all_known_labels_list = [known_labels for _ in range(num_dec_layers)]
            all_num_tgts_list = [num_tgt for _ in range(num_dec_layers)]
            dn_losses_cls, dn_losses_bbox, _ = multi_apply(
                self.dn_loss_single, output_known_class, output_known_coord,
                all_known_bboxs_list, all_known_labels_list, all_num_tgts_list)
            
            loss_dict['dn_loss_cls'] = dn_losses_cls[-1]
            loss_dict['dn_loss_bbox'] = dn_losses_bbox[-1]
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i in zip(dn_losses_cls[:-1], dn_losses_bbox[:-1]):
                loss_dict[f'd{num_dec_layer}.dn_loss_cls'] = loss_cls_i
                loss_dict[f'd{num_dec_layer}.dn_loss_bbox'] = loss_bbox_i
                num_dec_layer += 1
        
        return loss_dict