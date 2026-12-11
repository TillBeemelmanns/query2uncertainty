import torch
from torch import nn as nn

from mmdet.models.losses.utils import weighted_loss
from mmdet3d.registry import MODELS, TASK_UTILS


def get_rdiou(bboxes1, bboxes2):
    x1u, y1u, z1u = bboxes1[:, :, 0], bboxes1[:, :, 1], bboxes1[:, :, 2]
    l1, w1, h1 = bboxes1[:, :, 3], bboxes1[:, :, 4], bboxes1[:, :, 5]
    t1 = torch.sin(bboxes1[:, :, 6]) * torch.cos(bboxes2[:, :, 6])
    
    x2u, y2u, z2u = bboxes2[:, :, 0], bboxes2[:, :, 1], bboxes2[:, :, 2]
    l2, w2, h2 = bboxes2[:, :, 3], bboxes2[:, :, 4], bboxes2[:, :, 5]
    t2 = torch.cos(bboxes1[:, :, 6]) * torch.sin(bboxes2[:, :, 6])

    # we emperically scale the y/z to make their predictions more sensitive.
    x1 = x1u
    y1 = y1u * 2
    z1 = z1u * 2
    x2 = x2u
    y2 = y2u * 2
    z2 = z2u * 2

    # clamp is necessray to aviod inf.
    l1, w1, h1 = torch.clamp(l1, max=10), torch.clamp(w1, max=10), torch.clamp(h1, max=10)
    j1, j2 = torch.ones_like(h2), torch.ones_like(h2)

    volume_1 = l1 * w1 * h1 * j1
    volume_2 = l2 * w2 * h2 * j2

    inter_l = torch.max(x1 - l1 / 2, x2 - l2 / 2)
    inter_r = torch.min(x1 + l1 / 2, x2 + l2 / 2)
    inter_t = torch.max(y1 - w1 / 2, y2 - w2 / 2)
    inter_b = torch.min(y1 + w1 / 2, y2 + w2 / 2)
    inter_u = torch.max(z1 - h1 / 2, z2 - h2 / 2)
    inter_d = torch.min(z1 + h1 / 2, z2 + h2 / 2)
    inter_m = torch.max(t1 - j1 / 2, t2 - j2 / 2)
    inter_n = torch.min(t1 + j1 / 2, t2 + j2 / 2)

    inter_volume = torch.clamp((inter_r - inter_l), min=0) * torch.clamp((inter_b - inter_t), min=0) \
        * torch.clamp((inter_d - inter_u), min=0) * torch.clamp((inter_n - inter_m), min=0)
    
    c_l = torch.min(x1 - l1 / 2, x2 - l2 / 2)
    c_r = torch.max(x1 + l1 / 2, x2 + l2 / 2)
    c_t = torch.min(y1 - w1 / 2, y2 - w2 / 2)
    c_b = torch.max(y1 + w1 / 2, y2 + w2 / 2)
    c_u = torch.min(z1 - h1 / 2, z2 - h2 / 2)
    c_d = torch.max(z1 + h1 / 2, z2 + h2 / 2)
    c_m = torch.min(t1 - j1 / 2, t2 - j2 / 2)
    c_n = torch.max(t1 + j1 / 2, t2 + j2 / 2)

    inter_diag = (x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2 + (t2 - t1)**2
    c_diag = torch.clamp((c_r - c_l), min=0)**2 + torch.clamp((c_b - c_t), min=0)**2 + torch.clamp((c_d - c_u), min=0)**2  + torch.clamp((c_n - c_m), min=0)**2

    union = volume_1 + volume_2 - inter_volume
    u = (inter_diag) / c_diag
    rdiou = inter_volume / union
    return u, rdiou


@weighted_loss
def rd_iou_loss(pred, target):
    """Calculate the IoU loss (1-IoU) of two sets of rotated bounding boxes.
    Note that predictions and targets are one-to-one corresponded.

    Args:
        pred (torch.Tensor): Bbox predictions with shape [N, 7]
            (x, y, z, w, l, h, alpha).
        target (torch.Tensor): Bbox targets (gt) with shape [N, 7]
            (x, y, z, w, l, h, alpha).

    Returns:
        torch.Tensor: IoU loss between predictions and targets.
    """
    u, rdiou = get_rdiou(pred.unsqueeze(0), target.unsqueeze(0))
    u, rdiou = u[0], rdiou[0]

    rdiou_loss_n = rdiou - u
    rdiou_loss_n = torch.clamp(rdiou_loss_n, min=-1.0, max=1.0)
    rdiou_loss_n = 1 - rdiou_loss_n
    return rdiou_loss_n


@TASK_UTILS.register_module()
class RDIoUCost(object):

    def __init__(self, weight=1.):
        self.weight = weight

    def __call__(self, bbox_pred, gt_bboxes):
        u, rdiou = get_rdiou(bbox_pred.unsqueeze(1), gt_bboxes.unsqueeze(0))

        rdiou_cost_n = rdiou - u
        rdiou_cost_n = torch.clamp(rdiou_cost_n, min=-1.0, max = 1.0)
        rdiou_cost_n = 1 - rdiou_cost_n
        return rdiou_cost_n * self.weight


@MODELS.register_module()
class RDIoULoss(nn.Module):
    """Calculate the IoU loss (1-IoU) of rotated bounding boxes.

    Args:
        reduction (str): Method to reduce losses.
            The valid reduction method are none, sum or mean.
        loss_weight (float, optional): Weight of loss. Defaults to 1.0.
    """

    def __init__(self, reduction='mean', loss_weight=1.0):
        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        """Forward function of loss calculation.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [..., 7]
                (x, y, z, w, l, h, alpha).
            target (torch.Tensor): Bbox targets (gt) with shape [..., 7]
                (x, y, z, w, l, h, alpha).
            weight (torch.Tensor | float, optional): Weight of loss.
                Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): Method to reduce losses.
                The valid reduction method are 'none', 'sum' or 'mean'.
                Defaults to None.

        Returns:
            torch.Tensor: IoU loss between predictions and targets.
        """
        if weight is not None and not torch.any(weight > 0):
            return pred.sum() * weight.sum()  # 0
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if weight is not None and weight.dim() > 1:
            weight = weight.mean(-1)
        loss = self.loss_weight * rd_iou_loss(
            pred,
            target,
            weight,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)

        return loss


