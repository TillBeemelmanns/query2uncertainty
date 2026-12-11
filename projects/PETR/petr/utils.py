from collections import Counter

import numpy as np
import torch
from mmengine.structures import InstanceData
from sklearn.cluster import DBSCAN

from mmdet3d.structures.bbox_3d import LiDARInstance3DBoxes
from mmdet3d.structures.bbox_3d.utils import limit_period
from mmdet3d.structures.ops.iou3d_calculator import (
    BboxOverlaps3D,
    BboxOverlapsNearest3D,
    bbox_overlaps_3d,
    bbox_overlaps_nearest_3d,
)

from .match_cost import bbox_overlaps


def normalize_bbox(bboxes, pc_range=None):

    cx = bboxes[..., 0:1]
    cy = bboxes[..., 1:2]
    cz = bboxes[..., 2:3]
    length = bboxes[..., 3:4].log()
    width = bboxes[..., 4:5].log()
    height = bboxes[..., 5:6].log()

    rot = -bboxes[..., 6:7] - np.pi / 2
    rot = limit_period(rot, period=np.pi * 2)
    if bboxes.size(-1) > 7:
        vx = bboxes[..., 7:8]
        vy = bboxes[..., 8:9]
        normalized_bboxes = torch.cat(
            (cx, cy, length, width, cz, height, rot.sin(), rot.cos(), vx, vy),
            dim=-1)
    else:
        normalized_bboxes = torch.cat(
            (cx, cy, length, width, cz, height, rot.sin(), rot.cos()), dim=-1)
    return normalized_bboxes


def denormalize_bbox(normalized_bboxes, pc_range=None):
    # rotation
    rot_sine = normalized_bboxes[..., 6:7]

    rot_cosine = normalized_bboxes[..., 7:8]
    rot = torch.atan2(rot_sine, rot_cosine)
    rot = -rot - np.pi / 2
    rot = limit_period(rot, period=np.pi * 2)

    # center in the bev
    cx = normalized_bboxes[..., 0:1]
    cy = normalized_bboxes[..., 1:2]
    cz = normalized_bboxes[..., 4:5]

    # size
    length = normalized_bboxes[..., 2:3]
    width = normalized_bboxes[..., 3:4]
    height = normalized_bboxes[..., 5:6]

    width = width.exp()
    length = length.exp()
    height = height.exp()
    if normalized_bboxes.size(-1) > 8:
        # velocity
        vx = normalized_bboxes[..., 8:9]
        vy = normalized_bboxes[..., 9:10]
        denormalized_bboxes = torch.cat(
            [cx, cy, cz, length, width, height, rot, vx, vy], dim=-1)
    else:
        denormalized_bboxes = torch.cat(
            [cx, cy, cz, length, width, height, rot], dim=-1)

    return denormalized_bboxes


def ntc(nuscenes_tensor):
    """
    Converts a tensor of NuScenes bounding boxes (cx, cy, length, width)
    to a tensor of Cartesian coordinates (x1, y1, x2, y2).

    Args:
        nuscenes_tensor (np.ndarray): Input tensor of shape [N, 4],
                                      where each row is (cx, cy, length, width).
                                      
    Returns:
        np.ndarray: Output tensor of shape [N, 4], where each row is (x1, y1, x2, y2).
    """
    # Extract center coordinates, length, and width
    cx = nuscenes_tensor[:, 0]
    cy = nuscenes_tensor[:, 1]
    length = nuscenes_tensor[:, 2]
    width = nuscenes_tensor[:, 3]
    
    # Calculate half-length and half-width
    half_length = length / 2
    half_width = width / 2
    
    # Calculate top-left corner (x1, y1)
    x1 = cx - half_length
    y1 = cy - half_width
    
    # Calculate bottom-right corner (x2, y2)
    x2 = cx + half_length
    y2 = cy + half_width
    
    # Stack the results into a new tensor
    cartesian_tensor = torch.stack((x1, y1, x2, y2), axis=1)
    
    return cartesian_tensor


def average_merging_bbox_results(bbox_results_list):
    """Combine bounding box results from multiple heads by averaging.

    Args:
        bbox_results_list (list): List of bbox results from different heads.
            Each item in the list corresponds to one head and contains
            a tuple of (bboxes, scores, labels).

    Returns:
        list: Combined bounding box results as a tuple (bboxes, scores, labels).
    """
    num_heads = len(bbox_results_list)

    all_bboxes = []
    all_scores = []
    all_labels = []
    all_bboxes_per_layer = []

    for head_idx in range(num_heads):
        bboxes = bbox_results_list[head_idx][0]["bboxes_3d"].tensor
        scores = bbox_results_list[head_idx][0]["scores_3d"]
        labels = bbox_results_list[head_idx][0]["labels_3d"]
        if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
            bboxes_per_layer = bbox_results_list[head_idx][0]['bboxes_3d_per_layer']
            all_bboxes_per_layer.append(bboxes_per_layer)

        all_bboxes.append(bboxes)
        all_scores.append(scores)
        all_labels.append(labels)
        
    # Stack all predictions and average
    stacked_bboxes = torch.stack(all_bboxes, dim=0)  # Shape: [num_heads, num_boxes, 7]
    stacked_scores = torch.stack(all_scores, dim=0)  # Shape: [num_heads, num_boxes, num_classes]
    stacked_labels = torch.stack(all_labels, dim=0)
    if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
        stacked_bboxes_per_layer = torch.stack(all_bboxes_per_layer, dim=0)

    avg_bboxes = torch.mean(stacked_bboxes, dim=0)  # Shape: [num_boxes, 7]
    avg_scores = torch.mean(stacked_scores, dim=0)  # Shape: [num_boxes, num_classes]
    if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
        avg_bboxes_per_layer = torch.mean(stacked_bboxes_per_layer, dim=0)

    final_labels = []
    for box_idx in range(stacked_labels.shape[1]):  # Iterate over boxes
        labels_for_box = stacked_labels[:, box_idx]  # [num_heads]
        label_counts = Counter(labels_for_box.tolist())
        most_common_labels = label_counts.most_common()
        
        # Check for tie
        if len(most_common_labels) > 1 and most_common_labels[0][1] == most_common_labels[1][1]:
            # There is a tie; break it using the highest average score
            tied_labels = [label for label, count in most_common_labels if count == most_common_labels[0][1]]
            #best_label_alternative = max(tied_labels, key=lambda label: max(score for l, score in zip(stacked_labels[:,box_idx], stacked_scores[:,box_idx]) if l == label))
            tied_mask = (stacked_labels[:,box_idx].unsqueeze(0) == torch.tensor(tied_labels).unsqueeze(1))

            # Find the maximum score for each tied label using masked selection
            tied_scores = tied_mask * stacked_scores[:,box_idx]
            max_scores, _ = tied_scores.max(dim=1)

            # Find the tied label with the highest maximum score
            _, index = max_scores.max(dim=0)
            best_label = tied_labels[index]
        else:
            # No tie or already resolved
            best_label = most_common_labels[0][0]

        final_labels.append(best_label)

    final_labels = torch.tensor(final_labels)

    # Return the combined results
    bbox_results_list[head_idx][0]["bboxes_3d"].tensor = avg_bboxes
    final_bboxes = bbox_results_list[head_idx][0]["bboxes_3d"]

    if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
        combined_results = [
        {'bboxes_3d': final_bboxes,
        'scores_3d': avg_scores,
        'labels_3d': final_labels,
        'bboxes_3d_per_layer': avg_bboxes_per_layer}
        ]
    else:   
        combined_results = [
            {'bboxes_3d': final_bboxes,
            'scores_3d': avg_scores,
            'labels_3d': final_labels}
        ]

    return combined_results


def selection_and_average_merging_bbox_results(bbox_results_list, iou_thr=0.5):
    """Combine bounding box results from multiple heads by averaging the regression outout
    and the scores. It bases on the computed IOU between bboxes.
    The label is selected by a majority voting system.

    Args:
        bbox_results_list (list): List of bbox results from different heads.
            Each item in the list corresponds to one head and contains
            a tuple of (bboxes, scores, labels).

    Returns:
        list: Combined bounding box results as a tuple (bboxes, scores, labels).
    """
    num_heads = len(bbox_results_list)

    all_bboxes = []
    all_scores = []
    all_labels = []
    all_bboxes_per_layer = []

    for head_idx in range(num_heads):
        bboxes = bbox_results_list[head_idx][0]["bboxes_3d"].tensor
        scores = bbox_results_list[head_idx][0]["scores_3d"]
        labels = bbox_results_list[head_idx][0]["labels_3d"]
        if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
            bboxes_per_layer = bbox_results_list[head_idx][0]['bboxes_3d_per_layer']
            all_bboxes_per_layer.append(bboxes_per_layer)

        all_bboxes.append(bboxes)
        all_scores.append(scores)
        all_labels.append(labels)
        
    # Stack all predictions and average
    stacked_bboxes = torch.stack(all_bboxes, dim=1)    # Shape: [num_boxes, num_heads, 9]
    stacked_scores = torch.stack(all_scores, dim=0)  # Shape: [num_heads, num_boxes]
    stacked_labels = torch.stack(all_labels, dim=0)
    if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
        stacked_bboxes_per_layer = torch.stack(all_bboxes_per_layer, dim=2)
    
    transposed_labels = stacked_labels.t()  # Shape: [num_boxes, num_heads]
    transposed_scores = stacked_scores.t()
    final_labels = []
    final_scores = []
    for box_idx in range(stacked_labels.shape[1]):
        iou_box = bbox_overlaps(ntc(stacked_bboxes[box_idx,:,[0,1,3,4]]),ntc(stacked_bboxes[box_idx,:,[0,1,3,4]]))
        #iou_box = bbox_overlaps_3d(stacked_bboxes[box_idx,:,:],stacked_bboxes[box_idx,:,:], mode='iou', coordinate='lidar')
        row_sums = torch.sum(iou_box, dim=1)
        max_row_sum_index = torch.argmax(row_sums)
        neg_indices = torch.where(iou_box[max_row_sum_index] < iou_thr)[0]
        pos_indices = torch.where(iou_box[max_row_sum_index] > iou_thr)[0]
        stacked_bboxes[box_idx, neg_indices, :] = 0.0

        labels_for_box = transposed_labels[box_idx, pos_indices]  # [num_heads]
        scores_for_box = transposed_scores[box_idx, pos_indices]

        label_counts = Counter(labels_for_box.tolist())
        most_common_labels = label_counts.most_common()
        final_labels.append(most_common_labels[0][0])
        final_scores.append(scores_for_box.mean())


    #CALC MEANS
    non_zero_mask = stacked_bboxes != 0.0
    masked_bboxes = torch.where(non_zero_mask, stacked_bboxes, torch.tensor(float('nan')))
    mean_bboxes = torch.nanmean(masked_bboxes, dim=1)


    #avg_bboxes = torch.mean(stacked_bboxes, dim=0)  # Shape: [num_boxes, 7]
    #avg_scores = torch.mean(stacked_scores, dim=0)  # Shape: [num_boxes, num_classes]
    if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
        expanded_tensor = non_zero_mask.unsqueeze(0)
        non_zero_mask_extended_per_layer = expanded_tensor.repeat(6, 1, 1, 1)
        masked_bboxes_per_layer = torch.where(non_zero_mask_extended_per_layer, stacked_bboxes_per_layer, torch.tensor(float('nan')))
        mean_bboxes_per_layer = torch.nanmean(masked_bboxes_per_layer, dim=2)

    final_labels = torch.tensor(final_labels)
    final_scores = torch.tensor(final_scores)
    # Return the combined results
    bbox_results_list[head_idx][0]["bboxes_3d"].tensor = mean_bboxes
    final_bboxes = bbox_results_list[head_idx][0]["bboxes_3d"]

    if 'bboxes_3d_per_layer' in bbox_results_list[head_idx][0]:
        combined_results = [
        {'bboxes_3d': final_bboxes,
        'scores_3d': final_scores,
        'labels_3d': final_labels,
        'bboxes_3d_per_layer': mean_bboxes_per_layer}
        ]
    else:   
        combined_results = [
            {'bboxes_3d': final_bboxes,
            'scores_3d': final_scores,
            'labels_3d': final_labels}
        ]

    return combined_results


def combine_wbg_to_dict(b,s,c, bbox_results_list):
    bbox_results_list[0][0]["bboxes_3d"].tensor = b
    final_bboxes = bbox_results_list[0][0]["bboxes_3d"]

    combined_results = [
        {'bboxes_3d': final_bboxes,
        'scores_3d': s,
        'labels_3d': c}
    ]

    return combined_results

#Method used for WBF
def prefilter_boxes(bbox_results_list, weights=None, thr=0.0):

    # Create dict with boxes stored by its label
    new_boxes = dict()

    if weights is None:
        weights = np.ones(len(bbox_results_list))

    for t in range(len(bbox_results_list)):
        boxes = bbox_results_list[t][0]["bboxes_3d"].tensor
        scores = bbox_results_list[t][0]["scores_3d"]
        labels = bbox_results_list[t][0]["labels_3d"]
        if len(boxes) != len(scores):
            print('Error. Length of boxes arrays not equal to length of scores array: {} != {}'.format(len(boxes), len(scores)))
            exit()

        if len(boxes) != len(labels):
            print('Error. Length of boxes arrays not equal to length of labels array: {} != {}'.format(len(boxes), len(labels)))
            exit()

        for j in range(len(boxes)):
            score = scores[j]
            if score < thr:
                continue
            label = int(labels[j])
            box_part = boxes[j]
            #cx, cy, cz, length, width, height, rot, vx, vy
            cx = float(box_part[0])
            cy = float(box_part[1])
            cz = float(box_part[2])
            l = float(box_part[3])
            w = float(box_part[4])
            h = float(box_part[5])
            rot_sine = float(box_part[6])
            vx = float(box_part[7])
            vy = float(box_part[8])

            # [label, score, weight, model index, x1, y1, x2, y2]
            b = [int(label), float(score) * weights[t], weights[t], t, cx, cy, l, w, cz, h, rot_sine, vx, vy]
            if label not in new_boxes:
                new_boxes[label] = []
            new_boxes[label].append(b)

    # Sort each list in dict by score and transform it to numpy array
    for k in new_boxes:
        current_boxes = np.array(new_boxes[k])
        new_boxes[k] = current_boxes[current_boxes[:, 1].argsort()[::-1]]

    return new_boxes

#Method used for WBF
def find_matching_box_fast(boxes_list, new_box, match_iou):
    """
        Reimplementation of find_matching_box with numpy instead of loops. Gives significant speed up for larger arrays
        (~100x). This was previously the bottleneck since the function is called for every entry in the array.
    """

    if boxes_list.shape[0] == 0:
        return -1, match_iou

    # boxes = np.array(boxes_list)
    boxes = boxes_list
    #numpy to torch conversion and dimension fix
    bboxes = torch.from_numpy(boxes[:, 4:8])
    bbox = torch.from_numpy(new_box[4:8]).reshape(1,4)
    ious = bbox_overlaps(bboxes, bbox)

    ious[boxes[:, 0] != new_box[0]] = -1

    best_idx = np.argmax(ious)
    best_iou = ious[best_idx]

    if best_iou <= match_iou:
        best_iou = match_iou
        best_idx = -1

    return best_idx, best_iou

#Method used for WBF
def get_weighted_box(boxes, conf_type='avg'):
    """
    Create weighted box for set of boxes
    :param boxes: set of boxes to fuse
    :param conf_type: type of confidence one of 'avg' or 'max'
    :return: weighted box (label, score, weight, model index, x1, y1, x2, y2)
    """

    box = np.zeros(13, dtype=np.float32)
    conf = 0
    conf_list = []
    w = 0
    for b in boxes:
        box[4:] += (b[1] * b[4:])
        conf += b[1]
        conf_list.append(b[1])
        w += b[2]
    box[0] = boxes[0][0]
    if conf_type in ('avg', 'box_and_model_avg', 'absent_model_aware_avg'):
        box[1] = conf / len(boxes)
    elif conf_type == 'max':
        box[1] = np.array(conf_list).max()
    box[2] = w
    box[3] = -1 # model index field is retained for consistency but is not used.
    box[4:] /= conf
    return box


def weighted_boxes_fusion(
        bbox_results_list,
        weights=None,
        iou_thr=0.55,
        skip_box_thr=0.0,
        conf_type='avg',
        allows_overflow=False
):
    '''
    Implementation of the Weighted Boxes Fusion merging technique

    :param boxes_list: list of boxes predictions from each model, each box is 4 numbers.
    It has 3 dimensions (models_number, model_preds, 4)
    Order of boxes: x1, y1, x2, y2. We expect float normalized coordinates [0; 1]
    :param scores_list: list of scores for each model
    :param labels_list: list of labels for each model
    :param weights: list of weights for each model. Default: None, which means weight == 1 for each model
    :param iou_thr: IoU value for boxes to be a match
    :param skip_box_thr: exclude boxes with score lower than this variable
    :param conf_type: how to calculate confidence in weighted boxes.
        'avg': average value,
        'max': maximum value,
        'box_and_model_avg': box and model wise hybrid weighted average,
        'absent_model_aware_avg': weighted average that takes into account the absent model.
    :param allows_overflow: false if we want confidence score not exceed 1.0

    :return: boxes: boxes coordinates (Order of boxes: x1, y1, x2, y2).
    :return: scores: confidence scores
    :return: labels: boxes labels
    '''

    if weights is None:
        weights = np.ones(len(bbox_results_list))
    if len(weights) != len(bbox_results_list):
        print('Warning: incorrect number of weights {}. Must be: {}. Set weights equal to 1.'.format(len(weights), len(bbox_results_list)))
        weights = np.ones(len(bbox_results_list))
    weights = np.array(weights)

    if conf_type not in ['avg', 'max', 'box_and_model_avg', 'absent_model_aware_avg']:
        print('Unknown conf_type: {}. Must be "avg", "max" or "box_and_model_avg", or "absent_model_aware_avg"'.format(conf_type))
        exit()

    filtered_boxes = prefilter_boxes(bbox_results_list, weights, skip_box_thr)
    if len(filtered_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))

    overall_boxes = []
    for label in filtered_boxes:
        boxes = filtered_boxes[label]
        new_boxes = []
        weighted_boxes = np.empty((0, 13))

        # Clusterize boxes
        for j in range(0, len(boxes)):
            index, best_iou = find_matching_box_fast(weighted_boxes, boxes[j], iou_thr)

            if index != -1:
                new_boxes[index].append(boxes[j])
                weighted_boxes[index] = get_weighted_box(new_boxes[index], conf_type)
            else:
                new_boxes.append([boxes[j].copy()])
                weighted_boxes = np.vstack((weighted_boxes, boxes[j].copy()))

        # Rescale confidence based on number of models and boxes
        for i in range(len(new_boxes)):
            clustered_boxes = new_boxes[i]
            if conf_type == 'box_and_model_avg':
                clustered_boxes = np.array(clustered_boxes)
                # weighted average for boxes
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * len(clustered_boxes) / weighted_boxes[i, 2]
                # identify unique model index by model index column
                _, idx = np.unique(clustered_boxes[:, 3], return_index=True)
                # rescale by unique model weights
                weighted_boxes[i, 1] = weighted_boxes[i, 1] *  clustered_boxes[idx, 2].sum() / weights.sum()
            elif conf_type == 'absent_model_aware_avg':
                clustered_boxes = np.array(clustered_boxes)
                # get unique model index in the cluster
                models = np.unique(clustered_boxes[:, 3]).astype(int)
                # create a mask to get unused model weights
                mask = np.ones(len(weights), dtype=bool)
                mask[models] = False
                # absent model aware weighted average
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * len(clustered_boxes) / (weighted_boxes[i, 2] + weights[mask].sum())
            elif conf_type == 'max':
                weighted_boxes[i, 1] = weighted_boxes[i, 1] / weights.max()
            elif not allows_overflow:
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * min(len(weights), len(clustered_boxes)) / weights.sum()
            else:
                weighted_boxes[i, 1] = weighted_boxes[i, 1] * len(clustered_boxes) / weights.sum()
        overall_boxes.append(weighted_boxes)
    overall_boxes = np.concatenate(overall_boxes, axis=0)
    overall_boxes = overall_boxes[overall_boxes[:, 1].argsort()[::-1]]
    boxes = overall_boxes[:, 4:]
    reordered_boxes = boxes[:, [0, 1, 4, 2, 3, 5, 6, 7, 8]]
    scores = overall_boxes[:, 1]
    labels = overall_boxes[:, 0]
    return reordered_boxes, scores, labels

from mmdet3d.registry import TASK_UTILS
cost = TASK_UTILS.build(dict(type='BBox3DL1Cost', weight=1.0))

def dbscan(bbox_results_list, num_fw_passes, eps):
    """Combine bounding box results from multiple heads by clustering via DBScan algorithm.

    Args:
        bbox_results_list (list): List of bbox results from different heads.
            Each item in the list corresponds to one head and contains
            a tuple of (bboxes, scores, labels).
        num_fw_passes: integer: the number of forward passes

    """
    num_predictions = len(bbox_results_list)

    all_bboxes = []
    all_scores = []
    all_labels = []

    for idx in range(num_predictions):
        bboxes = bbox_results_list[idx][0]["bboxes_3d"].tensor
        scores = bbox_results_list[idx][0]["scores_3d"]
        labels = bbox_results_list[idx][0]["labels_3d"]

        all_bboxes.append(bboxes)
        all_scores.append(scores)
        all_labels.append(labels)
        
    # Stack all predictions and average
    stacked_bboxes = torch.cat(all_bboxes, dim=0) # Shape: [num_boxes x num_preds, 9]
    stacked_scores = torch.cat(all_scores, dim=0) # Shape: [num_boxes x num_preds]
    stacked_labels = torch.cat(all_labels, dim=0) # Shape: [num_boxes x num_preds]

    # # Filter out low score boxes
    # score_threshold = 0.1
    # high_score_mask = stacked_scores > score_threshold
    # stacked_bboxes = stacked_bboxes[high_score_mask]
    # stacked_scores = stacked_scores[high_score_mask]
    # stacked_labels = stacked_labels[high_score_mask]

    # Create containers for final results
    final_bboxes = []
    final_scores = []
    final_labels = []
    final_bboxes_3d_cluster = []

    for class_id in torch.unique(stacked_labels):
        mask = stacked_labels == class_id
        class_stacked_bboxes = stacked_bboxes[mask]
        class_stacked_scores = stacked_scores[mask]
        class_stacked_labels = stacked_labels[mask]
    
        table = cost(class_stacked_bboxes, class_stacked_bboxes).cpu().numpy()
        
        #table = BboxOverlaps3D('lidar')(class_stacked_bboxes, class_stacked_bboxes) # slower, but maybe more precise
        #table = torch.clamp(1.0 - table, min=0).cpu().numpy()
        
        cluster_ids = DBSCAN(eps=eps, min_samples=num_fw_passes // 2, metric="precomputed").fit_predict(table)
        
        # Iterate over each unique cluster label to merge results
        for cluster_id in np.unique(cluster_ids):
            if cluster_id == -1:  # Ignore outliers
                continue
            # Get the indices of bboxes that belong to the current cluster
            cluster_indices = np.where(cluster_ids == cluster_id)[0]

            if len(cluster_indices) < 2:
                continue

            # Select the bboxes, scores, and labels in the current cluster
            cluster_bboxes = class_stacked_bboxes[cluster_indices]
            cluster_scores = class_stacked_scores[cluster_indices]
            cluster_labels = class_stacked_labels[cluster_indices]

            # Merge boxes by averaging the coordinates of the bboxes in the cluster
            merged_bbox = torch.mean(cluster_bboxes, dim=0)
            
            # # Example for weighted averaging
            # cluster_scores_norm = torch.nn.functional.softmax(cluster_scores, dim=0)
            # merged_bbox = torch.sum(cluster_bboxes * cluster_scores_norm.unsqueeze(1), dim=0)
            
            # for orientation take bounding box with highest score
            max_score_idx = torch.argmax(cluster_scores)
            merged_bbox[6] = cluster_bboxes[max_score_idx][6]
            
            # Take the mean score within the cluster
            merged_score = torch.max(cluster_scores)

            # we take the most common label in the cluster
            merged_label = torch.mode(cluster_labels).values

            # Append the merged results to the final lists
            final_bboxes.append(merged_bbox)
            final_scores.append(merged_score)
            final_labels.append(merged_label)
            final_bboxes_3d_cluster.append(LiDARInstance3DBoxes(cluster_bboxes, box_dim=9))

    # Convert final results to tensors and pad or truncate to fit the desired shape
    if len(final_bboxes) > 0:
        final_bboxes = torch.stack(final_bboxes, dim=0)
        final_scores = torch.tensor(final_scores)
        final_labels = torch.tensor(final_labels)
    else:
        final_bboxes = torch.empty((0, 7))
        final_scores = torch.empty((0,))
        final_labels = torch.empty((0,), dtype=torch.int64)
    
    clustered_bboxes = [{
        'bboxes_3d': LiDARInstance3DBoxes(final_bboxes, box_dim=9),
        'bboxes_3d_cluster': final_bboxes_3d_cluster,
        'scores_3d': final_scores,
        'labels_3d': final_labels,
    }]
    return clustered_bboxes

def dbscan_second(bbox_results_list, num_fw_passes, eps=1.0):
    """Combine bounding box results from multiple predictions by clustering.

    Args:
        bbox_results_list (list): List of bbox results from different predictions.
            Each item in the list corresponds to one prediction and contains
            a tuple of (bboxes, scores, labels).
        num_fw_passes (int): The number of forward passes used for clustering.
    Returns:
        list: Combined bounding box results as a tuple (bboxes, scores, labels).
        The bboxes are clustered using DBSCAN based on the bounding box overlaps.
        The scores are averaged, and the labels are determined by majority voting.
        The bboxes_3d_cluster field contains the original bboxes for each cluster.
    """
    num_predictions = len(bbox_results_list)

    all_bboxes = []
    all_scores = []
    all_labels = []

    for idx in range(num_predictions):
        bboxes = bbox_results_list[idx][0]["bboxes_3d"].tensor
        scores = bbox_results_list[idx][0]["scores_3d"]
        labels = bbox_results_list[idx][0]["labels_3d"]

        all_bboxes.append(bboxes)
        all_scores.append(scores)
        all_labels.append(labels)
        
    # Stack all predictions and average
    stacked_bboxes = torch.cat(all_bboxes, dim=0)    # Shape: [num_boxes x num_preds, 9]
    stacked_scores = torch.cat(all_scores, dim=0)    # Shape: [num_boxes x num_preds]
    stacked_labels = torch.cat(all_labels, dim=0)    # Shape: [num_boxes x num_preds]

    # Filter out low score boxes
    score_threshold = 0.1
    high_score_mask = stacked_scores > score_threshold
    stacked_bboxes = stacked_bboxes[high_score_mask]
    stacked_scores = stacked_scores[high_score_mask]
    stacked_labels = stacked_labels[high_score_mask]


    # Create containers for final results
    final_bboxes = []
    final_scores = []
    final_labels = []
    final_bboxes_3d_cluster = []

    for class_id in torch.unique(stacked_labels):
        mask = stacked_labels == class_id
        class_stacked_bboxes = stacked_bboxes[mask]
        class_stacked_scores = stacked_scores[mask]
        class_stacked_labels = stacked_labels[mask]
    
        # table = cost(normalize_bbox(class_stacked_bboxes), normalize_bbox(class_stacked_bboxes)).cpu().numpy()
        
        table = BboxOverlaps3D('lidar')(class_stacked_bboxes, class_stacked_bboxes) # slower, but maybe more precise
        table = torch.clamp(1.0 - table, min=0).cpu().numpy()
        
        cluster_ids = DBSCAN(eps=eps, min_samples=num_fw_passes // 2, metric="precomputed").fit_predict(table)
        
        for cluster_id in np.unique(cluster_ids):
            if cluster_id == -1:  # Ignore outliers
                continue
            # Get the indices of bboxes that belong to the current cluster
            cluster_indices = np.where(cluster_ids == cluster_id)[0]

            if len(cluster_indices) < 2:
                continue

            # Select the bboxes, scores, and labels in the current cluster
            cluster_bboxes = class_stacked_bboxes[cluster_indices]
            cluster_scores = class_stacked_scores[cluster_indices]
            cluster_labels = class_stacked_labels[cluster_indices]

            # Merge boxes by averaging the coordinates of the bboxes in the cluster
            merged_bbox = torch.mean(cluster_bboxes, dim=0)
            
            # for orientation take bounding box with highest score
            max_score_idx = torch.argmax(cluster_scores)
            merged_bbox[6] = cluster_bboxes[max_score_idx][6]
            
            # Take the mean score within the cluster
            merged_score = torch.max(cluster_scores)

            # we take the most common label in the cluster
            merged_label = torch.mode(cluster_labels).values

            # Append the merged results to the final lists
            final_bboxes.append(merged_bbox)
            final_scores.append(merged_score)
            final_labels.append(merged_label)
            final_bboxes_3d_cluster.append(LiDARInstance3DBoxes(cluster_bboxes, box_dim=9))

    # Convert final results to tensors and pad or truncate to fit the desired shape
    if len(final_bboxes) > 0:
        final_bboxes = torch.stack(final_bboxes, dim=0)
        final_scores = torch.tensor(final_scores)
        final_labels = torch.tensor(final_labels)
    else:
        final_bboxes = torch.empty((0, 7))
        final_scores = torch.empty((0,))
        final_labels = torch.empty((0,), dtype=torch.int64)

    clustered_bboxes = InstanceData()
    clustered_bboxes['bboxes_3d'] = LiDARInstance3DBoxes(final_bboxes, box_dim=9)
    clustered_bboxes['bboxes_3d_cluster'] = final_bboxes_3d_cluster
    clustered_bboxes['scores_3d'] = final_scores
    clustered_bboxes['labels_3d'] = final_labels
    return [clustered_bboxes]