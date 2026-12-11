"""nuScenes detection metric with matching in the LiDAR frame.

Identical to the standard ``NuScenesMetric`` (nuScenes devkit: same loading,
range filtering, matching, AP and TP errors) except that predictions and
ground truth are transformed from the global frame into the LIDAR_TOP frame of
each sample before matching. Our uncertainty metrics are defined in LiDAR
coordinates, so detection metrics are computed in the same frame. Because the
devkit matches on x/y center distance only, the ego pitch/roll changes the
numbers slightly.
"""
from os import path as osp
from typing import Dict, List, Optional

import mmengine
import numpy as np
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.detection.evaluate import NuScenesEval
from pyquaternion import Quaternion

from mmdet3d.evaluation.metrics import NuScenesMetric
from mmdet3d.registry import METRICS


def transform_eval_boxes_to_lidar(nusc, eval_boxes: EvalBoxes) -> EvalBoxes:
    """Transform all boxes (in place) from global to the LIDAR_TOP frame."""
    out = EvalBoxes()
    for sample_token in eval_boxes.sample_tokens:
        sample = nusc.get('sample', sample_token)
        sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        pose = nusc.get('ego_pose', sd['ego_pose_token'])
        cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])

        boxes = eval_boxes[sample_token]
        for box in boxes:
            # global -> ego
            q = Quaternion(pose['rotation']).inverse
            box.translation += -np.array(pose['translation'])
            box.translation = np.dot(q.rotation_matrix, box.translation)
            box.rotation = q * box.rotation
            box.velocity = np.dot(q.rotation_matrix,
                                  np.array([box.velocity[0], box.velocity[1], 0]))[:2]
            # ego -> lidar
            q = Quaternion(cs['rotation']).inverse
            box.translation += -np.array(cs['translation'])
            box.translation = np.dot(q.rotation_matrix, box.translation)
            box.rotation = q * box.rotation
            box.velocity = np.dot(q.rotation_matrix,
                                  np.array([box.velocity[0], box.velocity[1], 0]))[:2]
        out.add_boxes(sample_token, boxes)
    return out


class NuScenesEvalLidar(NuScenesEval):
    """Devkit evaluation, with boxes moved to the LiDAR frame after filtering."""

    def __init__(self, nusc, *args, **kwargs):
        super().__init__(nusc, *args, **kwargs)
        self.pred_boxes = transform_eval_boxes_to_lidar(nusc, self.pred_boxes)
        self.gt_boxes = transform_eval_boxes_to_lidar(nusc, self.gt_boxes)


@METRICS.register_module()
class NuScenesMetricLidar(NuScenesMetric):
    """``NuScenesMetric`` evaluated in the LiDAR frame (see module docstring)."""

    def _evaluate_single(
            self,
            result_path: str,
            classes: Optional[List[str]] = None,
            result_name: str = 'pred_instances_3d') -> Dict[str, float]:
        from nuscenes import NuScenes

        output_dir = osp.join(*osp.split(result_path)[:-1])
        nusc = NuScenes(
            version=self.version, dataroot=self.data_root, verbose=False)
        eval_set_map = {
            'v1.0-mini': 'mini_val',
            'v1.0-trainval': 'val',
        }
        nusc_eval = NuScenesEvalLidar(
            nusc,
            config=self.eval_detection_configs,
            result_path=result_path,
            eval_set=eval_set_map[self.version],
            output_dir=output_dir,
            verbose=False)
        nusc_eval.main(render_curves=False)

        # record metrics (same as NuScenesMetric)
        metrics = mmengine.load(osp.join(output_dir, 'metrics_summary.json'))
        detail = dict()
        metric_prefix = f'{result_name}_NuScenes'
        for name in classes:
            for k, v in metrics['label_aps'][name].items():
                detail[f'{metric_prefix}/{name}_AP_dist_{k}'] = float(f'{v:.4f}')
            for k, v in metrics['label_tp_errors'][name].items():
                detail[f'{metric_prefix}/{name}_{k}'] = float(f'{v:.4f}')
            for k, v in metrics['tp_errors'].items():
                detail[f'{metric_prefix}/{self.ErrNameMapping[k]}'] = float(f'{v:.4f}')

        detail[f'{metric_prefix}/NDS'] = metrics['nd_score']
        detail[f'{metric_prefix}/mAP'] = metrics['mean_ap']
        return detail
