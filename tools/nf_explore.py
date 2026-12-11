"""Look at objects with low vs. high Normalizing Flow density in the camera images.

Runs the detector on random val frames spread evenly over all val scenes, keeps the true-positive object
queries (same matching as the train features of nf_fit.py), computes their normalized NF
density and shows image crops of the k lowest-density (high epistemic uncertainty) and
k highest-density (low epistemic uncertainty) objects with their projected 3D box
(at most one object per scene, >= 60% of the box inside the image).

Usage:
  python tools/nf_explore.py <config> <checkpoint> <nf_model_path> [--num-frames 600] [--k 8]
                             [--classes car pedestrian ...] [--out-dir DIR]

Outputs (default: <nf dir>/nf_explore/):
  nf_explore_<class>.png / .pdf   per class: top row low density, bottom row high density
  objects.csv                     all matched objects (frame, scene, class, score, distance, density)
"""
import argparse
import csv
import json
import os
import random

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import normflows  # noqa: E402,F401 - needed to unpickle the NF models
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tqdm  # noqa: E402
from mmengine import Config  # noqa: E402
from mmengine.dataset import pseudo_collate  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmengine.runner import load_checkpoint  # noqa: E402
from PIL import Image  # noqa: E402

from mmdet3d.registry import DATASETS, MODELS  # noqa: E402
from mmdet3d.structures.ops.iou3d_calculator import BboxOverlapsNearest3D  # noqa: E402
from projects.PETR.petr.nf_stacked import StackedNF  # noqa: E402

CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
# Edges of the 8 box corners in mmdet3d order
BOX_EDGES = [(0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (3, 2), (3, 7), (4, 5), (4, 7), (2, 6), (5, 6), (6, 7)]


def parse_args():
    parser = argparse.ArgumentParser(description='Show objects with low / high NF density')
    parser.add_argument('config', help='config with GT in the val pipeline (e.g. *_density_train_gmm.py)')
    parser.add_argument('checkpoint', help='detector checkpoint')
    parser.add_argument('nf_model_path', help='NF checkpoint (train_nf_data_<thr>.pt)')
    parser.add_argument('--tp-threshold', type=float, default=0.01, help='IoU threshold for TP matching')
    parser.add_argument('--num-frames', type=int, default=600, help='val frames to run, spread evenly over the scenes (-1: all)')
    parser.add_argument('--k', type=int, default=8, help='objects shown per group (low / high)')
    parser.add_argument('--min-score', type=float, default=0.3,
                        help='only consider detections with at least this confidence (the NF coder uses 0.6)')
    parser.add_argument('--classes', nargs='+', choices=CLASS_NAMES, default=CLASS_NAMES,
                        help='classes to plot (one figure per class, default: all)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', help='output directory (default: <nf dir>/nf_explore)')
    return parser.parse_args()


def scene_tokens(dataset):
    """Scene token of every dataset frame (from the nuScenes sample table)."""
    with open(os.path.join(dataset.data_root, 'v1.0-trainval', 'sample.json')) as f:
        sample_to_scene = {s['token']: s['scene_token'] for s in json.load(f)}
    return [sample_to_scene[dataset.get_data_info(i)['token']] for i in range(len(dataset))]


def sample_frames(scenes, num_frames, seed):
    """Random frames spread evenly over the scenes: round robin over the (shuffled) scenes,
    taking a random not yet used frame of each scene per round."""
    rng = random.Random(seed)
    by_scene = {}
    for idx, scene in enumerate(scenes):
        by_scene.setdefault(scene, []).append(idx)
    scene_frames = list(by_scene.values())
    rng.shuffle(scene_frames)
    for frames in scene_frames:
        rng.shuffle(frames)
    order = [frames[i] for i in range(max(map(len, scene_frames))) for frames in scene_frames if i < len(frames)]
    return sorted(order[:num_frames] if num_frames > 0 else order)


@torch.no_grad()
def collect_objects(cfg, checkpoint, nf, min_lp, max_lp, tp_threshold, num_frames, seed):
    """Run the detector and return one dict per matched (TP) object query."""
    dataset = DATASETS.build(cfg.val_dataloader.dataset)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cpu')
    model.cuda().eval()

    scenes = scene_tokens(dataset)
    indices = sample_frames(scenes, num_frames, seed)
    sample_idx_to_frame = {dataset.get_data_info(i)['sample_idx']: i for i in range(len(dataset))}

    iou = BboxOverlapsNearest3D('lidar')
    objects = []
    for idx in tqdm.tqdm(indices, desc='Running detector'):
        output = model.test_step(pseudo_collate([dataset[idx]]))[0]
        pred, gt = output.pred_instances_3d, output.gt_instances_3d
        # frames without GT are replaced by a random other frame (mmengine, test_mode=False)
        frame = sample_idx_to_frame[output.sample_idx]
        if len(pred.bboxes_3d) == 0 or len(gt.bboxes_3d) == 0:
            continue
        ious = iou(pred.bboxes_3d.tensor.cuda(), gt.bboxes_3d.tensor.cuda()).cpu()
        matches = (ious > tp_threshold).nonzero()
        pred_labels, gt_labels = pred.labels_3d.cpu(), gt.labels_3d.cpu()
        matches = matches[pred_labels[matches[:, 0]] == gt_labels[matches[:, 1]]]
        if len(matches) == 0:
            continue
        pred_idx = matches[:, 0].unique()  # a query matching several GTs is counted once
        best_iou = {}  # best IoU with a GT of the same class
        for p, g in matches.tolist():
            best_iou[p] = max(best_iou.get(p, 0.0), float(ious[p, g]))

        log_density = nf(pred.feature[pred_idx].cuda().float()).cpu()
        density = ((log_density - min_lp) / (max_lp - min_lp)).clamp(0, 1)
        corners = pred.bboxes_3d.corners[pred_idx].cpu().numpy()
        centers = pred.bboxes_3d.gravity_center[pred_idx].cpu().numpy()
        for j, q in enumerate(pred_idx.tolist()):
            objects.append(dict(
                frame=frame, scene=scenes[frame], label=int(pred_labels[q]), score=float(pred.scores_3d[q]),
                distance=float(np.linalg.norm(centers[j, :2])), iou=best_iou[q], log_density=float(log_density[j]),
                density=float(density[j]), corners=corners[j]))
    return dataset, objects


def best_camera_view(info, corners, data_root):
    """Pick the camera that sees the box best; return (img_path, 2D corners) or None."""
    best, best_score = None, 0
    for cam_name, cam in info['images'].items():
        lidar2cam = np.array(cam['lidar2cam'])
        cam2img = np.array(cam['cam2img'])[:3, :3]
        pts = (lidar2cam @ np.c_[corners, np.ones(8)].T)[:3]
        if (pts[2] < 0.5).any():  # box (partly) behind the camera
            continue
        uv = (cam2img @ pts)[:2] / pts[2]
        x0, y0, x1, y1 = uv[0].min(), uv[1].min(), uv[0].max(), uv[1].max()
        w, h = 1600, 900  # nuScenes image size
        visible = max(0, min(x1, w) - max(x0, 0)) * max(0, min(y1, h) - max(y0, 0))
        score = visible / max((x1 - x0) * (y1 - y0), 1e-6)  # visible fraction of the 2D box
        if score > best_score and score >= 0.6:
            img_path = cam['img_path']
            if not os.path.exists(img_path):  # camera paths are not prefixed for LiDAR-only configs (SECOND)
                img_path = os.path.join(data_root, 'samples', cam_name, os.path.basename(img_path))
            best, best_score = (img_path, uv.T), score
    return best


def draw_crop(ax, img_path, uv, title, color):
    img = Image.open(img_path)
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    size = max(x1 - x0, y1 - y0, 64) * 1.3  # square crop with margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - size / 2, cy - size / 2
    crop_px = 256  # all crops are shown at the same resolution
    scale = crop_px / int(size)
    crop = img.crop((int(left), int(top), int(left) + int(size), int(top) + int(size))).resize((crop_px, crop_px))
    ax.imshow(crop)
    for a, b in BOX_EDGES:
        ax.plot((uv[[a, b], 0] - int(left)) * scale, (uv[[a, b], 1] - int(top)) * scale, color=color, linewidth=1.5)
    ax.set_xlim(0, crop_px)
    ax.set_ylim(crop_px, 0)
    ax.set_title(title, fontsize=8)
    ax.axis('off')


def main():
    args = parse_args()
    init_default_scope('mmdet3d')
    cfg = Config.fromfile(args.config)
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.nf_model_path)), 'nf_explore')
    os.makedirs(out_dir, exist_ok=True)

    nf_data = torch.load(args.nf_model_path, map_location='cuda', weights_only=False)
    nf = StackedNF([m.eval() for m in nf_data['nf_models']], nf_data['prior_log_prob']).cuda()
    min_lp, max_lp = float(nf_data['min_log_prob']), float(nf_data['max_log_prob'])

    dataset, objects = collect_objects(cfg, args.checkpoint, nf, min_lp, max_lp, args.tp_threshold,
                                       args.num_frames, args.seed)
    objects = sorted([o for o in objects if o['score'] >= args.min_score], key=lambda o: o['density'])

    with open(os.path.join(out_dir, 'objects.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'scene_token', 'sample_token', 'class', 'score', 'distance_m', 'log_density', 'density'])
        for o in objects:
            writer.writerow([o['frame'], o['scene'], dataset.get_data_info(o['frame'])['token'], CLASS_NAMES[o['label']],
                             f'{o["score"]:.3f}', f'{o["distance"]:.1f}', f'{o["log_density"]:.2f}',
                             f'{o["density"]:.4f}'])

    # Lowest / highest density objects that are visible in a camera
    def pick(candidates):
        picked, scenes = [], set()
        for o in candidates:
            if o['scene'] in scenes:  # one object per scene: consecutive frames look alike
                continue
            view = best_camera_view(dataset.get_data_info(o['frame']), o['corners'], dataset.data_root)
            if view is not None:
                picked.append((o, view))
                scenes.add(o['scene'])
            if len(picked) == args.k:
                break
        return picked

    print(f'Objects with score >= {args.min_score} (normalized density):')
    for class_name in args.classes:
        cls_objects = [o for o in objects if CLASS_NAMES[o['label']] == class_name]
        if not cls_objects:
            print(f'  {class_name:<22} no objects, skipped')
            continue
        print(f'  {class_name:<22}{len(cls_objects):>6} objects, min {cls_objects[0]["density"]:.3f}, '
              f'median {cls_objects[len(cls_objects) // 2]["density"]:.3f}, max {cls_objects[-1]["density"]:.3f}')
        groups = [('Low density (high epistemic uncertainty)', 'tab:red', pick(cls_objects)),
                  ('High density (low epistemic uncertainty)', 'tab:green', pick(cls_objects[::-1]))]

        cols = min(args.k, 8)
        rows = (args.k + cols - 1) // cols
        fig = plt.figure(figsize=(2.3 * cols, 2 * 2.75 * rows), layout='constrained')
        for subfig, (name, color, picked) in zip(fig.subfigures(2, 1, hspace=0.04), groups):
            subfig.suptitle(f'{class_name}: {name}', color=color, fontweight='bold')
            axes = np.atleast_1d(subfig.subplots(rows, cols)).ravel()
            for i, ax in enumerate(axes):
                if i >= len(picked):
                    ax.axis('off')
                    continue
                o, (img_path, uv) = picked[i]
                title = f'{o["distance"]:.0f} m\nscore {o["score"]:.2f} | density {o["density"]:.2f}'
                draw_crop(ax, img_path, uv, title, color)
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(out_dir, f'nf_explore_{class_name}.{ext}'), dpi=150)
        plt.close(fig)
    print(f'Saved crops and object list to {out_dir}')

if __name__ == '__main__':
    main()
