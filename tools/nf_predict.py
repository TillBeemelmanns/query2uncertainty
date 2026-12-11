"""Evaluate a fitted Normalizing Flow on train and validation object queries.

Computes the NF log density and the normalized density (1 = typical, 0 = unusual) and
writes plots + statistics. The object queries are selected exactly as in nf_fit.py:
  train: predictions matched to a GT box of the same class (IoU > tp_threshold),
         read from features_cache.pt next to the NF checkpoint (written by nf_fit.py)
  val:   predictions matched to any GT box (IoU > tp_threshold), labelled with the
         predicted class; extracted once and cached in val_features_cache.pt next to the checkpoint

Usage:
  python tools/nf_predict.py <config> <checkpoint> <work_dir>/train_nf_data_0.01.pt
                             [--tp-threshold 0.01] [--out-dir DIR]

Outputs (default: <work_dir>/nf_predict/):
  nf_density.png / .pdf      raw log density, normalized histogram, per-class box plot
  summary.csv                count / mean / std / quantiles per split and class
  densities_{train,val}.csv  per-object log density, normalized density and class
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import tqdm  # noqa: E402
from mmengine import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmengine.runner import Runner, load_checkpoint  # noqa: E402

from mmdet3d.registry import MODELS  # noqa: E402
from mmdet3d.structures.ops.iou3d_calculator import BboxOverlapsNearest3D  # noqa: E402
import normflows  # noqa: E402,F401 - needed to unpickle the NF models
from projects.PETR.petr.nf_stacked import StackedNF  # noqa: E402

CLASS_NAMES = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a Normalizing Flow on train / val object queries')
    parser.add_argument('config', help='config used by nf_fit.py (GT in the val pipeline)')
    parser.add_argument('checkpoint', help='detector checkpoint')
    parser.add_argument('nf_model_path', help='NF checkpoint (train_nf_data_<thr>.pt)')
    parser.add_argument('--tp-threshold', type=float, default=0.01, help='IoU threshold, as used for nf_fit.py')
    parser.add_argument('--out-dir', help='output directory (default: <nf dir>/nf_predict)')
    return parser.parse_args()


@torch.no_grad()
def extract_val_features(cfg, checkpoint, tp_threshold):
    """Val features selected as in nf_fit.extract_features(is_train=False), plus the predicted labels."""
    dataloader = Runner.build_dataloader(cfg.val_dataloader)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location='cuda:0')
    model.cuda().eval()

    features, labels = [], []
    for data in tqdm.tqdm(dataloader, desc='Extracting Val Features'):
        output = model.test_step(data)
        pred_boxes = output[0].pred_instances_3d.bboxes_3d
        pred_feature = output[0].pred_instances_3d.feature.cpu()
        pred_labels = output[0].pred_instances_3d.labels_3d.cpu()
        gt_boxes = output[0].gt_instances_3d.bboxes_3d
        iou_matrix = BboxOverlapsNearest3D('lidar')(pred_boxes.tensor.cuda(), gt_boxes.tensor.cuda()).cpu()
        matched_pred_indices = (iou_matrix > tp_threshold).any(dim=1).nonzero(as_tuple=True)[0]
        features.append(pred_feature[matched_pred_indices])
        labels.append(pred_labels[matched_pred_indices])
    return torch.cat(features), torch.cat(labels)


@torch.no_grad()
def log_density(model, features, device, chunk=8192):
    return torch.cat([model(f.to(device)).cpu() for f in features.split(chunk)])


def stats(values):
    q = torch.quantile(values, torch.tensor([0.05, 0.5, 0.95])) if len(values) else [float('nan')] * 3
    return dict(count=len(values), mean=values.mean().item(), std=values.std().item(),
                p05=float(q[0]), median=float(q[1]), p95=float(q[2]))


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_dir = os.path.dirname(os.path.abspath(args.nf_model_path))
    out_dir = args.out_dir or os.path.join(model_dir, 'nf_predict')
    os.makedirs(out_dir, exist_ok=True)

    nf_data = torch.load(args.nf_model_path, map_location=device, weights_only=False)
    model = StackedNF([m.eval() for m in nf_data['nf_models']], nf_data['prior_log_prob']).to(device)
    min_lp, max_lp = float(nf_data['min_log_prob']), float(nf_data['max_log_prob'])

    # Train: the features nf_fit.py fitted the flows on
    cache = torch.load(os.path.join(model_dir, 'features_cache.pt'), map_location='cpu', weights_only=False)

    # Val: selected as in nf_fit.py (matched to any GT), with predicted labels for the per-class plot
    val_cache = os.path.join(model_dir, 'val_features_cache.pt')
    if os.path.exists(val_cache):
        print(f'Loading cached val features from {val_cache}')
        val = torch.load(val_cache, map_location='cpu', weights_only=False)
        assert val['tp_threshold'] == args.tp_threshold, f'{val_cache} was extracted with another tp_threshold'
    else:
        init_default_scope('mmdet3d')
        val_features, val_labels = extract_val_features(Config.fromfile(args.config), args.checkpoint,
                                                        args.tp_threshold)
        val = dict(features=val_features, pred_labels=val_labels, tp_threshold=args.tp_threshold)
        torch.save(val, val_cache)

    splits = {
        'train': (cache['train_features'], cache['train_labels']),
        'val': (val['features'], val['pred_labels']),
    }

    results = {}
    for split, (features, labels) in splits.items():
        lp = log_density(model, features, device)
        valid = ~torch.isnan(lp)
        if (~valid).any():
            print(f'{split}: dropping {(~valid).sum().item()} NaN densities')
        lp = lp[valid]
        labels = labels[valid]
        norm = ((lp - min_lp) / (max_lp - min_lp)).clamp(0, 1)
        results[split] = (lp, norm, labels)

        with open(os.path.join(out_dir, f'densities_{split}.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['log_density', 'normalized_density', 'class'])
            writer.writerows(zip(lp.tolist(), norm.tolist(), [CLASS_NAMES[c] for c in labels.tolist()]))

    # --- Statistics per split and class ---
    rows = []
    for split, (_, norm, labels) in results.items():
        rows.append(dict(split=split, cls='all', **stats(norm)))
        for c, name in enumerate(CLASS_NAMES):
            rows.append(dict(split=split, cls=name, **stats(norm[labels == c])))
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f'Normalized NF density (log density range for normalization: [{min_lp:.1f}, {max_lp:.1f}])\n')
    print(f'{"split":<7}{"class":<22}{"count":>9}{"mean":>8}{"std":>8}{"p05":>8}{"median":>8}{"p95":>8}')
    for r in rows:
        print(f'{r["split"]:<7}{r["cls"]:<22}{r["count"]:>9}{r["mean"]:>8.3f}{r["std"]:>8.3f}'
              f'{r["p05"]:>8.3f}{r["median"]:>8.3f}{r["p95"]:>8.3f}')

    # --- Plot: raw log density | normalized histogram train vs. val | per-class box plot ---
    fig, (ax_raw, ax_hist, ax_box) = plt.subplots(1, 3, figsize=(21, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.4]))

    # Raw log density with the normalization bounds (train quantiles, see nf_fit.py)
    span = max_lp - min_lp
    lo, hi = min_lp - 0.3 * span, max_lp + 0.15 * span
    raw_bins = torch.linspace(lo, hi, 61).numpy()
    for (split, (lp, _, _)), color in zip(results.items(), ['tab:blue', 'tab:orange']):
        ax_raw.hist(lp.clamp(lo, hi).numpy(), bins=raw_bins, density=True, alpha=0.5, color=color,
                    label=split)
    ax_raw.axvspan(lo, min_lp, color='gray', alpha=0.15)
    ax_raw.axvspan(max_lp, hi, color='gray', alpha=0.15)
    for x, name, ha in ((min_lp, 'min', 'right'), (max_lp, 'max', 'left')):
        ax_raw.axvline(x, color='black', linestyle='--', linewidth=1)
        # label inside the shaded (clipped) region, rotated along the line
        ax_raw.text(x + (-0.01 if ha == 'right' else 0.01) * span, 0.5, f'{name} = {x:.1f}', rotation=90,
                    transform=ax_raw.get_xaxis_transform(), ha=ha, va='center')
    ax_raw.set(xlabel='NF log density', ylabel='density', xlim=(lo, hi))
    ax_raw.set_title('Un-normalized NF log density')
    ax_raw.set_ylim(top=ax_raw.get_ylim()[1] * 1.25)  # room for the legend
    ax_raw.legend(loc='upper left')

    bins = torch.linspace(0, 1, 51).numpy()
    for (split, (_, norm, _)), color in zip(results.items(), ['tab:blue', 'tab:orange']):
        ax_hist.hist(norm.numpy(), bins=bins, density=True, alpha=0.5, color=color,
                     label=f'{split} (n={len(norm):,}, mean={norm.mean():.3f})')
        ax_hist.axvline(norm.mean().item(), color=color, linestyle='--', linewidth=1)
    ax_hist.set(xlabel='normalized NF density', ylabel='density', xlim=(0, 1),
                title='Normalized NF density (matched object queries)')
    ax_hist.set_ylim(top=ax_hist.get_ylim()[1] * 1.25)  # room for the legend
    ax_hist.legend(loc='upper left')

    labeled = [(s, n, l) for s, (_, n, l) in results.items() if l is not None]
    width = 0.8 / max(len(labeled), 1)
    for i, ((split, norm, labels), color) in enumerate(zip(labeled, ['tab:blue', 'tab:orange'])):
        data = [norm[labels == c].numpy() for c in range(len(CLASS_NAMES))]
        positions = [c + (i - (len(labeled) - 1) / 2) * width for c in range(len(CLASS_NAMES))]
        bp = ax_box.boxplot(data, positions=positions, widths=width * 0.9, showfliers=False,
                            patch_artist=True, medianprops=dict(color='black'))
        for patch in bp['boxes']:
            patch.set(facecolor=color, alpha=0.5)
        ax_box.plot([], [], color=color, linewidth=8, alpha=0.5,
                    label=f'{split} ({"GT" if split == "train" else "predicted"} class)')
    ax_box.set_xticks(range(len(CLASS_NAMES)))
    ax_box.set_xticklabels(CLASS_NAMES, rotation=30, ha='right')
    ax_box.set(ylabel='normalized NF density', ylim=(0, 1), title='Per class (whiskers: 1.5 IQR)')
    ax_box.legend(loc='lower left')
    ax_box.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out_dir, f'nf_density.{ext}'), dpi=150)
    print(f'\nSaved plots and statistics to {out_dir}')


if __name__ == '__main__':
    main()
