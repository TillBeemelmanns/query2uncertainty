"""README figures: what low vs. high Normalizing Flow feature density looks like.

Runs the detector on val frames (same object collection as nf_explore.py), caches the matched
(true-positive) object queries with their normalized NF density and renders two figures:

  nf_density_gallery.jpg   density histogram with color scale, then per class the lowest- and
                           highest-density objects as camera crops (one object per scene)
  nf_density_factors.png   what drives the density: distance to the ego vehicle and detector
                           confidence

Usage:
  python tools/nf_readme_figure.py <config> <checkpoint> <nf_model_path> [--num-frames 1500]
                                   [--classes car pedestrian ...] [--k 3] [--out-dir assets]

The collected objects are cached next to the NF model (nf_readme_objects.pt); pass --recompute
to run the detector again. Only the plotting runs on a cache hit.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nf_explore import CLASS_NAMES, best_camera_view  # noqa: E402

# Diverging red (unfamiliar) -> blue (familiar), colorblind-safe; no pale midpoint so boxes stay visible on images
CMAP = LinearSegmentedColormap.from_list('density', ['#b2182b', '#d6604d', '#c27c8a', '#7b9cc8', '#4a8ec4', '#2166ac'])
INK = '#263238'
MUTED = '#78909c'


def parse_args():
    parser = argparse.ArgumentParser(description='README figures for the NF feature density')
    parser.add_argument('config', help='config with GT in the val pipeline (e.g. *_density_train_gmm.py)')
    parser.add_argument('checkpoint', help='detector checkpoint')
    parser.add_argument('nf_model_path', help='NF checkpoint (train_nf_data_<thr>.pt)')
    parser.add_argument('--tp-threshold', type=float, default=0.01, help='IoU threshold for TP matching')
    parser.add_argument('--num-frames', type=int, default=1500, help='val frames to run (-1: all)')
    parser.add_argument('--min-score', type=float, default=0.3, help='only detections with at least this confidence')
    parser.add_argument('--classes', nargs='+', choices=CLASS_NAMES,
                        default=['car', 'pedestrian', 'truck', 'bus', 'trailer', 'construction_vehicle',
                                 'motorcycle', 'bicycle', 'barrier', 'traffic_cone'],
                        help='one gallery row per class')
    parser.add_argument('--factor-classes', nargs='+', choices=CLASS_NAMES,
                        default=['car', 'pedestrian', 'truck', 'bus'], help='classes in the distance plot (max 4)')
    parser.add_argument('--k', type=int, default=3, help='objects per side (lowest / highest density) and row')
    parser.add_argument('--min-box-px', type=float, default=56, help='gallery: minimum 2D box height in the image (pixels)')
    parser.add_argument('--min-iou', type=float, default=0.3,
                        help='gallery: minimum 3D IoU with the GT box, so the drawn box sits on the object')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', default='assets', help='output directory (default: assets)')
    parser.add_argument('--recompute', action='store_true', help='ignore the object cache')
    return parser.parse_args()


def load_objects(args):
    """Matched objects from the cache, or run the detector (nf_explore.collect_objects)."""
    cache = os.path.join(os.path.dirname(os.path.abspath(args.nf_model_path)), 'nf_readme_objects.pt')
    if os.path.exists(cache) and not args.recompute:
        print(f'Using cached objects {cache}')
        return torch.load(cache, weights_only=False)

    import normflows  # noqa: F401 - needed to unpickle the NF models
    from mmengine import Config
    from mmengine.registry import init_default_scope

    from nf_explore import collect_objects
    from projects.PETR.petr.nf_stacked import StackedNF

    init_default_scope('mmdet3d')
    cfg = Config.fromfile(args.config)
    nf_data = torch.load(args.nf_model_path, map_location='cuda', weights_only=False)
    nf = StackedNF([m.eval() for m in nf_data['nf_models']], nf_data['prior_log_prob']).cuda()
    min_lp, max_lp = float(nf_data['min_log_prob']), float(nf_data['max_log_prob'])
    dataset, objects = collect_objects(cfg, args.checkpoint, nf, min_lp, max_lp, args.tp_threshold,
                                       args.num_frames, args.seed)
    # keep what plotting needs, so later runs do not have to build the dataset
    for o in objects:
        info = dataset.get_data_info(o['frame'])
        view = best_camera_view(info, o['corners'], dataset.data_root)
        o['view'] = None if view is None else (view[0], view[1].astype(np.float32))
        del o['corners']
    data = dict(objects=objects, num_frames=args.num_frames, checkpoint=args.checkpoint)
    torch.save(data, cache)
    print(f'Cached {len(objects)} objects to {cache}')
    return data


def density_color(d):
    return CMAP(float(np.clip(d, 0, 1)))


def text_color(rgba):
    r, g, b = rgba[:3]
    return 'white' if 0.299 * r + 0.587 * g + 0.114 * b < 0.62 else INK


def pick(objects, k, min_box_px, min_iou, highest):
    """k objects from one end of the density range, visible in a camera, one per scene."""
    picked, scenes = [], set()
    for o in sorted(objects, key=lambda o: o['density'], reverse=highest):
        if o['view'] is None or o['scene'] in scenes or o['iou'] < min_iou:
            continue
        uv = o['view'][1]
        if uv[:, 1].max() - uv[:, 1].min() < min_box_px:
            continue
        picked.append(o)
        scenes.add(o['scene'])
        if len(picked) == k:
            break
    return picked


def draw_crop(ax, o, crop_px=320):
    """Square camera crop around the projected box; thin box in the density color, value top left."""
    img_path, uv = o['view']
    color = density_color(o['density'])
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    size = int(min(max(x1 - x0, y1 - y0) * 1.35, 900))
    # keep the window inside the 1600x900 image (no black borders); the box may then sit off-center
    left = int(np.clip((x0 + x1) / 2 - size / 2, 0, 1600 - size))
    top = int(np.clip((y0 + y1) / 2 - size / 2, 0, 900 - size))
    crop = Image.open(img_path).crop((left, top, left + size, top + size)).resize((crop_px, crop_px), Image.LANCZOS)
    scale = crop_px / size
    ax.imshow(crop)
    # box as in tools/vis_nuscenes.py: the two end faces (corners 0-3, 4-7) and the four side edges
    pts = np.c_[(uv[:, 0] - left) * scale, (uv[:, 1] - top) * scale]
    for face in (pts[:4], pts[4:], *(pts[[i, i + 4]] for i in range(4))):
        ax.add_patch(Polygon(face, fill=False, edgecolor=color, linewidth=1.5))
    ax.set_xlim(0, crop_px)
    ax.set_ylim(crop_px, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(INK)
        spine.set_linewidth(0.5)
    # density (top left, on a swatch of its color) and distance (bottom right)
    ax.text(0.035, 0.965, f'{o["density"]:.2f}', transform=ax.transAxes, ha='left', va='top', fontsize=9,
            color=text_color(color), bbox=dict(boxstyle='square,pad=0.25', facecolor=color, edgecolor='none'))
    ax.text(0.965, 0.035, f'{o["distance"]:.0f} m', transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5,
            color='white', path_effects=[pe.withStroke(linewidth=1.6, foreground='black', alpha=0.6)])


def gallery(objects, args, path):
    classes = [c for c in args.classes if any(CLASS_NAMES[o['label']] == c for o in objects)]
    k = args.k
    densities = np.array([o['density'] for o in objects])
    by_class = {c: [o for o in objects if CLASS_NAMES[o['label']] == c] for c in classes}
    groups = {c: (pick(by_class[c], k, args.min_box_px, args.min_iou, False),
                  pick(by_class[c], k, args.min_box_px, args.min_iou, True)) for c in classes}

    # fixed sizes in inches, so the spacing does not change with the number of rows
    head_in, gap_in, rows_in, top_in, bottom_in = 2.3, 1.0, 2.0 * len(classes), 0.45, 0.1
    height = top_in + head_in + gap_in + rows_in + bottom_in
    fig = plt.figure(figsize=(12, height), facecolor='white')
    outer = fig.add_gridspec(2, 1, height_ratios=[head_in, rows_in], hspace=gap_in / ((head_in + rows_in) / 2),
                             left=0.07, right=0.985, top=1 - top_in / height, bottom=bottom_in / height)

    # --- (a) distribution of the density over all matched val objects
    hdr = outer[0].subgridspec(2, 1, height_ratios=[3.0, 0.14], hspace=0.0)
    ax = fig.add_subplot(hdr[0])
    n_bins = 25
    delta = 1.0 / n_bins
    counts, edges = np.histogram(densities, bins=n_bins, range=(0, 1))
    frac = 100 * counts / counts.sum()
    median = np.median(densities)
    ax.grid(color='tab:grey', linestyle=(0, (1, 5)), linewidth=1, zorder=0)
    ax.bar(edges[:-1], frac, width=delta, align='edge', color='b', edgecolor='k',
           label=f'all detections (n = {len(objects):,})', zorder=5)
    ax.axvline(median, linestyle='--', color='tab:grey', zorder=15, label=f'median = {median:.2f}')
    # the examples of (b), stacked as markers on top of their bin
    stack = np.zeros(n_bins, dtype=int)
    for j, d in enumerate(sorted(o['density'] for c in classes for g in groups[c] for o in g)):
        b = min(int(d / delta), n_bins - 1)
        ax.scatter(edges[b] + delta / 2, frac[b] + 0.55 + 0.75 * stack[b], marker='v', s=55,
                   color=density_color(d), edgecolor='k', linewidth=0.8, zorder=20,
                   label='examples in (b)' if j == 0 else None)
        stack[b] += 1
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(frac.max() * 1.18, (frac + 0.75 * stack).max() + 1.0))
    ax.set_xticklabels([])
    ax.set_ylabel('% of detections', fontsize=13)
    ax.tick_params(axis='both', labelsize=11)
    ax.legend(loc='upper left', framealpha=1.0, fontsize=11)
    ax.set_title('(a)  Normalized NF feature density of the true-positive detections (PETR, nuScenes val)',
                 fontsize=13, loc='left', pad=8)

    cax = fig.add_subplot(hdr[1])
    cax.imshow(np.linspace(0, 1, 256)[None], aspect='auto', cmap=CMAP, extent=(0, 1, 0, 1))
    cax.set_xlim(0, 1)
    cax.set_yticks([])
    cax.tick_params(axis='x', labelsize=11)
    cax.set_xlabel('normalized density', fontsize=13, labelpad=2)
    cax.text(0.0, -2.6, '\u2190 unfamiliar: high epistemic uncertainty', transform=cax.transAxes, ha='left',
             va='top', fontsize=11, style='italic', color=CMAP(0.0))
    cax.text(1.0, -2.6, 'familiar: low epistemic uncertainty \u2192', transform=cax.transAxes, ha='right',
             va='top', fontsize=11, style='italic', color=CMAP(1.0))

    # --- (b) per class the k lowest (left) and k highest (right) density objects
    rows = outer[1].subgridspec(len(classes) + 1, 2 * k + 1, height_ratios=[0.2] + [1] * len(classes),
                                width_ratios=[1] * k + [0.08] + [1] * k, hspace=0.05, wspace=0.03)
    tax = fig.add_subplot(rows[0, :])
    tax.axis('off')
    tax.text(0.0, 1.35, '(b)  Examples per class, one object per scene', fontsize=13, color=INK,
             transform=tax.transAxes, ha='left', va='bottom')
    for col, txt in enumerate(['lowest density', 'highest density']):
        hax = fig.add_subplot(rows[0, col * (k + 1):col * (k + 1) + k])
        hax.axis('off')
        hax.set_xlim(0, 1)
        hax.set_ylim(0, 1)
        hax.text(0.5, 0.3, txt, ha='center', va='bottom', fontsize=12, color=INK)
        hax.plot([0.005, 0.995], [0.12, 0.12], color=INK, linewidth=0.7)
    for r, c in enumerate(classes, start=1):
        for g, picked in enumerate(groups[c]):
            for i in range(k):
                ax = fig.add_subplot(rows[r, g * (k + 1) + i])
                if i < len(picked):
                    draw_crop(ax, picked[i])
                else:
                    ax.axis('off')
                if g == 0 and i == 0:
                    ax.set_ylabel(c.replace('_', ' '), fontsize=12, color=INK, labelpad=6)
    fig.savefig(path, dpi=150, facecolor='white', pil_kwargs=dict(quality=88))
    plt.close(fig)
    print(f'Saved {path}')


def binned(x, y, bins):
    idx = np.digitize(x, bins) - 1
    stats = []
    for b in range(len(bins) - 1):
        v = y[idx == b]
        if len(v) >= 30:
            stats.append(((bins[b] + bins[b + 1]) / 2, *np.percentile(v, [25, 50, 75])))
    return np.array(stats)


def factors(objects, args, path):
    d = np.array([o['density'] for o in objects])
    dist = np.array([o['distance'] for o in objects])
    score = np.array([o['score'] for o in objects])
    labels = np.array([CLASS_NAMES[o['label']] for o in objects])
    fontsize = 13

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor='white')
    palette = ['#1565c0', '#8e24aa', '#00897b', '#6d4c41']

    ax = axes[0]
    for c, color in zip(args.factor_classes, palette):
        s = binned(dist[labels == c], d[labels == c], np.arange(0, 56, 5))
        if len(s):
            ax.fill_between(s[:, 0], s[:, 1], s[:, 3], color=color, alpha=0.12, linewidth=0)
            ax.plot(s[:, 0], s[:, 2], color=color, linewidth=2.4, marker='o', markersize=4.5, label=c.replace('_', ' '))
    ax.set_xlabel('distance to the ego vehicle [m]', fontsize=fontsize)
    ax.set_ylabel('normalized density', fontsize=fontsize)
    ax.set_title('(a)  Density vs. distance (median, IQR)', fontsize=fontsize, loc='left')
    ax.legend(frameon=False, fontsize=fontsize - 2, loc='lower left', ncol=2)

    ax = axes[1]
    ax.hexbin(score, d, gridsize=34, extent=(args.min_score, 1, 0, 1), cmap='Blues', mincnt=1, bins='log',
              linewidths=0.2)
    s = binned(score, d, np.linspace(args.min_score, 1, 15))
    ax.plot(s[:, 0], s[:, 2], color=INK, linewidth=2.2, label='median')
    rho = np.corrcoef(np.argsort(np.argsort(score)), np.argsort(np.argsort(d)))[0, 1]
    ax.set_xlabel('detector confidence', fontsize=fontsize)
    ax.set_title('(b)  Density vs. confidence', fontsize=fontsize, loc='left')
    ax.text(0.97, 0.05, f'Spearman $\\rho$ = {rho:.2f}', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=fontsize - 2)
    ax.legend(frameon=False, fontsize=fontsize - 2, loc='upper left')

    for ax in axes:
        ax.set_ylim(0, 1)
        ax.grid(color='#eceff1', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=fontsize - 2)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)
    print(f'Saved {path}')


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data = load_objects(args)
    objects = [o for o in data['objects'] if o['score'] >= args.min_score]
    plt.rcParams['font.family'] = 'DejaVu Sans'
    gallery(objects, args, os.path.join(args.out_dir, 'nf_density_gallery.jpg'))
    factors(objects, args, os.path.join(args.out_dir, 'nf_density_factors.png'))


if __name__ == '__main__':
    main()
