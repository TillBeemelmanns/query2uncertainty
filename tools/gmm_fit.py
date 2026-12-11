import argparse
import os

import matplotlib.pyplot as plt
import torch
import tqdm
from mmengine import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner, load_checkpoint

from mmdet3d.registry import MODELS
from mmdet3d.structures.ops.iou3d_calculator import (
    BboxOverlaps3D,
    BboxOverlapsNearest3D,
)

DOUBLE_INFO = torch.finfo(torch.double)
JITTERS = [0, DOUBLE_INFO.tiny] + [10 ** exp for exp in range(-308, 0, 1)]


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description='MMDet benchmark a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('tp_threshold', type=float, help='threshold for true positive matches')
    args = parser.parse_args()
    return args

def get_prior_log_prob(labels, num_classes):
    """Computes the prior log probability of each class."""
    class_counts = torch.bincount(labels, minlength=num_classes)
    total_samples = labels.size(0)
    return torch.log(class_counts.float() / total_samples)


def gmm_fit(features, labels, num_classes):
    # mean computation
    classwise_mean_features = []
    for c in tqdm.tqdm(range(num_classes)):
        cls_features = features[labels == c]
        mean_feature = torch.mean(cls_features, dim=0)
        classwise_mean_features.append(mean_feature)
    classwise_mean_features = torch.stack(classwise_mean_features)

    # covariance computation
    classwise_cov_features = []
    for c in tqdm.tqdm(range(num_classes)):
        cls_features = features[labels == c].t()
        cov_feature = torch.cov(cls_features)
        classwise_cov_features.append(cov_feature)
    classwise_cov_features = torch.stack(classwise_cov_features)

    gmm = None
    with torch.no_grad():
        for jitter_eps in JITTERS:
            try:
                jitter = jitter_eps * torch.eye(classwise_cov_features.shape[1], device=classwise_cov_features.device).unsqueeze(0)
                gmm = torch.distributions.MultivariateNormal(
                    loc=classwise_mean_features, covariance_matrix=(classwise_cov_features + jitter),
                )
            except RuntimeError as e:
                if "cholesky" in str(e):
                    continue
            except ValueError as e:
                if "The parameter covariance_matrix has invalid values" in str(e):
                    continue
            if gmm is not None:
                break
    
    # Check if gmm is still None after the loop
    if gmm is None:
        raise RuntimeError("Failed to create a valid MultivariateNormal distribution with the provided jitter values.")

    print("Fitted GMM with JITTER EPS= ", jitter_eps)
    
    return gmm


def extract_features(dataloader, model, tp_threshold, is_train=True):
    """Extracts features and labels from a dataloader."""
    features = torch.empty((0, 256), device=torch.device('cpu'))
    if is_train:
        labels = torch.empty(0, dtype=torch.long, device=torch.device('cpu'))
    
    desc = "Extracting Train Features" if is_train else "Extracting Val Features"
    for data in tqdm.tqdm(dataloader, desc=desc):
        with torch.no_grad():
            output = model.test_step(data)
        
        pred_boxes = output[0].pred_instances_3d.bboxes_3d
        pred_feature = output[0].pred_instances_3d.feature.cpu()
        gt_boxes = output[0].gt_instances_3d.bboxes_3d
        
        iou_matrix = BboxOverlapsNearest3D('lidar')(pred_boxes.tensor.cuda(), gt_boxes.tensor.cuda()).cpu()

        if is_train:
            pred_labels = output[0].pred_instances_3d.labels_3d
            gt_labels = output[0].gt_instances_3d.labels_3d.cpu()
            
            matches = (iou_matrix > tp_threshold).nonzero(as_tuple=False)
            valid_pairs = pred_labels[matches[:, 0]] == gt_labels[matches[:, 1]]
            matched_pred_features = pred_feature[matches[valid_pairs][:, 0]]
            matched_gt_labels = gt_labels[matches[valid_pairs][:, 1]]

            features = torch.cat((features, matched_pred_features), dim=0)
            labels = torch.cat((labels, matched_gt_labels), dim=0)
        else:
            matched_pred_indices = (iou_matrix > tp_threshold).any(dim=1).nonzero(as_tuple=True)[0]
            features = torch.cat((features, pred_feature[matched_pred_indices]), dim=0)

    return (features, labels) if is_train else features


def main():
    args = parse_args()
    init_default_scope('mmdet3d')
    cfg = Config.fromfile(args.config)
    
    tp_threshold = args.tp_threshold
    num_classes = 10
    storage_device = torch.device('cpu')
    save_dir = os.path.join(os.path.dirname(args.checkpoint))
    
    features_cache_path = os.path.join(save_dir, 'features_cache.pt')

    if os.path.exists(features_cache_path):
        print(f"Loading cached features from {features_cache_path}...")
        cached_data = torch.load(features_cache_path, map_location=storage_device)
        train_features = cached_data['train_features']
        train_labels = cached_data['train_labels']
        val_features = cached_data['val_features']
    else:
        print("Cached features not found. Starting extraction...")
        train_dataloader = Runner.build_dataloader(cfg.train_dataloader)
        val_dataloader = Runner.build_dataloader(cfg.val_dataloader)
        model = MODELS.build(cfg.model)
        load_checkpoint(model, args.checkpoint, map_location='cuda:0')
        model.cuda()
        model.eval()

        train_features, train_labels = extract_features(train_dataloader, model, tp_threshold, is_train=True)
        val_features = extract_features(val_dataloader, model, tp_threshold, is_train=False)
        
        print(f"\nSaving extracted features to {features_cache_path}...")
        torch.save({
            'train_features': train_features,
            'train_labels': train_labels,
            'val_features': val_features,
        }, features_cache_path)


    print(f"\nShape of train_features: {train_features.shape}")
    print(f"Shape of train_labels: {train_labels.shape}")
    print(f"Features consume: {(train_features.element_size() * train_features.numel()) / 1024 / 1024 / 1024:.2f} GB")


    gmm = gmm_fit(train_features, train_labels, num_classes)
    
    prior_log_prob = get_prior_log_prob(train_labels, num_classes)

    # get train max min log prob
    train_log_probs = gmm.log_prob(train_features[:, None, :])

    train_log_probs = train_log_probs + prior_log_prob

    train_uncertainty = torch.logsumexp(train_log_probs, dim=-1)

    #torch.save(train_uncertainty, os.path.join(save_dir, "train_uncertainty.pt"))

    # Remove outliers before computing max and min log prob
    # q1 = torch.quantile(train_uncertainty, 0.10)
    # q3 = torch.quantile(train_uncertainty, 0.90)
    # iqr = q3 - q1
    # lower_bound = q1 - 1.5 * iqr
    # upper_bound = q3 + 1.5 * iqr

    # filtered_train_uncertainty = train_uncertainty[(train_uncertainty > lower_bound) & (train_uncertainty < upper_bound)]

    # train_min_log_prob = filtered_train_uncertainty.min().item()
    # train_max_log_prob = filtered_train_uncertainty.max().item()
    
    train_min_log_prob = torch.quantile(train_uncertainty, 0.0025)
    train_max_log_prob = torch.quantile(train_uncertainty, 0.9990)

    # Normalize train_uncertainty based on its min and max
    train_uncertainty_normalized = (train_uncertainty - train_min_log_prob) \
        / (train_max_log_prob - train_min_log_prob)
    train_uncertainty_normalized = torch.clamp(train_uncertainty_normalized, 0, 1)

    mean_log_prob_normalized = train_uncertainty_normalized.mean().item()

    # Save the GMM data
    torch.save(
        obj={
            'gmm': gmm,
            'prior_log_prob': prior_log_prob,
            'min_log_prob': train_min_log_prob,
            'max_log_prob': train_max_log_prob,
            'mean_log_prob_normalized': mean_log_prob_normalized
        },
        f=os.path.join(save_dir, f'train_gmm_data_{tp_threshold:.2f}.pt')
    )

    plt.figure()
    plt.hist(train_uncertainty_normalized.numpy(), bins=50, density=True)
    plt.axvline(mean_log_prob_normalized, color='r', linestyle='dashed', linewidth=1)
    plt.text(mean_log_prob_normalized, plt.ylim()[1] * 0.9, f'Mean: {mean_log_prob_normalized:.2f}', color='r')
    plt.xlabel("Normalized GMM Log Density")
    plt.ylabel("Frequency (normalized)")
    plt.title("Normalized GMM Uncertainty")
    plt.xlim(0, 1)
    plt.savefig(os.path.join(save_dir, f'train_uncertainty_normalized_{tp_threshold:.2f}.png'))
    plt.close()

    plt.figure()
    plt.hist(train_uncertainty.numpy(), bins=50, density=True, range=(-250, 500))
    plt.axvline(train_uncertainty.mean().item(), color='r', linestyle='dashed', linewidth=1)
    plt.text(train_uncertainty.mean().item(), plt.ylim()[1] * 0.9, f'Mean: {train_uncertainty.mean():.2f}', color='r')
    plt.axvline(train_min_log_prob.item(), color='blue', linestyle='dashdot', linewidth=1)
    plt.axvline(train_max_log_prob.item(), color='blue', linestyle='dashdot', linewidth=1)
    plt.text(train_min_log_prob.item(), plt.ylim()[1] * 0.8, f'Lower: {train_min_log_prob:.2f}', color='blue')
    plt.text(train_max_log_prob.item(), plt.ylim()[1] * 0.8, f'Upper: {train_max_log_prob:.2f}', color='blue')
    plt.xlim(-250, 500)
    plt.xlabel("GMM Log Density")
    plt.ylabel("Frequency (normalized)")
    plt.title("GMM Uncertainty")
    plt.savefig(os.path.join(save_dir, f'train_uncertainty_{tp_threshold:.2f}.png'))
    plt.close()


    # --- Calculate Log Probabilities on Validation Set ---
    val_log_prob = gmm.log_prob(val_features[:, None, :])
    
    # log(z,y) + log(y)
    val_log_prob = val_log_prob + prior_log_prob

    # log q(z)
    val_uncertainty = torch.logsumexp(val_log_prob, dim=-1)

    # Normalize val_uncertainty based on train min and max
    val_uncertainty_normalized = (val_uncertainty - train_min_log_prob) \
        / (train_max_log_prob - train_min_log_prob)
    val_uncertainty_normalized = torch.clamp(val_uncertainty_normalized, 0, 1)

    plt.figure()
    plt.hist(val_uncertainty_normalized.numpy(), bins=50, density=True)
    plt.axvline(val_uncertainty_normalized.mean().item(), color='r', linestyle='dashed', linewidth=1)
    plt.text(val_uncertainty_normalized.mean().item(), plt.ylim()[1] * 0.9, f'Mean: {val_uncertainty_normalized.mean():.2f}', color='r')
    plt.xlabel("Normalized GMM Log Density")
    plt.ylabel("Frequency (normalized)")
    plt.title("Normalized GMM Uncertainty")
    plt.xlim(0, 1)
    plt.savefig(os.path.join(save_dir, f'val_uncertainty_normalized_{tp_threshold:.2f}.png'))
    plt.close()


    plt.figure()
    plt.hist(val_uncertainty.numpy(), bins=50, density=True, range=(-250, 400))
    plt.axvline(val_uncertainty.mean().item(), color='r', linestyle='dashed', linewidth=1)
    plt.text(val_uncertainty.mean().item(), plt.ylim()[1] * 0.9, f'Mean: {val_uncertainty.mean():.2f}', color='r')
    plt.xlim(train_min_log_prob, train_max_log_prob)
    plt.xlabel("GMM Log Density")
    plt.ylabel("Frequency (normalized)")
    plt.title("GMM Uncertainty")
    plt.savefig(os.path.join(save_dir, f'val_uncertainty_{tp_threshold:.2f}.png'))
    plt.close()


if __name__ == '__main__':
    main()
