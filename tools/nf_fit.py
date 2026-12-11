import argparse
import os

import matplotlib.pyplot as plt
import normflows as nf
import torch
import torch.nn as nn
import tqdm
from mmengine import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner, load_checkpoint
from torch.optim.lr_scheduler import LinearLR
from torch.utils.data import DataLoader, TensorDataset

from mmdet3d.registry import MODELS
from mmdet3d.structures.ops.iou3d_calculator import BboxOverlapsNearest3D


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description='MMDet benchmark a model with Normalizing Flows')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('tp_threshold', type=float, help='threshold for true positive matches')
    parser.add_argument('--num-layers', type=int, default=16, help='number of affine coupling layers per flow (PETR: 32, SECOND: 16)')
    parser.add_argument('--epochs', type=int, default=60, help='training epochs per class flow')
    args = parser.parse_args()
    return args

def get_prior_log_prob(labels, num_classes):
    """Computes the prior log probability of each class."""
    class_counts = torch.bincount(labels, minlength=num_classes)
    total_samples = labels.size(0)
    return torch.log(class_counts.float() / total_samples)

def nf_fit(features, labels, num_classes, device='cuda:0', num_layers=16, epochs=60):
    """
    Fits a Normalizing Flow model for each class to estimate the data distribution.

    Args:
        features (torch.Tensor): The input feature vectors.
        labels (torch.Tensor): The corresponding class labels.
        num_classes (int): The total number of classes.
        device (str): The device to use for training ('cuda' or 'cpu').

    Returns:
        nn.ModuleList: A list containing a trained Normalizing Flow model for each class.
    """
    # Hyperparameters for the Normalizing Flow models
    feature_dim = features.shape[1]
    hidden_units = 32
    lr = 1e-4
    final_lr = 1e-6
    batch_size = 256
    weight_decay = 1e-6

    trained_flows = nn.ModuleList()
    print(f"Training Normalizing Flows on {device}...")

    for c in range(num_classes):
        print(f"\n--- Fitting Flow for Class {c} ---")
        cls_features = features[labels == c]
        num_samples = cls_features.shape[0]
        print(f"Number of samples for class {c}: {num_samples}")

        base = nf.distributions.base.DiagGaussian(feature_dim, trainable=False).to(device)
        
        # A sequence of invertible transformations (the "flow")
        flows = []
        for _ in range(num_layers):
            # Each coupling layer uses an MLP to learn the transformation parameters
            # The MLP input is half the features, output is params for the other half
            param_map = nf.nets.MLP([feature_dim // 2, hidden_units, hidden_units, feature_dim], init_zeros=True)
            flows.append(nf.flows.AffineCouplingBlock(param_map))
            flows.append(nf.flows.Permute(feature_dim, mode='swap'))

        model = nf.NormalizingFlow(base, flows).to(device)

        # Set up the optimizer and data loader
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=final_lr / lr, total_iters=epochs)
        dataset = TensorDataset(cls_features)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

        # Train the model
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            pbar = tqdm.tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
            for (batch_features, ) in pbar:
                optimizer.zero_grad()
                # The loss is the negative log-likelihood of the data under the model
                loss = model.forward_kld(batch_features.to(device))
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{scheduler.get_last_lr()[0]:.2e}'})
            scheduler.step()
        
        print(f"Finished training for class {c}. Final loss: {epoch_loss / len(dataloader):.4f}")
        model.eval()
        trained_flows.append(model)

    return trained_flows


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

    # --- Fit Normalizing Flow Models ---
    fit_device = 'cuda'
    nf_models = nf_fit(train_features, train_labels, num_classes, device=fit_device,
                       num_layers=args.num_layers, epochs=args.epochs)
    
    prior_log_prob = get_prior_log_prob(train_labels, num_classes)

    # --- Calculate Log Probabilities on Training Set ---
    print("\nCalculating log probabilities for training set...")
    with torch.no_grad():
        log_probs_per_class = []
        for nf_model in tqdm.tqdm(nf_models, desc="LogProb Train"):
            log_prob = nf_model.log_prob(train_features.to(fit_device))
            log_probs_per_class.append(log_prob.cpu().unsqueeze(1))

    train_log_probs = torch.cat(log_probs_per_class, dim=1)
    train_log_probs = train_log_probs + prior_log_prob.to(train_log_probs.device)
    train_uncertainty = torch.logsumexp(train_log_probs, dim=-1)

    # --- Filter NaN values from training set ---
    nan_mask = torch.isnan(train_uncertainty)
    train_uncertainty = train_uncertainty[~nan_mask]

    # --- Normalize and Save Training Results ---
    train_min_log_prob = torch.quantile(train_uncertainty, 0.001)
    train_max_log_prob = torch.quantile(train_uncertainty, 0.999)
    
    train_uncertainty_normalized = (train_uncertainty - train_min_log_prob) / (train_max_log_prob - train_min_log_prob)
    train_uncertainty_normalized = torch.clamp(train_uncertainty_normalized, 0, 1)
    mean_log_prob_normalized = train_uncertainty_normalized.mean().item()

    torch.save(
        obj={
            'nf_models': nf_models,
            'prior_log_prob': prior_log_prob,
            'min_log_prob': train_min_log_prob,
            'max_log_prob': train_max_log_prob,
            'mean_log_prob_normalized': mean_log_prob_normalized
        },
        f=os.path.join(save_dir, f'train_nf_data_{tp_threshold:.2f}.pt')
    )

    plt.figure(figsize=(10, 6))
    plt.hist(train_uncertainty.numpy(), bins=50, density=True, label='Train')
    plt.axvline(train_uncertainty.mean().item(), color='r', linestyle='dashed', linewidth=1, label='Train Mean')
    plt.text(train_uncertainty.mean().item(), plt.ylim()[1] * 0.9, f'Train Mean: {train_uncertainty.mean():.2f}', color='r')
    plt.xlabel("NF Log Density")
    plt.ylabel("Frequency")
    plt.title("NF Uncertainty (Training Set)")
    plt.legend(loc='upper right')
    plt.savefig(os.path.join(save_dir, f'train_uncertainty_nf_{tp_threshold:.2f}.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(train_uncertainty_normalized.numpy(), bins=50, density=True)
    plt.axvline(mean_log_prob_normalized, color='r', linestyle='dashed', linewidth=1)
    plt.text(mean_log_prob_normalized, plt.ylim()[1] * 0.9, f'Mean: {mean_log_prob_normalized:.2f}', color='r')
    plt.xlabel("Normalized NF Log Density")
    plt.ylabel("Frequency")
    plt.title("Normalized NF Uncertainty (Training Set)")
    plt.xlim(0, 1)
    plt.savefig(os.path.join(save_dir, f'train_uncertainty_normalized_nf_{tp_threshold:.2f}.png'))
    plt.close()

    # --- Calculate Log Probabilities on Validation Set ---
    print("\nCalculating log probabilities for validation set...")
    with torch.no_grad():
        log_probs_per_class = []
        # For each class-specific NF model, calculate log_prob for all validation features at once
        for nf_model in tqdm.tqdm(nf_models, desc="LogProb Val"):
            # Move all features to the device and calculate log probability
            log_prob = nf_model.log_prob(val_features.to(fit_device))
            log_probs_per_class.append(log_prob.cpu().unsqueeze(1))

    val_log_prob = torch.cat(log_probs_per_class, dim=1)
    val_log_prob = val_log_prob + prior_log_prob.to(val_log_prob.device)
    val_uncertainty = torch.logsumexp(val_log_prob, dim=-1)

    # --- Filter NaN values from validation set ---
    nan_mask = torch.isnan(val_uncertainty)
    val_uncertainty = val_uncertainty[~nan_mask]

    # --- Normalize and Plot Validation Results ---
    val_uncertainty_normalized = (val_uncertainty - train_min_log_prob) / (train_max_log_prob - train_min_log_prob)
    val_uncertainty_normalized = torch.clamp(val_uncertainty_normalized, 0, 1)


    plt.figure(figsize=(10, 6))
    plt.hist(val_uncertainty.numpy(), bins=50, density=True, label='Validation')
    plt.axvline(val_uncertainty.mean().item(), color='r', linestyle='dashed', linewidth=1, label='Validation Mean')
    plt.text(val_uncertainty.mean().item(), plt.ylim()[1] * 0.9, f'Val Mean: {val_uncertainty.mean():.2f}', color='r')
    plt.xlabel("NF Log Density")
    plt.ylabel("Frequency")
    plt.title("NF Uncertainty (Validation Set)")
    plt.legend(loc='upper right')
    plt.savefig(os.path.join(save_dir, f'val_uncertainty_nf_{tp_threshold:.2f}.png'))
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.hist(val_uncertainty_normalized.numpy(), bins=50, density=True)
    plt.axvline(val_uncertainty_normalized.mean().item(), color='r', linestyle='dashed', linewidth=1)
    plt.text(val_uncertainty_normalized.mean().item(), plt.ylim()[1] * 0.9, f'Mean: {val_uncertainty_normalized.mean():.2f}', color='r')
    plt.xlabel("Normalized NF Log Density")
    plt.ylabel("Frequency")
    plt.title("Normalized NF Uncertainty (Validation Set)")
    plt.xlim(0, 1)
    plt.savefig(os.path.join(save_dir, f'val_uncertainty_normalized_nf_{tp_threshold:.2f}.png'))
    plt.close()


if __name__ == '__main__':
    main()
