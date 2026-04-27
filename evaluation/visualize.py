"""Visualization utilities for StarGAN results."""
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

import config


def denormalize(tensor):
    """Convert from [-1,1] to [0,1] for display."""
    return (tensor + 1) / 2


def plot_training_curves(history, save_path=None):
    """Plot training loss curves from history dict."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # D losses
    if history["d_loss"]:
        axes[0, 0].plot(history["d_loss"], alpha=0.3)
        axes[0, 0].set_title("D Total Loss")
        axes[0, 0].set_xlabel("D step")

    if history["d_adv"]:
        axes[0, 1].plot(history["d_adv"], alpha=0.3)
        axes[0, 1].set_title("D Adversarial")
        axes[0, 1].set_xlabel("D step")

    if history["d_cls"]:
        axes[0, 2].plot(history["d_cls"], alpha=0.3)
        axes[0, 2].set_title("D Classification")
        axes[0, 2].set_xlabel("D step")

    # G losses
    if history["g_loss"]:
        axes[1, 0].plot(history["g_loss"], alpha=0.3)
        axes[1, 0].set_title("G Total Loss")
        axes[1, 0].set_xlabel("G step")

    if history["g_adv"]:
        axes[1, 1].plot(history["g_adv"], alpha=0.3)
        axes[1, 1].set_title("G Adversarial")
        axes[1, 1].set_xlabel("G step")

    if history["g_rec"]:
        axes[1, 2].plot(history["g_rec"], alpha=0.3)
        axes[1, 2].set_title("G Reconstruction (L1)")
        axes[1, 2].set_xlabel("G step")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved training curves: {save_path}")
    plt.close()


@torch.no_grad()
def generate_translation_grid(generator, images, labels, device=None, save_path=None):
    """
    Generate a grid showing each image with each attribute toggled.

    Columns: original, attr1, attr2, ..., attr5
    Rows: one per input image
    """
    device = device or config.get_device()
    generator.eval()

    images = images.to(device)
    labels = labels.to(device)
    n = len(images)

    rows = [denormalize(images.cpu())]  # column 0: originals

    for i in range(config.NUM_DOMAINS):
        target = labels.clone()
        target[:, i] = 1.0 - target[:, i]
        translated = generator(images, target)
        rows.append(denormalize(translated.cpu()))

    # Stack: (num_cols, n, 3, H, W) -> interleave for grid
    all_imgs = []
    for img_idx in range(n):
        for col in rows:
            all_imgs.append(col[img_idx])

    grid = make_grid(all_imgs, nrow=len(rows), padding=2)
    grid_np = grid.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(1, 1, figsize=(2 * len(rows), 2 * n))
    ax.imshow(grid_np)
    ax.axis("off")

    # Column labels
    col_labels = ["Original"] + config.SELECTED_ATTRS
    cell_w = config.IMAGE_SIZE + 2  # padding=2
    for j, label in enumerate(col_labels):
        ax.text(j * cell_w + cell_w / 2, -5, label,
                ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved translation grid: {save_path}")
    plt.close()

    generator.train()


@torch.no_grad()
def generate_reconstruction_triplets(generator, images, labels, device=None, save_path=None):
    """
    Show original -> translated -> reconstructed triplets.
    """
    device = device or config.get_device()
    generator.eval()

    images = images.to(device)
    labels = labels.to(device)

    # Generate random target
    target = labels.clone()
    rand = torch.rand_like(target)
    target[rand < 0.5] = 1.0 - target[rand < 0.5]

    translated = generator(images, target)
    reconstructed = generator(translated, labels)

    triplets = []
    for i in range(len(images)):
        triplets.append(denormalize(images[i].cpu()))
        triplets.append(denormalize(translated[i].cpu()))
        triplets.append(denormalize(reconstructed[i].cpu()))

    grid = make_grid(triplets, nrow=3, padding=2)
    grid_np = grid.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(1, 1, figsize=(6, 2 * len(images)))
    ax.imshow(grid_np)
    ax.axis("off")
    ax.set_title("Original -> Translated -> Reconstructed", fontsize=10)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved reconstruction triplets: {save_path}")
    plt.close()

    generator.train()
