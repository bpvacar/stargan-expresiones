"""FID score computation using InceptionV3 features."""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
from tqdm import tqdm

import config


class InceptionFeatureExtractor:
    """Extract features from InceptionV3 pool3 layer. Runs on CPU for MPS stability."""

    def __init__(self, device=None):
        # Always use CPU for InceptionV3 to avoid MPS segfaults
        self.device = torch.device("cpu")
        self.model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        self.model.fc = torch.nn.Identity()  # remove classifier
        self.model.eval()
        self.model.to(self.device)

        self.resize = torch.nn.Upsample(size=(299, 299), mode="bilinear", align_corners=False)

    @torch.no_grad()
    def extract(self, images_tensor):
        """Extract features from a batch of images in [-1,1] range."""
        images = images_tensor.cpu()
        images = (images + 1) / 2  # [-1,1] -> [0,1]
        images = self.resize(images)

        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        images = (images - mean) / std

        features = self.model(images)
        return features.numpy()


def _matrix_sqrt_eigen(mat):
    """Compute matrix square root via eigenvalue decomposition (avoids scipy segfaults)."""
    eigvals, eigvecs = np.linalg.eigh(mat)
    # Clamp small negative eigenvalues to zero (numerical noise)
    eigvals = np.maximum(eigvals, 0)
    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T


def compute_fid(real_features, fake_features):
    """Compute FID between two sets of InceptionV3 features."""
    mu_real = np.mean(real_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)

    mu_fake = np.mean(fake_features, axis=0)
    sigma_fake = np.cov(fake_features, rowvar=False)

    diff = mu_real - mu_fake

    # sqrt(sigma_real @ sigma_fake) via eigen decomposition
    # First compute sigma_real^(1/2)
    sqrt_sigma_real = _matrix_sqrt_eigen(sigma_real)
    # Then covmean = sqrt(sqrt_sigma_real @ sigma_fake @ sqrt_sigma_real)
    product = sqrt_sigma_real @ sigma_fake @ sqrt_sigma_real
    covmean = _matrix_sqrt_eigen(product)

    fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2 * covmean)
    return float(fid)


def compute_fid_from_loader(generator, data_loader, num_samples, device=None):
    """
    Compute FID by generating translations from a dataloader.

    For each batch: randomly generate target labels, translate, collect features.
    """
    import gc
    device = device or config.get_device()

    # Step 1: Generate all fake images on MPS, store as CPU tensors
    print("Step 1/3: Generating translated images...")
    real_imgs_list = []
    fake_imgs_list = []
    count = 0

    generator.eval()
    with torch.no_grad():
        for imgs, labels in tqdm(data_loader, desc="Generating"):
            if count >= num_samples:
                break

            imgs_dev = imgs.to(device)
            labels_dev = labels.to(device)

            target = labels_dev.clone()
            rand = torch.rand_like(target)
            target[rand < 0.5] = 1.0 - target[rand < 0.5]

            fake = generator(imgs_dev, target)

            real_imgs_list.append(imgs.clone())
            fake_imgs_list.append(fake.cpu().clone())
            count += len(imgs)

            del imgs_dev, labels_dev, target, fake
    generator.train()

    # Free MPS memory before running Inception on CPU
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()

    # Step 2: Extract features on CPU
    print("Step 2/3: Extracting InceptionV3 features on CPU...")
    extractor = InceptionFeatureExtractor()

    real_features_list = []
    fake_features_list = []

    for i in tqdm(range(len(real_imgs_list)), desc="Features"):
        real_feat = extractor.extract(real_imgs_list[i])
        fake_feat = extractor.extract(fake_imgs_list[i])
        real_features_list.append(real_feat)
        fake_features_list.append(fake_feat)

    real_features = np.concatenate(real_features_list, axis=0)[:num_samples]
    fake_features = np.concatenate(fake_features_list, axis=0)[:num_samples]

    # Step 3: Save features and compute FID in subprocess to avoid MPS cleanup crash
    import tempfile, subprocess, sys, json
    print("Step 3/3: Computing FID score...")

    with tempfile.TemporaryDirectory() as tmpdir:
        real_path = os.path.join(tmpdir, "real.npy")
        fake_path = os.path.join(tmpdir, "fake.npy")
        np.save(real_path, real_features)
        np.save(fake_path, fake_features)

        script = f"""
import numpy as np
real = np.load("{real_path}")
fake = np.load("{fake_path}")
mu_r, mu_f = np.mean(real, axis=0), np.mean(fake, axis=0)
s_r, s_f = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
eigvals, eigvecs = np.linalg.eigh(s_r)
eigvals = np.maximum(eigvals, 0)
sqrt_sr = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
product = sqrt_sr @ s_f @ sqrt_sr
eigvals2, eigvecs2 = np.linalg.eigh(product)
eigvals2 = np.maximum(eigvals2, 0)
covmean = eigvecs2 @ np.diag(np.sqrt(eigvals2)) @ eigvecs2.T
diff = mu_r - mu_f
fid = float(diff @ diff + np.trace(s_r + s_f - 2 * covmean))
print(fid)
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True,
        )
        fid = float(result.stdout.strip())

    return fid
