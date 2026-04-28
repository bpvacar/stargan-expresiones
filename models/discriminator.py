"""StarGAN Discriminator: PatchGAN source head + auxiliary domain classifier."""
import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """
    StarGAN Discriminator.

    Shared backbone -> two heads:
        - Source head (PatchGAN): real/fake logits (4x4 spatial)
        - Domain head: binary attribute classification (c_dim outputs)
    """

    def __init__(self, image_size=128, conv_dim=64, c_dim=5):
        super().__init__()

        # Shared backbone: 5 strided conv layers
        # 128->64->32->16->8->4
        layers = [
            nn.utils.spectral_norm(nn.Conv2d(3, conv_dim, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
        ]
        curr_dim = conv_dim
        for _ in range(4):
            layers += [
                nn.utils.spectral_norm(nn.Conv2d(curr_dim, curr_dim * 2, 4, stride=2, padding=1)),
                nn.LeakyReLU(0.2),
            ]
            curr_dim *= 2
        # curr_dim = 1024, spatial = 4x4

        self.backbone = nn.Sequential(*layers)

        # Source head (PatchGAN): (B, 1024, 4, 4) -> (B, 1, 4, 4)
        self.src_head = nn.utils.spectral_norm(
            nn.Conv2d(curr_dim, 1, 3, stride=1, padding=1, bias=False)
        )

        # Domain head: (B, 1024, 4, 4) -> (B, c_dim)
        # Use a kernel that matches the spatial size
        kernel_size = image_size // (2 ** 5)  # 128 // 32 = 4
        self.cls_head = nn.utils.spectral_norm(
            nn.Conv2d(curr_dim, c_dim, kernel_size, bias=False)
        )

    def forward(self, x):
        """
        Args:
            x: images (B, 3, H, W)
        Returns:
            out_src: real/fake logits (B, 1, 4, 4)
            out_cls: domain classification logits (B, c_dim)
        """
        h = self.backbone(x)
        out_src = self.src_head(h)
        out_cls = self.cls_head(h)
        return out_src, out_cls.squeeze(3).squeeze(2)  # (B, c_dim)
