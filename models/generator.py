"""StarGAN Generator: Encoder - Residual Blocks - Decoder."""
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual block with InstanceNorm."""

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.InstanceNorm2d(dim, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.InstanceNorm2d(dim, affine=True),
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """
    StarGAN Generator.

    Input: image (3ch) + spatially replicated target labels (c_dim ch) = (3+c_dim)ch
    Output: translated image (3ch)
    """

    def __init__(self, conv_dim=64, c_dim=5, num_resblocks=6):
        super().__init__()

        # Encoder
        encoder = [
            nn.Conv2d(3 + c_dim, conv_dim, 7, padding=3, bias=False),
            nn.InstanceNorm2d(conv_dim, affine=True),
            nn.ReLU(inplace=True),
        ]
        # Downsampling: 128->64->32
        curr_dim = conv_dim
        for _ in range(2):
            encoder += [
                nn.Conv2d(curr_dim, curr_dim * 2, 4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(curr_dim * 2, affine=True),
                nn.ReLU(inplace=True),
            ]
            curr_dim *= 2

        # Bottleneck (6 residual blocks at 256ch, 32x32)
        bottleneck = [ResidualBlock(curr_dim) for _ in range(num_resblocks)]

        # Decoder
        decoder = []
        # Upsampling: 32->64->128
        for _ in range(2):
            decoder += [
                nn.ConvTranspose2d(curr_dim, curr_dim // 2, 4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(curr_dim // 2, affine=True),
                nn.ReLU(inplace=True),
            ]
            curr_dim //= 2

        decoder += [
            nn.Conv2d(curr_dim, 3, 7, padding=3, bias=False),
            nn.Tanh(),
        ]

        self.encoder = nn.Sequential(*encoder)
        self.bottleneck = nn.Sequential(*bottleneck)
        self.decoder = nn.Sequential(*decoder)

    def forward(self, x, c):
        """
        Args:
            x: input images (B, 3, H, W)
            c: target domain labels (B, c_dim)
        Returns:
            translated images (B, 3, H, W)
        """
        # Replicate labels spatially and concatenate with image
        c = c.unsqueeze(2).unsqueeze(3)            # (B, c_dim, 1, 1)
        c = c.expand(-1, -1, x.size(2), x.size(3)) # (B, c_dim, H, W)
        x = torch.cat([x, c], dim=1)               # (B, 3+c_dim, H, W)

        out = self.encoder(x)
        out = self.bottleneck(out)
        out = self.decoder(out)
        return out
