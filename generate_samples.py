"""Generate translation grid samples from a trained StarGAN checkpoint."""
import argparse
import os
import torch

import config
from models import Generator
from data import get_celeba_loader
from evaluation.visualize import generate_translation_grid


def main():
    parser = argparse.ArgumentParser(description="Generate StarGAN translation samples")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint file")
    parser.add_argument("--num_images", type=int, default=8,
                        help="Number of test images to translate")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (default: results/evaluation/translation_grid.png)")
    args = parser.parse_args()

    device = config.get_device()

    # Load generator
    G = Generator(
        conv_dim=config.G_CONV_DIM,
        c_dim=config.NUM_DOMAINS,
        num_resblocks=config.G_NUM_RESBLOCKS,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    G.load_state_dict(ckpt["G"])
    G.eval()

    # Get test images
    test_loader = get_celeba_loader(split="test", batch_size=args.num_images)
    imgs, labels = next(iter(test_loader))

    # Generate grid
    output = args.output or os.path.join(config.EVAL_DIR, "translation_grid.png")
    generate_translation_grid(G, imgs, labels, device, save_path=output)
    print("Done!")


if __name__ == "__main__":
    main()
