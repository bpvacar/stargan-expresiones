"""Evaluation entry point: compute FID and generate visualizations."""
import argparse
import os
import torch

import config
from models import Generator
from data import get_celeba_loader
from evaluation.metrics import compute_fid_from_loader
from evaluation.visualize import plot_training_curves, generate_reconstruction_triplets


def load_generator(checkpoint_path, device):
    """Load generator from checkpoint."""
    G = Generator(
        conv_dim=config.G_CONV_DIM,
        c_dim=config.NUM_DOMAINS,
        num_resblocks=config.G_NUM_RESBLOCKS,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "G_ema" in ckpt:
        G.load_state_dict(ckpt["G_ema"])
        print("Loaded EMA generator weights.")
    else:
        G.load_state_dict(ckpt["G"])
        print("No EMA weights found, loaded standard generator weights.")
    G.eval()
    return G, ckpt.get("history")


def main():
    parser = argparse.ArgumentParser(description="Evaluate StarGAN")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint file")
    parser.add_argument("--fid", action="store_true",
                        help="Compute FID score")
    parser.add_argument("--fid_samples", type=int, default=config.FID_NUM_SAMPLES,
                        help="Number of samples for FID computation")
    parser.add_argument("--curves", action="store_true",
                        help="Plot training curves")
    parser.add_argument("--reconstruct", action="store_true",
                        help="Generate reconstruction triplets")
    parser.add_argument("--all", action="store_true",
                        help="Run all evaluations")
    args = parser.parse_args()

    device = config.get_device()
    G, history = load_generator(args.checkpoint, device)
    os.makedirs(config.EVAL_DIR, exist_ok=True)

    if args.all or args.fid:
        print("\n--- Computing FID ---")
        test_loader = get_celeba_loader(split="test", batch_size=32)
        fid = compute_fid_from_loader(G, test_loader, args.fid_samples, device)
        print(f"FID Score: {fid:.2f}")
        # Save result
        with open(os.path.join(config.EVAL_DIR, "fid_score.txt"), "w") as f:
            f.write(f"FID: {fid:.2f}\n")
            f.write(f"Samples: {args.fid_samples}\n")

    if args.all or args.curves:
        if history:
            print("\n--- Plotting training curves ---")
            plot_training_curves(
                history,
                save_path=os.path.join(config.EVAL_DIR, "training_curves.png"),
            )
        else:
            print("No training history in checkpoint, skipping curves.")

    if args.all or args.reconstruct:
        print("\n--- Generating reconstruction triplets ---")
        test_loader = get_celeba_loader(split="test", batch_size=8)
        imgs, labels = next(iter(test_loader))
        generate_reconstruction_triplets(
            G, imgs, labels, device,
            save_path=os.path.join(config.EVAL_DIR, "reconstructions.png"),
        )

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
