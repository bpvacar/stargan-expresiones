"""Training entry point for StarGAN."""
import argparse
import config
from training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train StarGAN")
    parser.add_argument("--resume", type=int, default=0,
                        help="Resume training from this iteration checkpoint")
    parser.add_argument("--iters", type=int, default=None,
                        help="Override total training iterations")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size")
    args = parser.parse_args()

    if args.iters is not None:
        config.NUM_ITERS = args.iters
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size

    trainer = Trainer(resume_iter=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
