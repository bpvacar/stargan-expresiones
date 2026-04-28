"""StarGAN training loop with AMP (Automatic Mixed Precision)."""
import copy
import os
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from tqdm import tqdm
from torchvision.utils import save_image

import config
from models import Generator, Discriminator
from data import get_celeba_loader
from .losses import d_loss_fn, g_loss_fn


class Trainer:
    def __init__(self, resume_iter=0):
        self.device = config.get_device()
        print(f"Using device: {self.device}")

        # Enable cudnn benchmark for fixed input sizes
        if self.device.type == "cuda":
            cudnn.benchmark = True
            print("cuDNN benchmark enabled")

        # AMP: only on CUDA
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        if self.use_amp:
            print("AMP (mixed precision) enabled")

        # Build models
        self.G = Generator(
            conv_dim=config.G_CONV_DIM,
            c_dim=config.NUM_DOMAINS,
            num_resblocks=config.G_NUM_RESBLOCKS,
        ).to(self.device)
        self.D = Discriminator(
            image_size=config.IMAGE_SIZE,
            conv_dim=config.D_CONV_DIM,
            c_dim=config.NUM_DOMAINS,
        ).to(self.device)

        # EMA generator
        self.G_ema = copy.deepcopy(self.G)
        self.G_ema.eval()
        self.ema_decay = 0.999

        # Optimizers
        self.g_optimizer = torch.optim.Adam(
            self.G.parameters(), config.LR, (config.BETA1, config.BETA2)
        )
        self.d_optimizer = torch.optim.Adam(
            self.D.parameters(), config.LR, (config.BETA1, config.BETA2)
        )

        # Data
        self.loader = get_celeba_loader(split="train")
        self.data_iter = iter(self.loader)

        # Fixed inputs for sample generation
        self._init_fixed_inputs()

        # Loss history
        self.history = {"d_loss": [], "g_loss": [], "d_adv": [], "d_cls": [],
                        "d_gp": [], "g_adv": [], "g_cls": [], "g_rec": []}

        # Resume from checkpoint
        self.start_iter = 0
        if resume_iter > 0:
            self._load_checkpoint(resume_iter)
            self.start_iter = resume_iter

        self._print_model_info()

    def _init_fixed_inputs(self):
        """Get fixed batch for consistent sample visualization."""
        imgs, labels = next(iter(self.loader))
        self.fixed_imgs = imgs[:min(8, config.BATCH_SIZE)].to(self.device)
        self.fixed_labels = labels[:min(8, config.BATCH_SIZE)].to(self.device)

    def _print_model_info(self):
        g_params = sum(p.numel() for p in self.G.parameters())
        d_params = sum(p.numel() for p in self.D.parameters())
        print(f"Generator params:     {g_params:,}")
        print(f"Discriminator params: {d_params:,}")
        print(f"EMA enabled:          decay={self.ema_decay}")

    def _update_ema(self):
        """Update exponential moving average of generator weights."""
        for p_ema, p in zip(self.G_ema.parameters(), self.G.parameters()):
            p_ema.data.mul_(self.ema_decay).add_(p.data, alpha=1 - self.ema_decay)

    def _get_batch(self):
        """Get next batch, cycling the dataloader."""
        try:
            imgs, labels = next(self.data_iter)
        except StopIteration:
            self.data_iter = iter(self.loader)
            imgs, labels = next(self.data_iter)
        return imgs.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)

    def _generate_target_labels(self, orig_labels):
        """Randomly flip each attribute with 50% probability."""
        target = orig_labels.clone()
        rand = torch.rand_like(target)
        target[rand < 0.5] = 1.0 - target[rand < 0.5]
        return target

    def _update_lr(self, iteration):
        """Linear LR decay from NUM_ITERS_DECAY to NUM_ITERS."""
        if iteration > config.NUM_ITERS_DECAY:
            decay_iters = config.NUM_ITERS - config.NUM_ITERS_DECAY
            decay_step = iteration - config.NUM_ITERS_DECAY
            new_lr = config.LR * (1 - decay_step / decay_iters)
            new_lr = max(new_lr, 0.0)
            for param_group in self.g_optimizer.param_groups:
                param_group["lr"] = new_lr
            for param_group in self.d_optimizer.param_groups:
                param_group["lr"] = new_lr

    def _save_checkpoint(self, iteration):
        """Save model checkpoint."""
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_{iteration}.pt")
        torch.save({
            "iteration": iteration,
            "G": self.G.state_dict(),
            "G_ema": self.G_ema.state_dict(),
            "D": self.D.state_dict(),
            "g_optimizer": self.g_optimizer.state_dict(),
            "d_optimizer": self.d_optimizer.state_dict(),
            "history": self.history,
        }, path)
        print(f"Saved checkpoint: {path}")

    def _load_checkpoint(self, iteration):
        """Load model checkpoint."""
        path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_{iteration}.pt")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.G.load_state_dict(ckpt["G"])
        self.D.load_state_dict(ckpt["D"])
        self.g_optimizer.load_state_dict(ckpt["g_optimizer"])
        self.d_optimizer.load_state_dict(ckpt["d_optimizer"])
        if "G_ema" in ckpt:
            self.G_ema.load_state_dict(ckpt["G_ema"])
        else:
            self.G_ema = copy.deepcopy(self.G)
            self.G_ema.eval()
        if "history" in ckpt:
            self.history = ckpt["history"]
        print(f"Loaded checkpoint: {path}")

    @torch.no_grad()
    def _save_samples(self, iteration):
        """Generate and save sample translation grid using EMA generator."""
        os.makedirs(config.SAMPLE_DIR, exist_ok=True)

        imgs = self.fixed_imgs
        result = [imgs]  # first column: original

        # For each attribute, toggle it
        for i in range(config.NUM_DOMAINS):
            target = self.fixed_labels.clone()
            target[:, i] = 1.0 - target[:, i]  # flip attribute i
            translated = self.G_ema(imgs, target)
            result.append(translated)

        # Concatenate: (num_attrs+1) * batch_size images
        result = torch.cat(result, dim=0)
        path = os.path.join(config.SAMPLE_DIR, f"samples_{iteration}.png")
        save_image(
            result, path,
            nrow=len(self.fixed_imgs),
            normalize=True,
            value_range=(-1, 1),
            padding=2,
        )

    def train(self):
        """Main training loop."""
        print(f"\nStarting training from iteration {self.start_iter}...")
        print(f"Total iterations: {config.NUM_ITERS}")
        print(f"Batch size: {config.BATCH_SIZE}, n_critic: {config.N_CRITIC}")
        print(f"LR decay starts at iteration {config.NUM_ITERS_DECAY}")
        print(f"Mixed precision: {self.use_amp}\n")

        self.G.train()
        self.D.train()
        start_time = time.time()

        pbar = tqdm(range(self.start_iter, config.NUM_ITERS), desc="Training")
        for i in pbar:
            # ---- Train Discriminator ----
            real_imgs, real_labels = self._get_batch()
            target_labels = self._generate_target_labels(real_labels)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                fake_imgs = self.G(real_imgs, target_labels)

            # D loss: GP runs in float32 internally, rest under AMP
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                d_losses = d_loss_fn(
                    self.D, real_imgs, fake_imgs,
                    real_labels, config.LAMBDA_CLS, config.LAMBDA_GP, self.device,
                )

            self.d_optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(d_losses["d_loss"]).backward()
            self.scaler.step(self.d_optimizer)
            self.scaler.update()

            # Record D losses
            for k in ["d_adv", "d_cls", "d_gp"]:
                self.history[k].append(d_losses[k])
            self.history["d_loss"].append(d_losses["d_loss"].item())

            # ---- Train Generator every n_critic steps ----
            if (i + 1) % config.N_CRITIC == 0:
                target_labels = self._generate_target_labels(real_labels)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    fake_imgs = self.G(real_imgs, target_labels)
                    reconstructed = self.G(fake_imgs, real_labels)
                    g_losses = g_loss_fn(
                        self.D, fake_imgs, target_labels,
                        real_imgs, reconstructed,
                        config.LAMBDA_CLS, config.LAMBDA_REC,
                    )

                self.g_optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(g_losses["g_loss"]).backward()
                self.scaler.unscale_(self.g_optimizer)
                torch.nn.utils.clip_grad_norm_(self.G.parameters(), max_norm=1.0)
                self.scaler.step(self.g_optimizer)
                self.scaler.update()

                # Update EMA generator
                self._update_ema()

                # Record G losses
                for k in ["g_adv", "g_cls", "g_rec"]:
                    self.history[k].append(g_losses[k])
                self.history["g_loss"].append(g_losses["g_loss"].item())

            # Update LR
            self._update_lr(i)

            # Logging
            if (i + 1) % config.LOG_INTERVAL == 0:
                elapsed = time.time() - start_time
                pbar.set_postfix({
                    "D": f"{self.history['d_loss'][-1]:.3f}",
                    "G": f"{self.history['g_loss'][-1]:.3f}" if self.history["g_loss"] else "N/A",
                    "time": f"{elapsed/60:.1f}m",
                })

            # Save samples
            if (i + 1) % config.SAMPLE_INTERVAL == 0:
                self._save_samples(i + 1)

            # Save checkpoint
            if (i + 1) % config.CHECKPOINT_INTERVAL == 0:
                self._save_checkpoint(i + 1)

        # Final save
        self._save_checkpoint(config.NUM_ITERS)
        self._save_samples(config.NUM_ITERS)
        print(f"\nTraining complete! Total time: {(time.time()-start_time)/3600:.2f} hours")
