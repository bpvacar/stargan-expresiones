"""Loss functions for StarGAN training."""
import torch
import torch.nn.functional as F


def gradient_penalty(discriminator, real, fake, device):
    """Compute WGAN gradient penalty (always in float32 for numerical stability)."""
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    # GP must run in float32 even under AMP
    real_f32 = real.float()
    fake_f32 = fake.float()
    interpolated = (alpha * real_f32 + (1 - alpha) * fake_f32).requires_grad_(True)

    with torch.amp.autocast("cuda", enabled=False):
        out_src, _ = discriminator(interpolated)

    grad = torch.autograd.grad(
        outputs=out_src,
        inputs=interpolated,
        grad_outputs=torch.ones_like(out_src),
        create_graph=True,
        retain_graph=True,
    )[0]

    grad = grad.view(batch_size, -1)
    gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
    return gp


def d_loss_fn(discriminator, real, fake, real_labels, lambda_cls, lambda_gp, device):
    """
    Discriminator loss: WGAN adversarial + gradient penalty + real classification.

    Returns:
        loss_dict with keys: d_loss, d_adv, d_cls, d_gp
    """
    # Adversarial (WGAN)
    out_src_real, out_cls_real = discriminator(real)
    out_src_fake, _ = discriminator(fake.detach())
    d_adv = -out_src_real.mean() + out_src_fake.mean()

    # Classification on real images
    d_cls = F.binary_cross_entropy_with_logits(out_cls_real, real_labels)

    # Gradient penalty (runs in float32 internally)
    d_gp = gradient_penalty(discriminator, real, fake.detach(), device)

    d_loss = d_adv + lambda_cls * d_cls + lambda_gp * d_gp

    return {
        "d_loss": d_loss,
        "d_adv": d_adv.item(),
        "d_cls": d_cls.item(),
        "d_gp": d_gp.item(),
    }


def g_loss_fn(discriminator, fake, target_labels, real, reconstructed, lambda_cls, lambda_rec):
    """
    Generator loss: WGAN adversarial + fake classification + L1 reconstruction.

    Returns:
        loss_dict with keys: g_loss, g_adv, g_cls, g_rec
    """
    out_src_fake, out_cls_fake = discriminator(fake)

    # Adversarial (WGAN - generator wants to maximize D(fake))
    g_adv = -out_src_fake.mean()

    # Classification on fake images
    g_cls = F.binary_cross_entropy_with_logits(out_cls_fake, target_labels)

    # Reconstruction
    g_rec = F.l1_loss(reconstructed, real)

    g_loss = g_adv + lambda_cls * g_cls + lambda_rec * g_rec

    return {
        "g_loss": g_loss,
        "g_adv": g_adv.item(),
        "g_cls": g_cls.item(),
        "g_rec": g_rec.item(),
    }
