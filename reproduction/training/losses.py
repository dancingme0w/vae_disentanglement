"""Bernoulli reconstruction and the Locatello et al. baseline objectives."""

import math
import torch
from torch.nn import functional as F

from .latents import DiagonalGaussian
from .model import ForwardOutput, LatentSample


def total_correlation(latents: tuple[LatentSample, ...], *, normalized=False) -> torch.Tensor:
    """Estimate TC with equal-weight minibatch posteriors and optional normalization."""
    log_density = torch.cat([
        latent.block.pairwise_log_prob(latent.posterior, latent.value)
        for latent in latents
    ], dim=-1)
    log_joint = log_density.sum(dim=-1).logsumexp(dim=1)
    log_product = log_density.logsumexp(dim=1).sum(dim=-1)
    tc = (log_joint - log_product).mean()
    return tc + (log_density.shape[-1] - 1) * math.log(log_density.shape[1]) if normalized else tc


def dip_vae_i_penalty(
    means: torch.Tensor, lambda_off: float, lambda_diag: float,
) -> torch.Tensor:
    """Match the minibatch covariance of encoder means to the identity."""
    centered = means - means.mean(dim=0)
    covariance = centered.T @ centered / means.shape[0]
    diagonal = covariance.diagonal()
    off_diagonal = covariance - torch.diag_embed(diagonal)
    return (
        lambda_off * off_diagonal.square().sum()
        + lambda_diag * (diagonal - 1).square().sum()
    )


def objective(
    images: torch.Tensor, output: ForwardOutput, beta: float,
    *, dip_weights: tuple[float, float] | None = None,
) -> dict[str, torch.Tensor]:
    reconstruction = F.binary_cross_entropy_with_logits(
        output.logits, images, reduction="sum"
    ) / images.shape[0]
    kl = sum(
        latent.block.kl_to_prior(latent.posterior, latent.value)
        .reshape(images.shape[0], -1).sum(dim=1).mean()
        for latent in output.latents
    )
    loss = reconstruction + kl
    terms = {"loss": loss, "reconstruction_nll": reconstruction, "kl": kl}
    if dip_weights is not None:
        if beta != 1.0 or len(output.latents) != 1 or not isinstance(
            output.latents[0].block, DiagonalGaussian
        ):
            raise ValueError("The DIP-VAE-I baseline requires a single diagonal Gaussian block and beta=1.")
        penalty = dip_vae_i_penalty(output.latents[0].posterior.mean, *dip_weights)
        terms.update(loss=loss + penalty, dip_penalty=penalty)
    elif beta != 1.0:
        tc = total_correlation(output.latents)
        terms.update(loss=loss + (beta - 1.0) * tc, tc_without_constant=tc)
    return terms
