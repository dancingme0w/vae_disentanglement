"""Shared Locatello CNN with a configurable product posterior."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Distribution

from .latents import CircularLatent, DiagonalGaussian, LatentBlock, MultinoulliLatent

FEATURE_DIM = 256
MANUSCRIPT_FEATURE_DIM = 128
LATENT_DIM = 10


@dataclass
class LatentSample:
    block: LatentBlock
    posterior: Distribution
    value: torch.Tensor


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    latents: tuple[LatentSample, ...]


class VAE(nn.Module):
    def __init__(self, blocks: Sequence[LatentBlock] | None = None, *, latent_dim: int = LATENT_DIM,
                 manuscript: bool = False):
        super().__init__()
        width = MANUSCRIPT_FEATURE_DIM if manuscript else FEATURE_DIM
        kernel_size, padding = (4, 1) if manuscript else (2, 0)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size, 2, padding), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size, 2, padding), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1024, width), nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            [DiagonalGaussian(width, latent_dim)] if blocks is None else blocks
        )
        if not self.blocks:
            raise ValueError("A VAE requires at least one latent block.")
        self.decoder = nn.Sequential(
            nn.Linear(sum(block.decoder_dim for block in self.blocks), width), nn.ReLU(),
            nn.Linear(width, 1024), nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
        )
        if not manuscript:
            self.encoder.apply(_initialize)
            self.decoder.apply(_initialize)
            if blocks is None:
                self.blocks.apply(_initialize)

    def encode(self, images: torch.Tensor) -> tuple[Distribution, ...]:
        features = self.encoder(images)
        return tuple(block(features) for block in self.blocks)

    def representation(self, images: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            block.representation(posterior)
            for block, posterior in zip(self.blocks, self.encode(images), strict=True)
        ], dim=1)

    def forward(self, images: torch.Tensor) -> ForwardOutput:
        latents = tuple(
            LatentSample(block, posterior, block.sample(posterior))
            for block, posterior in zip(self.blocks, self.encode(images), strict=True)
        )
        decoder_input = torch.cat([
            latent.block.decoder_features(latent.value) for latent in latents
        ], dim=1)
        return ForwardOutput(self.decoder(decoder_input), latents)


def _initialize(layer: nn.Module) -> None:
    if isinstance(layer, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


def build_vae(circles: Sequence[str] = (), *, multinoulli: Sequence[int] = (),
              latent_dim: int = LATENT_DIM) -> VAE:
    """Replace one scalar Gaussian unit per circle or categorical event."""
    if latent_dim < 1:
        raise ValueError("The latent dimension must be positive.")
    if not circles and not multinoulli:
        return VAE(latent_dim=latent_dim)
    gaussian_dim = latent_dim - len(circles) - len(multinoulli)
    if gaussian_dim < 0:
        raise ValueError(f"At most {latent_dim} Gaussian units can be replaced.")
    blocks: list[LatentBlock] = []
    if gaussian_dim:
        gaussian = DiagonalGaussian(FEATURE_DIM, gaussian_dim)
        gaussian.apply(_initialize)
        blocks.append(gaussian)
    blocks.extend(CircularLatent(FEATURE_DIM, family) for family in circles)
    blocks.extend(MultinoulliLatent(FEATURE_DIM, categories) for categories in multinoulli)
    return VAE(blocks)


def build_vae_from_config(config: dict) -> VAE:
    if config.get("architecture") == "ccvae_manuscript_rotated":
        gaussian_dim = 4 if config.get("ccvae_fixed_x_scale") else 5
        if (config.get("latent_dim") != gaussian_dim + 1 or tuple(config.get("circle") or ()) != ("von_mises",)
                or config.get("multinoulli")):
            raise ValueError(f"Expected {gaussian_dim} Gaussian coordinates and one von Mises circle.")
        blocks = (DiagonalGaussian(MANUSCRIPT_FEATURE_DIM, gaussian_dim),
                  CircularLatent(MANUSCRIPT_FEATURE_DIM, "von_mises"))
        return VAE(blocks, manuscript=True)
    if config.get("architecture") == "ccvae_manuscript":
        if config.get("latent_dim") != 5 or config.get("circle") or config.get("multinoulli"):
            raise ValueError("The manuscript CCVAE uses five Gaussian coordinates.")
        return VAE(latent_dim=5, manuscript=True)
    return build_vae(config.get("circle") or (), multinoulli=config.get("multinoulli") or (),
                     latent_dim=config.get("latent_dim", LATENT_DIM))
