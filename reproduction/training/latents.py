"""Posterior heads and distributions for factorized product latents."""

from abc import ABC, abstractmethod
import math

import torch
from torch import nn
from torch.distributions import Distribution, Gumbel, Normal, OneHotCategorical, kl_divergence
from torch.nn import functional as F

from .circular import PowerSphericalCircle, UniformCircle, VonMisesCircle

CIRCLE_FAMILIES = {"power_spherical": PowerSphericalCircle, "von_mises": VonMisesCircle}
_INITIAL_KAPPA = {"power_spherical": 0.25, "von_mises": 0.4}


class LatentBlock(nn.Module, ABC):
    """One independent block family with a prior and a decoder embedding.

    Return a posterior batched over inputs, with any dependent coordinates
    packed into its event shape. A vector-valued event contributes one
    log_prob to TC. Extra independent batch axes contribute one each.
    """

    decoder_dim: int

    @abstractmethod
    def forward(self, features: torch.Tensor) -> Distribution:
        """Build the posterior from shared image features."""

    @abstractmethod
    def prior(self, posterior: Distribution) -> Distribution:
        """Build the matching prior on the posterior's device and dtype."""

    def sample(self, posterior: Distribution) -> torch.Tensor:
        return posterior.rsample()

    def decoder_features(self, sample: torch.Tensor) -> torch.Tensor:
        return sample.flatten(start_dim=1) if sample.ndim > 1 else sample[:, None]

    def representation(self, posterior: Distribution) -> torch.Tensor:
        return self.decoder_features(posterior.mean)

    def kl_to_prior(self, posterior: Distribution, sample: torch.Tensor) -> torch.Tensor:
        """Return KL with a leading batch axis. A family can override the estimator."""
        return kl_divergence(posterior, self.prior(posterior))

    def pairwise_log_prob(self, posterior: Distribution, sample: torch.Tensor) -> torch.Tensor:
        """Return [sample index, posterior index, independent latent unit]."""
        batch_size = sample.shape[0]
        return posterior.log_prob(sample.unsqueeze(1)).reshape(batch_size, batch_size, -1)


class DiagonalGaussian(LatentBlock):
    """Independent scalar Gaussian coordinates, the units of baseline TC."""

    def __init__(self, feature_dim: int, latent_dim: int):
        super().__init__()
        self.decoder_dim = latent_dim
        self.mean = nn.Linear(feature_dim, latent_dim)
        self.log_variance = nn.Linear(feature_dim, latent_dim)

    def forward(self, features: torch.Tensor) -> Normal:
        return Normal(
            self.mean(features), (0.5 * self.log_variance(features)).exp(),
            validate_args=False,
        )

    def prior(self, posterior: Normal) -> Normal:
        return Normal(torch.zeros_like(posterior.loc), torch.ones_like(posterior.scale),
                      validate_args=False)


class CircularLatent(LatentBlock):
    """One independent S¹ block with a two-coordinate unit-vector embedding."""

    decoder_dim = 2

    def __init__(self, feature_dim: int, family: str):
        super().__init__()
        if family not in CIRCLE_FAMILIES:
            raise ValueError(f"Unknown circular family {family!r}.")
        self.family = family
        self.loc = nn.Linear(feature_dim, 1)
        self.raw_concentration = nn.Linear(feature_dim, 1)
        nn.init.xavier_uniform_(self.loc.weight)
        nn.init.zeros_(self.loc.bias)
        nn.init.zeros_(self.raw_concentration.weight)
        nn.init.constant_(self.raw_concentration.bias, math.log(math.expm1(_INITIAL_KAPPA[family])))

    def forward(self, features: torch.Tensor) -> PowerSphericalCircle | VonMisesCircle:
        loc = self.loc(features).squeeze(-1)
        concentration = F.softplus(self.raw_concentration(features).squeeze(-1))
        return CIRCLE_FAMILIES[self.family](loc, concentration, validate_args=False)

    def prior(self, posterior: PowerSphericalCircle | VonMisesCircle) -> UniformCircle:
        return UniformCircle(posterior.loc, validate_args=False)

    def representation(self, posterior: PowerSphericalCircle | VonMisesCircle) -> torch.Tensor:
        return posterior.mean_direction


class MultinoulliLatent(LatentBlock):
    """One categorical event with a hard one-hot decoder embedding."""

    def __init__(self, feature_dim: int, categories: int, temperature: float = 1.0):
        super().__init__()
        if categories < 2:
            raise ValueError("A Multinoulli block requires at least two categories.")
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError("Gumbel-Softmax temperature must be positive and finite.")
        self.decoder_dim = categories
        self.temperature = temperature
        self.logits = nn.Linear(feature_dim, categories)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, features: torch.Tensor) -> OneHotCategorical:
        return OneHotCategorical(logits=self.logits(features), validate_args=False)

    def prior(self, posterior: OneHotCategorical) -> OneHotCategorical:
        return OneHotCategorical(logits=torch.zeros_like(posterior.logits), validate_args=False)

    def sample(self, posterior: OneHotCategorical) -> torch.Tensor:
        logits = posterior.logits
        gumbel = Gumbel(torch.zeros_like(logits), torch.ones_like(logits), validate_args=False)
        scores = logits + gumbel.sample()
        hard = F.one_hot(scores.argmax(dim=-1), self.decoder_dim).to(logits.dtype)
        relaxed = F.softmax((scores - scores.amax(dim=-1, keepdim=True)) / self.temperature, dim=-1)
        return hard + (relaxed - relaxed.detach())

    def representation(self, posterior: OneHotCategorical) -> torch.Tensor:
        return posterior.mode

    def pairwise_log_prob(self, posterior: OneHotCategorical, sample: torch.Tensor) -> torch.Tensor:
        # A hard sample selects one log mass. The linear extension carries the ST gradient.
        return (sample @ posterior.logits.T).unsqueeze(-1)
