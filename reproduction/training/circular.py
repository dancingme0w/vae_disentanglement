"""Distributions over one unit-circle event, with densities in radians."""

import math

import numpy as np
import torch
from torch.autograd.function import once_differentiable
from torch.distributions import Beta, Distribution, VonMises, constraints, kl_divergence, register_kl
from torch.distributions.utils import broadcast_all


class _UnitCircle(constraints.Constraint):
    event_dim = 1

    def check(self, value):
        tolerance = 8 * torch.finfo(value.dtype).eps if value.is_floating_point() else 0
        return (value.square().sum(-1) - 1).abs() <= tolerance


_CIRCLE = _UnitCircle()
_EVENT = torch.Size((2,))


def unit_direction(angle):
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


class UniformCircle(Distribution):
    arg_constraints = {}
    support = _CIRCLE
    has_rsample = True

    def __init__(self, reference: torch.Tensor, validate_args=None):
        self._reference = reference
        super().__init__(reference.shape, _EVENT, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        instance = self._get_checked_instance(UniformCircle, _instance)
        UniformCircle.__init__(
            instance, self._reference.expand(batch_shape), validate_args=self._validate_args
        )
        return instance

    @property
    def mean(self):
        return self._reference.new_zeros(self.batch_shape + self.event_shape)

    def rsample(self, sample_shape=torch.Size()):
        angle = torch.rand(sample_shape + self.batch_shape, device=self._reference.device,
                           dtype=self._reference.dtype)
        return unit_direction((2 * math.pi) * angle - math.pi)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        shape = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        return self._reference.new_full(shape, -math.log(2 * math.pi))


class _CircularPosterior(Distribution):
    arg_constraints = {"loc": constraints.real, "concentration": constraints.nonnegative}
    support = _CIRCLE
    has_rsample = True

    def __init__(self, loc, concentration, validate_args=None):
        self.loc, self.concentration = broadcast_all(loc, concentration)
        super().__init__(self.loc.shape, _EVENT, validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        cls = type(self)
        instance = self._get_checked_instance(cls, _instance)
        cls.__init__(instance, self.loc.expand(batch_shape), self.concentration.expand(batch_shape),
                     validate_args=self._validate_args)
        return instance

    @property
    def mean_direction(self):
        return unit_direction(self.loc)


def _power_beta(kappa):
    return Beta(kappa + 0.5, torch.full_like(kappa, 0.5), validate_args=False)


class PowerSphericalCircle(_CircularPosterior):
    """De Cao and Aziz (2020), Algorithm 1 specialized to S¹."""

    @property
    def mean(self):
        return (self.concentration / (self.concentration + 1))[..., None] * self.mean_direction

    def rsample(self, sample_shape=torch.Size()):
        u = _power_beta(self.concentration).rsample(sample_shape)
        sign = 2 * (torch.rand_like(u) >= 0.5).to(u) - 1
        axial = 2 * u - 1
        tangent = 2 * sign * u.sqrt() * (1 - u).sqrt()
        cosine, sine = self.mean_direction.unbind(-1)
        return torch.stack((axial * cosine - tangent * sine, axial * sine + tangent * cosine), -1)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        kappa = self.concentration
        # ||z + μ||²/4 = (1 + μ·z)/2, avoiding cancellation near the antipode.
        radial = (value + self.mean_direction).square().sum(-1) / 4
        concentration_plus_one = kappa + 1
        log_normalizer = math.log(2) + 0.5 * math.log(math.pi)
        log_normalizer = log_normalizer + (kappa + 0.5).lgamma() - concentration_plus_one.lgamma()
        # Zero-density mixture components must not backpropagate through log(0).
        # Keep their exact forward value and use zero kernel gradient at this boundary.
        antipode = radial == 0
        safe_radial = radial.masked_fill(antipode, 1)
        log_kernel = torch.xlogy(kappa, safe_radial).masked_fill(antipode & (kappa > 0), -torch.inf)
        return log_kernel - log_normalizer


def legendre_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return torch.from_numpy((nodes + 1) / 2), torch.from_numpy(weights / 2)


_QUADRATURE = legendre_rule(32)


def _von_mises_resultant(kappa):
    return torch.special.i1e(kappa) / torch.special.i0e(kappa)


def von_mises_pathwise(psi, kappa, nodes, weights):
    """Evaluate -∂κ F(ψ; κ) / p(ψ; κ) by quadrature on the centered von Mises."""
    radius = psi.abs()
    resultant = _von_mises_resultant(kappa)
    # On [0, π] the two complementary integrals sum to zero.
    use_left = radius <= resultant.acos()
    width = torch.where(use_left, radius, torch.pi - radius)
    start = torch.where(use_left, 0., radius)
    theta = start[..., None] + width[..., None] * nodes
    cos_theta = theta.cos()
    relative_density = (kappa[..., None] * (cos_theta - radius.cos()[..., None])).exp()
    integral = ((resultant[..., None] - cos_theta) * relative_density * weights).sum(-1)
    sign = torch.where(use_left, psi.sign(), -psi.sign())
    return sign * width * integral


class _VonMisesOffset(torch.autograd.Function):
    """PyTorch rejection sampler with the implicit backward of Figurnov et al."""

    @staticmethod
    def forward(ctx, kappa):
        if not kappa.numel() or bool((kappa == 0).all()):
            angle = torch.rand_like(kappa) * (2 * torch.pi) - torch.pi
        else:
            has_zero = bool((kappa == 0).any())
            safe = torch.where(kappa == 0, 1., kappa) if has_zero else kappa
            angle = VonMises(torch.zeros_like(safe), safe, validate_args=False).sample()
            if has_zero:
                uniform = torch.rand_like(kappa) * (2 * torch.pi) - torch.pi
                angle = torch.where(kappa == 0, uniform, angle)
        ctx.save_for_backward(angle, kappa)
        return angle

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        sample, kappa = ctx.saved_tensors
        return gradient * von_mises_pathwise(sample, kappa, *_QUADRATURE)


def _cpu_double(value):
    return value.cpu().double()


def _return_to(value, reference):
    # Cast before transfer. Metal cannot materialize a float64 intermediate.
    return value.to(reference.dtype).to(reference.device)


class VonMisesCircle(_CircularPosterior):
    """Von Mises with a differentiable centered draw and an S¹ event."""

    @property
    def mean(self):
        resultant = _return_to(_von_mises_resultant(_cpu_double(self.concentration)), self.loc)
        return resultant[..., None] * self.mean_direction

    def rsample(self, sample_shape=torch.Size()):
        kappa = self.concentration.expand(sample_shape + self.batch_shape)
        offset = _return_to(_VonMisesOffset.apply(_cpu_double(kappa)), kappa)
        return unit_direction(self.loc + offset)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        kappa = self.concentration
        log_i0_scaled = _return_to(torch.special.i0e(_cpu_double(kappa)).log(), kappa)
        cos_minus_one = -0.5 * (value - self.mean_direction).square().sum(-1)
        return kappa * cos_minus_one - (math.log(2 * math.pi) + log_i0_scaled)


@register_kl(PowerSphericalCircle, UniformCircle)
def _kl_power_uniform(posterior, prior):
    kappa = posterior.concentration
    return kl_divergence(_power_beta(kappa), _power_beta(torch.zeros_like(prior._reference)))


@register_kl(VonMisesCircle, UniformCircle)
def _kl_von_mises_uniform(posterior, prior):
    kappa = _cpu_double(posterior.concentration)
    kl = kappa * (_von_mises_resultant(kappa) - 1) - torch.special.i0e(kappa).log()
    return _return_to(kl, posterior.concentration).expand(
        torch.broadcast_shapes(posterior.batch_shape, prior.batch_shape)
    )
