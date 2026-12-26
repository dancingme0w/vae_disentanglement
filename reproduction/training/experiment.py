"""Synthetic renderers and objectives used by the two Gaussian experiments."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .losses import total_correlation

MANUSCRIPT_RENDERER = {"radius": 10.0, "log_radius_sd": 0.2, "center": 32.0, "position_sd": 6.4}
ANGLE_LIMIT = math.pi / 4
LATENT_UNITS = 5


class AxisAlignedEllipses:
    def __init__(self, *, radius=9.0, log_radius_sd=0.2, center=31.5, position_sd=6.0):
        y, x = np.meshgrid(np.arange(64, dtype=np.float32), np.arange(64, dtype=np.float32), indexing="ij")
        self.y = torch.from_numpy(y)
        self.x = torch.from_numpy(x)
        self.radius = radius
        self.log_radius_sd = log_radius_sd
        self.center = center
        self.position_sd = position_sd

    def local_geometry(self, factors):
        yscale, xscale, ypos, xpos = factors[:, :4, None, None].unbind(dim=1)
        radius_y = self.radius * (self.log_radius_sd * yscale).exp()
        radius_x = self.radius * (self.log_radius_sd * xscale).exp()
        center_y = self.center + self.position_sd * ypos
        center_x = self.center + self.position_sd * xpos
        return self.y - center_y, self.x - center_x, radius_y, radius_x

    def draw(self, rng, count):
        factors = torch.from_numpy(rng.standard_normal((count, 4), dtype=np.float32))
        dy, dx, ry, rx = self.local_geometry(factors)
        distance = (dy / ry).square() + (dx / rx).square()
        return (distance <= 1).float().unsqueeze(1), factors

    def sample(self, rng, count):
        images, factors = self.draw(rng, count)
        return images, factors[:, 0]


def manuscript_objective(images, output, target, alpha, beta, gamma, *, measure_tc=False):
    latent, = output.latents
    posterior, z = latent.posterior, latent.value
    reconstruction = F.binary_cross_entropy_with_logits(output.logits, images, reduction="sum") / len(images)
    terms = {"reconstruction_nll": reconstruction}
    loss = reconstruction
    if alpha or measure_tc:
        supervised = F.gaussian_nll_loss(posterior.loc[:, 0], target, posterior.variance[:, 0], full=True)
        terms["conditional_nll"] = supervised
        if alpha:
            loss = loss + alpha * supervised
    if beta or measure_tc:
        kl = (posterior.log_prob(z) - latent.block.prior(posterior).log_prob(z)).sum(dim=1).mean()
        terms["kl"] = kl
        if beta:
            loss = loss + beta * kl
    if gamma or measure_tc:
        tc = total_correlation(output.latents) + (LATENT_UNITS - 1) * math.log(len(images))
        terms["tc"] = tc
        if gamma:
            loss = loss + gamma * tc
    terms["loss"] = loss
    return terms


def orthogonal_fit(codes, targets):
    center = codes.mean(0)
    target = (targets - targets.mean(0)) / targets.std(0)
    left, _, right = np.linalg.svd((codes - center).T @ target, full_matrices=True)
    fitted = left[:, :targets.shape[1]] @ right
    return center, np.column_stack((fitted, left[:, targets.shape[1]:]))


class RotatedEllipses(AxisAlignedEllipses):
    def __init__(self, *, renderer=MANUSCRIPT_RENDERER, angle_limit=ANGLE_LIMIT, fixed_x_scale=False):
        super().__init__(**renderer)
        self.angle_limit = angle_limit
        self.fixed_x_scale = fixed_x_scale

    def draw_factors(self, rng, count):
        axes = rng.standard_normal((count, 4), dtype=np.float32)
        if self.fixed_x_scale:
            axes[:, 1] = 0
        angles = rng.random((count, 1), dtype=np.float32) * self.angle_limit
        return torch.from_numpy(np.concatenate((axes, angles), axis=1))

    def render(self, factors):
        dy, dx, ry, rx = self.local_geometry(factors)
        angle = factors[:, 4, None, None]
        sine, cosine = angle.sin(), angle.cos()
        local_y = cosine * dy - sine * dx
        local_x = sine * dy + cosine * dx
        distance = (local_y / ry).square() + (local_x / rx).square()
        return (distance <= 1).float().unsqueeze(1)

    def draw(self, rng, count):
        factors = self.draw_factors(rng, count)
        return self.render(factors), factors

    def sample(self, rng, count):
        images, factors = self.draw(rng, count)
        return images, factors[:, 0]


def rotation_objective(images, output, target, *, alpha, beta, gamma, measure_tc=False):
    gaussian, *circles = output.latents
    reconstruction = F.binary_cross_entropy_with_logits(output.logits, images, reduction="sum") / len(images)
    latent = gaussian.posterior
    loss = reconstruction
    terms = {"reconstruction_nll": reconstruction}
    if beta or measure_tc:
        kl_gaussian = (latent.log_prob(gaussian.value) - gaussian.block.prior(latent).log_prob(gaussian.value)).sum(1).mean()
        kl = kl_gaussian
        if circles:
            circle, = circles
            kl_circle = circle.block.kl_to_prior(circle.posterior, circle.value).mean()
            kl = kl_gaussian + kl_circle
            terms["kl_circle"] = kl_circle
        terms.update(kl=kl, kl_gaussian=kl_gaussian)
        if beta:
            loss = loss + beta * kl
    if alpha or measure_tc:
        label = F.gaussian_nll_loss(latent.loc[:, 0], target, latent.variance[:, 0], full=True)
        terms["conditional_nll"] = label
        if alpha:
            loss = loss + alpha * label
    if gamma or measure_tc:
        tc = total_correlation(output.latents, normalized=True)
        terms["tc"] = tc
        if gamma:
            loss = loss + gamma * tc
    terms["loss"] = loss
    return terms
