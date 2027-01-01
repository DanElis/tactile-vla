"""Training variants for M–R. The frozen A–E/Solo implementation stays unchanged."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ...losses import log_normal
from ..model import Forecaster
from ..protocol import HORIZON, require
from ..scores import lowrank_nll
from . import hl

DIM = HORIZON * 6
RANK = 16
FLOOR = .01
KMEANS_STEPS = 50
WIDTH_END = 45


def kmeans(target, k, seed):
    """K-means++ on training trajectories in solo z units, then Lloyd updates."""
    flat = target.detach().double().cpu().flatten(1)
    rng = torch.Generator().manual_seed(seed)
    centers = [flat[torch.randint(len(flat), (), generator=rng)]]
    closest = (flat - centers[0]).square().sum(1)
    for _ in range(1, k):
        if closest.sum() == 0:  # Fewer distinct trajectories than centers.
            centers.append(centers[0])
            continue
        new = flat[torch.multinomial(closest, 1, generator=rng).item()]
        centers.append(new)
        closest = torch.minimum(closest, (flat - new).square().sum(1))
    centers = torch.stack(centers)
    previous = None
    for _ in range(KMEANS_STEPS):
        ids = (flat[:, None] - centers).square().sum(2).argmin(1)
        if previous is not None and torch.equal(previous, ids):
            break
        hot = F.one_hot(ids, k).double().T
        count = hot.sum(1, keepdim=True)
        centers = torch.where(count > 0, (hot @ flat) / count.clamp_min(1), centers)
        previous = ids
    return centers.reshape(k, *target.shape[1:]).to(target)


@torch.no_grad()
def initialize_means(model, centers):
    # Only the location rows are replaced. Priors and widths keep the solo initialization.
    weight, bias = model.head.weight, model.head.bias
    weight.view(model.k, 1 + 2 * DIM, -1)[:, 1:1 + DIM].zero_()
    bias.view(model.k, -1)[:, 1:1 + DIM].copy_(centers.flatten(1))


class SeparateHead(nn.Module):
    """Same initial values as Forecaster, separate parameters to freeze AdamW updates."""
    def __init__(self, base, k):
        super().__init__()
        self.k = k
        self.parts = nn.ModuleList()
        for start, stop in ((0, 1), (1, 1 + DIM), (1 + DIM, 1 + 2 * DIM)):
            layer = nn.Linear(base.in_features, k * (stop - start))
            with torch.no_grad():
                for dst, src in zip(layer.parameters(), base.parameters(), strict=True):
                    rows = src.reshape(k, 1 + 2 * DIM, -1)[:, start:stop]
                    dst.copy_(rows.reshape_as(dst))
            self.parts.append(layer)

    def forward(self, x):
        return torch.cat([part(x).view(len(x), self.k, -1) for part in self.parts], dim=2)


def stage(epoch):
    if epoch <= hl.WARMUP:
        return "centers"
    return "widths" if epoch <= WIDTH_END else "priors"


def select_stage(model, phase):
    model.requires_grad_(phase == "centers")
    for layer, name in zip(model.head.parts, ("priors", "centers", "widths"), strict=True):
        layer.requires_grad_(name == phase)


def staged_loss(target, params, epoch):
    if stage(epoch) == "centers":
        return hl.objective("I", epoch, target, params)
    logp, mu, sd = params
    winner = (target[:, None] - mu).square().mean((2, 3)).argmin(1)
    if stage(epoch) == "priors":
        return -logp.gather(1, winner[:, None]).mean()
    rows = torch.arange(len(target), device=target.device)
    return -log_normal(target, mu[rows, winner], sd[rows, winner]).mean()


def supervised_loss(target, params, labels):
    """Joint likelihood of class and trajectory. Equal contiguous groups per class."""
    logp, mu, sd = params
    k = logp.size(1)
    require(k in (2, 6), "R needs two equal groups")
    joint = logp + log_normal(target[:, None], mu, sd).flatten(2).sum(2)
    by_class = joint.reshape(len(target), 2, k // 2).logsumexp(2)
    return -by_class.gather(1, labels[:, None]).mean() / DIM


class ConstantMixture(nn.Module):
    """Unconditional per-task GMM. Only sample count is used at inference."""
    point = False
    rank = 0

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.register_buffer("logp", torch.full((k,), -math.log(k), dtype=torch.double))
        self.register_buffer("mu", torch.zeros(k, HORIZON, 6, dtype=torch.double))
        self.register_buffer("sd", torch.ones_like(self.mu))

    @torch.no_grad()
    def fit(self, target, seed, steps):
        self.mu.copy_(kmeans(target, self.k, seed))
        y = target.double()
        for _ in range(steps):
            ll = log_normal(y[:, None], self.mu, self.sd).sum((2, 3))
            weights = (ll + self.logp).softmax(1).T
            mass = weights.sum(1)
            norm = (weights / mass.clamp_min(1e-12)[:, None])[:, :, None, None]
            center = (norm * y).sum(1)
            var = (norm * (y - center[:, None]).square()).sum(1)
            used = (mass > 1e-12)[:, None, None]
            self.mu.copy_(torch.where(used, center, self.mu))
            self.sd.copy_(torch.where(used, var.sqrt().clamp_min(FLOOR), self.sd))
            self.logp.copy_(mass.clamp_min(1e-12).log().log_softmax(0))

    def forward(self, rgb, **unused):
        return tuple(v.unsqueeze(0).expand(len(rgb), *v.shape) for v in (self.logp, self.mu, self.sd))


def fit_pca(target):
    """Training fold only. SVD on CPU, one scale per code and residual SD per coordinate."""
    x = target.detach().cpu().double().flatten(1)
    require(min(x.shape) >= RANK, "insufficient train samples for PCA")
    center = x.mean(0)
    x = x - center
    basis = torch.linalg.svd(x, full_matrices=False).Vh[:RANK].contiguous()
    scores = x @ basis.T
    scale = scores.std(0, correction=0).clamp_min(FLOOR)
    residual = (x - scores @ basis).square().mean(0).sqrt().clamp_min(FLOOR)
    return dict(center=center, basis=basis, scale=scale, residual=residual)


def project(y, pca):
    return (((y.double().flatten(1) - pca["center"]) @ pca["basis"].T) / pca["scale"]).float()


class CodeMixture(nn.Module):
    """Use the archived point forecaster as an encoder with a compact linear output."""
    point = False
    rank = 0

    def __init__(self, k, pca):
        super().__init__()
        self.k = k
        self.encoder = Forecaster(k=1, point=True)
        self.size = k * (1 + 2 * RANK)
        # Pad only for the point encoder's fixed [B,60,6] return shape. No extra weights.
        self.encoder.head = nn.Sequential(nn.Linear(self.encoder.head.in_features, self.size),
                                          nn.ConstantPad1d((0, DIM - self.size), 0.))
        for name, value in pca.items():
            self.register_buffer(name, value)

    def latent(self, **features):
        raw = self.encoder(**features).flatten(1)[:, :self.size].reshape(-1, self.k, 1 + 2 * RANK)
        return (raw[:, :, 0].log_softmax(1), raw[:, :, 1:1 + RANK],
                F.softplus(raw[:, :, 1 + RANK:]) + FLOOR)

    def decode(self, params):
        logp, mu, sd = params
        center = (mu.double() * self.scale) @ self.basis + self.center
        code_sd = sd.double() * self.scale
        var = code_sd.square() @ self.basis.square() + self.residual.square()
        shape = (len(logp), self.k, HORIZON, 6)
        return logp, center.view(shape), var.sqrt().view(shape)

    def forward(self, **features):
        return self.decode(self.latent(**features))

    def correlated_nll(self, y, params, offset, scale):
        """Secondary score retaining cross-coordinate covariance in the decoder."""
        logp, _, sd = params
        _, center, _ = self.decode(params)
        mu = center * scale + offset
        factor = (sd.double() * self.scale).unsqueeze(2) * self.basis.T
        factor = factor * scale.repeat(HORIZON)[None, None, :, None]
        diag = self.residual.reshape(HORIZON, 6) * scale
        nll = lowrank_nll(y.double()[:, None].expand_as(mu).flatten(0, 1),
                          mu.flatten(0, 1), diag.expand_as(mu).flatten(0, 1), factor.flatten(0, 1))
        joint = logp.double().log_softmax(1) - DIM * nll.view_as(logp)
        return -joint.logsumexp(1) / DIM


def latent_loss(target, params):
    logp, mu, sd = params
    ll = log_normal(target[:, None], mu, sd).sum(2)
    return -(logp + ll).logsumexp(1).mean() / RANK
