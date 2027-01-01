"""Distribution diagnostics. All NLLs in nats per observed scalar, in newtons."""
import math

import torch

from ..losses import log_normal


def quantile(q, logp, mu, sigma):
    # The target quantile is bracketed by the extreme component quantiles.
    z = math.sqrt(2) * torch.erfinv(mu.new_tensor(2 * q - 1))
    candidates = mu + z * sigma
    low, high = candidates.amin(1), candidates.amax(1)
    weights = logp.exp()[:, :, None, None]
    for _ in range(40):
        mid = (low + high) / 2
        cdf = (weights * torch.special.ndtr((mid[:, None] - mu) / sigma)).sum(1)
        low, high = torch.where(cdf < q, mid, low), torch.where(cdf < q, high, mid)
    return (low + high) / 2


def matched_nll(y, logp, mu, sigma):
    """Moment-matched Gaussian. Covariance D + U U^T, solve only K x K."""
    w = logp.exp()[:, :, None]
    means = mu.flatten(2)
    mean = (w * means).sum(1, keepdim=True)
    sd = (w * sigma.flatten(2).square()).sum(1).sqrt()
    factor = ((means - mean) * w.sqrt()).transpose(1, 2)
    return lowrank_nll(y.flatten(1), mean[:, 0], sd, factor)


def lowrank_nll(y, mean, sd, factor):
    """Nats per scalar for diag(sd^2) + F F^T. Last factor axis is rank."""
    sd = sd.flatten(1)
    u = factor.reshape(len(y), sd.size(1), -1) / sd[..., None]
    v = ((y - mean).flatten(1) / sd).unsqueeze(-1)
    ut = u.transpose(1, 2)
    chol = torch.linalg.cholesky(ut @ u + torch.eye(u.size(2), device=u.device, dtype=u.dtype))
    coef = torch.cholesky_solve(ut @ v, chol)
    quadratic = (v - u @ coef).square().sum((1, 2)) + coef.square().sum((1, 2))
    logdet = 2 * (sd.log().sum(1) + chol.diagonal(dim1=1, dim2=2).log().sum(1))
    return 0.5 * (math.log(2 * math.pi) + (quadratic + logdet) / sd.size(1))


def energy(y, logp, mu, sigma, generator, draws=128):
    # Two independent sets of whole trajectories, paired Monte Carlo estimate.
    idx = torch.multinomial(logp.exp(), 2 * draws, replacement=True, generator=generator)
    rows = torch.arange(len(y), device=y.device)[:, None]
    noise = torch.randn((*idx.shape, *y.shape[1:]), dtype=y.dtype,
                        device=y.device, generator=generator)
    samples = mu[rows, idx] + sigma[rows, idx] * noise
    return sample_energy(y, samples)


def sample_energy(y, samples):
    a, b = samples.chunk(2, 1)
    return ((samples - y[:, None]).flatten(2).norm(dim=2).mean(1)
            - 0.5 * (a - b).flatten(2).norm(dim=2).mean(1))


def peak(y):
    return (y[..., 2] + y[..., 5]).amax(-1)


def event_probability(threshold, logp, mu, sigma):
    # Independent coordinates conditional on ONE component for the full second.
    z = (threshold - mu[..., 2] - mu[..., 5]) / torch.hypot(sigma[..., 2], sigma[..., 5])
    no_event = torch.special.log_ndtr(z).sum(-1)
    return (logp.exp() * (-no_event.expm1())).sum(1)


def score(y, logp, mu, sigma, scale, threshold, generator):
    y, logp, mu, sigma = (v.double() for v in (y, logp, mu, sigma))
    logp = logp.log_softmax(1)
    ll = log_normal(y[:, None], mu, sigma).sum(3)
    split = ll.size(2) // 2
    joint = torch.logsumexp(logp + ll.sum(2), 1)
    prefix = torch.logsumexp(logp + ll[:, :, :split].sum(2), 1)
    dim = y[0].numel()
    prob = event_probability(threshold, logp, mu, sigma)
    event = (peak(y) > threshold).double()
    values = dict(nll=-joint / dim, first_nll=-2 * prefix / dim,
                  second_cond_nll=-2 * (joint - prefix) / dim,
                  matched_nll=matched_nll(y, logp, mu, sigma),
                  energy=energy(y / scale, logp, mu / scale, sigma / scale, generator),
                  brier=(prob - event).square(), probability=prob, event=event,
                  components=(logp.exp() > 0.05).double().sum(1))
    slices = {"": (slice(None), slice(None)), "_left": (slice(None), slice(3)),
              "_right": (slice(None), slice(3, None)), "_first": (slice(split), slice(None)),
              "_second": (slice(split, None), slice(None))}
    grids = {"zero": (y == 0).double()}
    for level in (50, 80, 90):
        q = (100 - level) / 200
        lo, hi = [quantile(p, logp, mu, sigma) for p in (q, 1 - q)]
        grids[f"coverage{level}"] = ((y >= lo) & (y <= hi)).double()
        grids[f"width{level}"] = hi - lo
    for name, grid in grids.items():
        for label, (t, ch) in slices.items():
            values[name + label] = grid[:, t, ch].mean((1, 2))
    return values, {k: v.mean(0) for k, v in grids.items()}
