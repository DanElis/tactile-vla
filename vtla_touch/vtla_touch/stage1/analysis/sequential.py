"""Held-out prequential scoring. Prediction inputs never include future samples."""
import numpy as np
import torch

from ..protocol import require
from ..scores import energy, matched_nll

TIMES = np.arange(6, 60, 6)
lse = np.logaddexp.reduce


def trace(w, mu, sd, y):
    with np.errstate(divide="ignore"):
        prior = np.log(w)
    prior -= lse(prior, 1, keepdims=True)
    ll = -(.5*((y[:, None]-mu)/sd)**2 + np.log(sd) + .5*np.log(2*np.pi)).sum(-1)
    joint = prior[:, :, None] + np.cumsum(ll, axis=2)
    evidence = lse(joint, 1)
    surprise = -np.diff(evidence, prepend=0, axis=1)
    return prior, ll, joint - evidence[:, None], surprise


def mapping(params, labels):
    post = trace(*params)[2][:, :, -1].T
    # Compute in log space. An unused component gets the training prevalence.
    denom = lse(post, 1)
    valid = np.isfinite(denom)
    result = np.full(len(post), labels.mean())
    result[valid] = np.exp(lse(post[valid][:, labels == 1], 1) - denom[valid])
    return result


def curves(params, scale, seed, *, sample=True):
    w, mu, sd, y = params
    prior, ll, post, surprise = trace(*params)
    tail = ll[:, :, ::-1].cumsum(2)[:, :, ::-1][:, :, TIMES]
    n = (60-TIMES)*6
    updated = post[:, :, TIMES-1]
    result = dict(fixed=-lse(prior[..., None]+tail, 1)/n,
                  updated=-lse(updated+tail, 1)/n)
    for name, p in (("prior_top", prior[..., None]), ("post_top", updated)):
        result[name] = -np.take_along_axis(tail, p.argmax(1, keepdims=True), axis=1)[:, 0]/n
    result["delta"] = result["updated"] - result["fixed"]
    if w.shape[1] == 1:
        require(np.allclose(result["delta"], 0, atol=1e-10), "K=1 update changed NLL")
    a, b, c, d = [torch.as_tensor(z, dtype=torch.double) for z in (prior, mu, sd, y)]
    full = matched_nll(d, a, b, c)*60
    result["gaussian"] = np.stack([
        ((full - matched_nll(d[:, :i], a, b[:, :, :i], c[:, :, :i])*i)/(60-i)).numpy()
        for i in TIMES], 1)
    result["vs_gaussian"] = result["updated"] - result["gaussian"]
    if sample:
        # Same random numbers for both scores at each prefix.
        for name, logs in (("energy_fixed", prior), ("energy_updated", post[:, :, 29])):
            result[name] = energy(d[:, 30:]/scale, torch.from_numpy(logs),
                                  b[:, :, 30:]/scale, c[:, :, 30:]/scale,
                                  torch.Generator().manual_seed(10000+seed)).numpy()
    result["nll"] = -lse(prior+ll.sum(2), 1)/360
    result["active"] = (w > .05).sum(1)
    result["one"] = (result["active"] == 1).astype(float)
    require(all(np.isfinite(v).all() for v in result.values()), "invalid sequential metrics")
    return result, post, surprise


def physical(params, post, probs):
    """Pairs are ordered by PAIR_LABELS. Train-only map, no reassignment on test."""
    w, mu, sd, y = params
    labels = np.arange(len(y)) % 2
    other = trace(w, mu, sd, y[np.arange(len(y)) ^ 1])[2][:, :, -1].argmax(1)
    own = post[:, :, -1].argmax(1)
    index = np.arange(len(y))
    signs = np.sign(probs-.5)
    truth = 2*labels-1
    both = (signs[own] == truth) & (signs[other] == -truth)
    active = np.minimum(w[index, own], w[index, other]) > .05
    logw = np.concatenate((w[..., None], np.exp(post[:, :, 5::6])), 2)
    p = np.einsum("bkt,k->bt", logw, probs).clip(0, 1)
    credit = (1 + np.sign(p-.5)*truth[:, None])/2
    return dict(active_both=(both & active).astype(float), accuracy=credit,
                probability=p, brier=(p-labels[:, None])**2,
                confident_error=((credit == 0) & (np.abs(p-.5) >= .4)).astype(float))


def paired_bootstrap(tasks, count=4000):
    """Each matrix is [seed, scene]. Shared seed draws, independent scenes by task."""
    rng = np.random.default_rng(2027)
    seeds = rng.integers(len(tasks[0]), size=(count, len(tasks[0]), 1))
    draws = []
    for matrix in tasks:
        scenes = rng.integers(matrix.shape[1], size=(count, 1, matrix.shape[1]))
        draws.append(matrix[seeds, scenes].mean((1, 2)))
    ci = np.quantile(np.mean(draws, 0), [.025, .975]).tolist()
    return dict(mean=float(np.mean([m.mean() for m in tasks])), ci95=ci,
                verdict="PASS" if ci[1] < 0 else "FAIL")
