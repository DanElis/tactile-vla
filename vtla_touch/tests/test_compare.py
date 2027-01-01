"""A–E tensor identities, split invariants and reporting. No simulator required."""
import pytest
import torch

from vtla_touch.stage1.compare import (
    FOLDS, HEADS, correlated_scores, observations, partition, predict, summary, table,
)
from vtla_touch.stage1.model import Forecaster
from vtla_touch.stage1.protocol import PAIR_LABELS, SEEDS, TASKS, paired_seeds
from vtla_touch.stage1.run import inputs, objective
from vtla_touch.stage1.scores import lowrank_nll


def manifest():
    return {name: dict(attempts=[
        dict(group="valid", scene=s, variant=v, filename=f"{name}-{s}-{v}.npz")
        for s in paired_seeds(name) for v in PAIR_LABELS[name]
    ]) for name in TASKS}


def test_grouped_cv_preserves_pairs_and_normalization():
    audit = manifest()
    rows = observations(audit)
    seen = set()
    for fold in range(FOLDS):
        selected = [r for r in rows if r["fold"] == fold]
        scenes = {r["scene"] for r in selected}
        assert len(selected) == 100 and len(scenes) == 50 and not seen.intersection(scenes)
        seen.update(scenes)
        for task in TASKS:
            assert len({r["scene"] for r in selected if r["task"] == task}) == 10
        # A sentinel in the test partition must not affect normalization or event threshold.
        data = {}
        for task in TASKS:
            values = [999. if r["fold"] == fold else 1. for r in rows if r["task"] == task]
            data[task] = dict(y=torch.tensor(values)[:, None, None].expand(-1, 60, 6))
        train, test, mean, scale, threshold = partition(data, rows, fold)
        assert train["y"].shape[0] == 400 and test["y"].eq(999).all()
        assert mean.eq(1).all() and scale.lt(.001).all() and threshold == 2
    assert len(seen) == 250
    del audit[next(iter(TASKS))]["attempts"][0]
    with pytest.raises(ValueError, match="invalid pair"):
        observations(audit)


def test_correlated_gaussian_and_gradients_against_dense():
    torch.manual_seed(7)
    y = torch.randn(3, 4, 6, dtype=torch.double)
    mu = torch.randn_like(y, requires_grad=True)
    sd = (torch.rand_like(y) + .1).requires_grad_()
    factor = torch.randn(3, 4, 6, 3, dtype=y.dtype, requires_grad=True)
    u = factor.flatten(1, 2)
    cov = torch.diag_embed(sd.flatten(1).square()) + u @ u.transpose(1, 2)
    dense = torch.distributions.MultivariateNormal(mu.flatten(1), cov)
    ref = -dense.log_prob(y.flatten(1)) / 24
    actual = lowrank_nll(y, mu, sd, factor)
    torch.testing.assert_close(actual, ref)
    args = (mu, sd, factor)
    for a, b in zip(torch.autograd.grad(actual.sum(), args), torch.autograd.grad(ref.sum(), args)):
        torch.testing.assert_close(a, b)
    values = correlated_scores(y, mu, sd, factor, 1, torch.Generator(), draws=8)
    width = 2 * 1.6448536269514722 * cov.diagonal(dim1=1, dim2=2).sqrt().mean(1)
    torch.testing.assert_close(values["width90"], width)
    torch.testing.assert_close(values["second_cond_nll"] + values["first_nll"], 2 * ref)


@pytest.mark.parametrize("method", HEADS)
def test_head_backward_and_forecast_units(method):
    torch.manual_seed(12)
    model = Forecaster(**HEADS[method])
    data = dict(rgb=torch.rand(2, 2, 3, 72, 96), tokens=torch.ones(2, 9, dtype=torch.long),
                hist=torch.randn(2, 16, 6), age=torch.zeros(2, 16),
                mask=torch.ones(2, 16, dtype=torch.bool), y=torch.randn(2, 60, 6))
    offset, scale = torch.arange(6).float(), torch.arange(1, 7).float()
    params = model(**inputs(data, offset, scale))
    target = (data["y"] - offset) / scale
    loss = objective(model, params, target)
    loss.backward()
    for layer in (model.head, model.vision[0]):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    arrays, values = predict(model.eval(), data, offset, scale, 0., 0)
    assert arrays["mean"].shape == (2, 60, 6)
    assert {"mae_N", "mse_N2"}.issubset(values)
    if method == "A":
        assert "nll" not in values and "coverage90" not in values
        torch.testing.assert_close(loss, (params - target).square().mean())
    else:
        assert {"energy", "coverage90", "nll"}.issubset(values)
        assert values["nll"].mean() == pytest.approx(loss.item() + scale.log().mean().item(), rel=1e-5)
    if method == "C":
        assert arrays["factor"].shape == (2, 60, 6, 10)
    if method in ("B", "D", "E"):
        assert arrays["weights"].shape == (2, HEADS[method]["k"])


def test_report_pairs_seeds_after_pooling_and_keeps_failures():
    runs = {}
    for fold in range(FOLDS):
        for seed in SEEDS:
            for method in HEADS:
                metrics = dict(mse_N2=4., mae_N=1.)
                if method != "A":
                    metrics.update(nll=float(method == "B") + fold, coverage90=.9)
                runs[fold, seed, method] = {
                    t: dict(count=10 if fold == 0 else 20, metrics=metrics.copy()) for t in TASKS}
    report = summary(runs)
    assert report["verdict"] == "PASS"
    assert len(report["nll_comparisons"]["E-B"]["macro"]["paired"]) == len(SEEDS)
    assert report["macro"]["E"]["nll"] == pytest.approx(200 / 90)
    assert report["macro"]["A"]["rmse_N"] == 2
    assert "Primary E-B PASS" in table(report)
    for stats in runs.values():
        for part in stats.values():
            if "coverage90" in part["metrics"]:
                part["metrics"]["coverage90"] = 0.6
    assert summary(runs)["verdict"] == "FAIL"
