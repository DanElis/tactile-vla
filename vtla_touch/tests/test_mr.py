"""Server checks for M–R. Tensor identities and checkpoint plumbing only."""
import numpy as np
import pytest
import torch

from vtla_touch.losses import log_normal
from vtla_touch.stage1.analysis import mr, mr_models as alt
from vtla_touch.stage1.protocol import PAIR_LABELS, TASKS
from vtla_touch.stage1.run import inputs


def test_plan_and_train_only_labels():
    assert list(mr.PLANS) == list("MNOPQR")
    assert mr.methods("N") == ("B", "D", "E") and mr.epochs("N") == 260
    assert sum(len(mr.methods(p)) for p in mr.PLANS) * 5 * 5 * 10 == 3250
    task, other = list(TASKS)[:2]
    rows = [dict(task=task, file="b", fold=0), dict(task=other, file="ignored", fold=0),
            dict(task=task, file="held-out", fold=1), dict(task=task, file="a", fold=0)]
    labels = PAIR_LABELS[task]
    records = {"a": dict(variant=labels[0]), "b": dict(variant=labels[1])}
    assert mr.training_labels(task, 1, rows, records).tolist() == [1, 0]


def test_centers_and_unconditional_distribution():
    y = torch.zeros(8, 60, 6)
    y[4:] = 2.
    centers = alt.kmeans(y, 2, 4)
    torch.testing.assert_close(centers[:, 0, 0].sort().values, torch.tensor([0., 2.]))
    torch.testing.assert_close(centers, alt.kmeans(y, 2, 4))
    model = mr.build("M", 2)
    alt.initialize_means(model, centers)
    raw = model.head(torch.randn(3, 64)).view(3, 2, -1)
    torch.testing.assert_close(raw[:, :, 1:361], centers.flatten(1).expand(3, -1, -1))
    q = mr.build("Q", 6)
    q.fit(y, 4, 3)
    for v in q(rgb=torch.randn(2, 7)):
        assert v.isfinite().all() and torch.equal(v[0], v[1])
    assert q.sd.min() >= alt.FLOOR


def test_staged_exact_copy_and_freeze():
    torch.manual_seed(9)
    original = mr.build("M", 6)
    torch.manual_seed(9)
    model = mr.build("O", 6)
    x = torch.randn(2, 64)
    torch.testing.assert_close(original.head(x), model.head(x).flatten(1))
    for epoch, trainable in ((1, 1), (30, 1), (31, 2), (45, 2), (46, 0), (60, 0)):
        alt.select_stage(model, alt.stage(epoch))
        assert [layer.weight.requires_grad for layer in model.head.parts] == [i == trainable for i in range(3)]
        assert model.vision[0].weight.requires_grad == (trainable == 1)


def test_pca_full_density_and_marginals():
    torch.manual_seed(12)
    train = torch.randn(25, 60, 6)
    pca = alt.fit_pca(train)
    z = alt.project(train, pca)
    assert z.shape == (25, 16)
    torch.testing.assert_close(z.mean(0), torch.zeros(16), atol=1e-6, rtol=0)
    model = mr.build("P", 2, pca)
    logp = torch.tensor([[.3, .7]], dtype=torch.double).log()
    params = logp, z[:2][None], torch.rand(1, 2, 16)
    _, center, sd = model.decode(params)
    offset = torch.arange(6).float()
    scale = offset + 1
    y = torch.randn(1, 60, 6)
    loc = (center * scale + offset).flatten(2)
    factor = (params[2].double() * model.scale).unsqueeze(2) * model.basis.T
    cov = factor @ factor.transpose(2, 3) + model.residual.square().diag()
    torch.testing.assert_close(cov.diagonal(dim1=2, dim2=3), sd.flatten(2).square())
    units = scale.double().repeat(60)
    density = torch.distributions.MultivariateNormal(loc, cov * units[:, None] * units)
    ll = density.log_prob(y.double().flatten(1)[:, None])
    ref = -(logp + ll).logsumexp(1) / 360
    torch.testing.assert_close(model.correlated_nll(y, params, offset, scale), ref)


@pytest.mark.parametrize("k", [2, 6])
def test_supervised_groups(k):
    y = torch.zeros(2, 60, 6)
    y[1] = 2
    mu = y.repeat_interleave(k // 2, dim=0).expand(2, -1, -1, -1)
    sd = torch.ones_like(mu)
    logp = torch.zeros(2, k).log_softmax(1)
    labels = torch.tensor([0, 1])
    params = logp, mu, sd
    expected = -log_normal(y, y, torch.ones_like(y)).mean() + y.new_tensor(2.).log() / 360
    torch.testing.assert_close(alt.supervised_loss(y, params, labels), expected)
    arrays = dict(weights=logp.exp().numpy(), mu=mu.numpy(), sigma=sd.numpy(), y=y.numpy())
    direct = mr.direct_scores(arrays, labels.numpy())
    assert direct["direct_pre"].mean() == .5 and direct["direct_post"].mean() == 1


@pytest.mark.parametrize("plan", mr.PLANS)
def test_short_fit_predict_and_resume(tmp_path, monkeypatch, plan):
    # Exercise all phase boundaries in three steps instead of launching a real sweep.
    monkeypatch.setattr(mr, "epochs", lambda _: 3)
    monkeypatch.setattr(alt.hl, "WARMUP", 1)
    monkeypatch.setattr(alt, "WIDTH_END", 2)
    torch.manual_seed(11)
    data = dict(rgb=torch.rand(2, 2, 3, 72, 96), tokens=torch.ones(2, 9, dtype=torch.long),
                hist=torch.randn(2, 16, 6), age=torch.zeros(2, 16),
                mask=torch.ones(2, 16, dtype=torch.bool), y=torch.randn(2, 60, 6))
    offset, scale = torch.zeros(6), torch.ones(6)
    target = data["y"]
    pca = alt.fit_pca(torch.randn(20, 60, 6)) if plan == "P" else None
    if pca is not None:
        target = alt.project(target, pca)
    labels = torch.tensor([0, 1]) if plan == "R" else None
    batch = mr.Fold(inputs(data, offset, scale), data, offset, scale, torch.tensor(0.), target, pca, labels)
    task = next(iter(TASKS))
    selected = [dict(task=task, file=f"file{i}", scene=1) for i in range(2)]
    records = {f"file{i}": dict(variant=v) for i, v in enumerate(PAIR_LABELS[task])}
    args = (tmp_path, plan, "E", 0, 0, selected, batch, records)
    stats, cached = mr.run_one(*args)
    assert not cached and np.isfinite(stats["metrics"]["nll"])
    assert mr.run_one(*args) == (stats, True)
    (tmp_path / "fold0-seed0-E.npz").unlink()
    restored, cached = mr.run_one(*args)
    assert not cached and restored["metrics"]["nll"] == pytest.approx(stats["metrics"]["nll"])


def test_long_reference_and_diagnostic_reporting():
    def metrics(nll):
        return dict(nll=nll, coverage90=.9, mse_N2=1., energy=1., width90=1.,
                    components=2., top_probability=.5, direct_pre=.5, direct_post=1.)

    physical = {t: {m: dict(mean=dict(post=1., fixed_active=1.)) for m in ("D", "E")} for t in TASKS}
    baseline = dict(properties=physical, tasks={t: {m: metrics(0.) for m in ("D", "E")} for t in TASKS},
                    per_seed={m: [dict(macro=metrics(0.), tasks={t: metrics(0.) for t in TASKS})
                                  for _ in mr.SEEDS] for m in mr.solo.METHODS})
    runs = {(f, s, m): {t: dict(count=20, metrics=metrics(2. if m == "B" else 1.)) for t in TASKS}
            for f in mr.solo.FOLDS for s in mr.SEEDS for m in mr.solo.METHODS}
    reports = {p: mr.summaries(p, runs, baseline, physical) for p in ("N", "R")}
    assert reports["N"]["E"]["verdict_vs_B"] == "PASS"
    assert reports["N"]["E"]["comparisons"]["solo_B"]["macro"]["delta"] == 1.
    assert reports["R"]["E"]["verdict_vs_B"] == "DIAGNOSTIC"
    assert "N_B_NLL" in mr.table(reports, baseline)
