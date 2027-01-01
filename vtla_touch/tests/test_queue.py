"""Algebra and protocol checks on the server. No simulator or training."""
import numpy as np
import torch

from vtla_touch.stage1.analysis import alarms, replay, sequential as seq
from vtla_touch.stage1.protocol import PAIR_LABELS, TASKS, paired_seeds
from vtla_touch.stage1.scores import score


def example(k=2):
    rng = np.random.default_rng(42)
    return (np.full((4, k), 1/k), rng.normal(size=(4, k, 60, 6)),
            rng.uniform(.7, 1.3, (4, k, 60, 6)), rng.normal(size=(4, 60, 6)))


def test_no_lookahead_and_conditional_score():
    w, mu, sd, y = example()
    result, post, surprise = seq.curves((w, mu, sd, y), torch.ones(6), 0)
    ref, _ = score(torch.tensor(y), torch.tensor(w).log(), torch.tensor(mu), torch.tensor(sd),
                   torch.ones(6), torch.tensor(0.), torch.Generator().manual_seed(7))
    np.testing.assert_allclose(surprise.sum(1)/360, ref["nll"].numpy())
    np.testing.assert_allclose(result["updated"][:, 4], ref["second_cond_nll"].numpy())
    y[:, 30:] += 100
    changed = seq.trace(w, mu, sd, y)[2]
    np.testing.assert_array_equal(changed[:, :, :30], post[:, :, :30])


def test_null_and_permutation():
    result, post, _ = seq.curves(example(1), torch.ones(6), 0)
    for k in ("delta", "vs_gaussian"):
        np.testing.assert_allclose(result[k], 0, atol=1e-10)
    p = example()
    q = tuple(v[:, ::-1].copy() for v in p[:3]) + (p[-1],)
    a, b = [seq.curves(x, torch.ones(6), 1, sample=False)[0] for x in (p, q)]
    for k in ("updated", "gaussian", "fixed"):
        np.testing.assert_allclose(a[k], b[k])
    np.testing.assert_allclose(seq.mapping(example(1), np.array([0, 1, 0, 1])), .5)


def test_fixed_pair_labels_and_zero_weight():
    w, mu, sd, y = example()
    mu[:, 0], mu[:, 1] = -1., 1.
    y[::2], y[1::2] = -1., 1.
    params = w, mu, sd, y
    probs = seq.mapping(params, np.array([0, 1, 0, 1]))
    report = seq.physical(params, seq.trace(*params)[2], probs)
    assert report["active_both"].mean() == 1
    assert report["accuracy"][:, 0].mean() == .5
    w[:, 0], w[:, 1] = 1., 0.
    assert seq.physical(params, seq.trace(*params)[2], probs)["active_both"].mean() == 0


def test_replay_design():
    rows = replay.plan()["rows"]
    assert len({r["seed"] for r in rows}) == len(rows) == 260
    for task in TASKS:
        chosen = [r for r in rows if r["task"] == task]
        assert len(chosen) == 52 and sum(r["block"] == -1 for r in chosen) == 2
        for row in chosen:
            assert row["seed"] not in paired_seeds(task)
            assert sorted(row["order"]) == sorted(PAIR_LABELS[task])


def test_event_threshold_and_window():
    r = dict(validation=True, kind="event", onset=11)
    x = np.zeros(60)
    x[4], x[5], x[17] = 100, 4, 200
    assert alarms.operating_point([(r, x)]) == 4
    test = dict(r, validation=False)
    assert alarms.operating_point([(test, x)]) is None
    assert alarms.report([(test, x)], 5)["missed"] == 1
    assert alarms.report([(test, x)], 4)["recall"] == 1
