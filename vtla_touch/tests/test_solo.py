"""Guard task isolation and pairing with archived joint models."""
import pytest
import torch

from vtla_touch.stage1.analysis.solo import FOLDS, METHODS, split_task, summarize
from vtla_touch.stage1.protocol import SEEDS, TASKS, paired_seeds


def test_solo_uses_only_local_training_scenes():
    rows = [dict(task=t, scene=s, fold=s % 5) for t in TASKS for s in paired_seeds(t)
            for _ in range(2)]
    for task in TASKS:
        local = [r for r in rows if r["task"] == task]
        for fold in FOLDS:
            values = [999. if r["fold"] == fold else 2. for r in local]
            data = dict(y=torch.tensor(values)[:, None, None].expand(-1, 60, 6))
            selected, train, test, mean, scale, threshold = split_task(task, data, rows, fold)
            assert selected == [r for r in local if r["fold"] == fold]
            assert len(train["y"]) == 80 and len(test["y"]) == 20
            assert train["y"].eq(2).all() and test["y"].eq(999).all()
            assert mean.eq(2).all() and scale.lt(.001).all() and threshold == 4
    local[0]["fold"] = 1
    with pytest.raises(ValueError, match="scene split"):
        split_task(task, data, rows, 1)


def test_pair_with_joint_by_seed_and_preserve_verdict():
    runs = {}
    joint = dict(per_seed={m: [] for m in METHODS})
    for m in METHODS:
        for seed in SEEDS:
            metrics = dict(nll=seed + 2.)
            joint["per_seed"][m].append(dict(macro=metrics, tasks={t: metrics for t in TASKS}))
            for fold in FOLDS:
                runs[fold, seed, m] = {
                    t: dict(count=20, metrics=dict(mse_N2=1., coverage90=.9,
                                                  nll=seed + float(m == "B"))) for t in TASKS}
    report = summarize(runs, joint)
    assert report["verdict"] == "PASS"
    assert report["nll_comparisons"]["E-joint_E"]["macro"]["paired"] == [-2.] * len(SEEDS)
    assert report["nll_comparisons"]["E-B"]["macro"]["delta"] == -1
    for fold in FOLDS:
        for seed in SEEDS:
            runs[fold, seed, "E"][next(iter(TASKS))]["metrics"]["coverage90"] = 1.
    assert summarize(runs, joint)["verdict"] == "FAIL"
