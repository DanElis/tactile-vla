"""Protocol checks for the follow-up, executed by the Linux queue worker."""
from pathlib import Path

import numpy as np
import pytest
import torch

from vtla_touch.stage1.analysis import hl, solo
from vtla_touch.stage1.analysis.hk import study
from vtla_touch.stage1.protocol import PAIR_LABELS, SEEDS


def test_isolated_paths_and_matched_targets(tmp_path):
    task = "weight_classification"
    paths = [study.archive(Path("."), k, task, 3, 5) for k in study.MODELS]
    assert len(set(paths)) == len(paths) == 6
    assert paths[0].as_posix().endswith("queue-hk-v1/models/H/weight_classification/fold3-seed5-B.npz")
    assert paths[1].as_posix().endswith("hl-v1/models/K/weight_classification/fold3-seed5-D.npz")
    assert study.TOTAL == 250
    y = torch.arange(5*60*6).float().reshape(5, 60, 6)
    offset, scale = y.mean((0, 1)), y.std((0, 1), correction=0)
    center, spread = hl.target_stats(study.MODELS["B-time"][0], y, offset, scale)
    assert center.shape == spread.shape == (60, 6)
    saved = tmp_path/"example.pt"
    torch.save(dict(center=center, spread=spread), saved)
    study.check_stats(saved, *hl.target_stats("K", y, offset, scale))
    with pytest.raises(ValueError, match="normalization"):
        study.check_stats(saved, offset, scale)


def test_pair_alignment():
    task = "empty_can_selection"
    rows = [dict(scene=i, label=k) for i in (1, 2) for k in PAIR_LABELS[task]]
    study.check_pairs(task, rows)
    with pytest.raises(ValueError, match="misaligned"):
        study.check_pairs(task, rows[::-1])
    with pytest.raises(ValueError, match="misaligned"):
        study.check_pairs(task, rows[:2]*2)


def test_paired_contrasts_and_folds():
    folds = []
    for fold in solo.FOLDS:
        block = []
        for seed in SEEDS:
            v = np.arange(6, dtype=float)+10*seed+fold
            curve = np.broadcast_to(np.arange(9), (6, 9)).copy()
            block.append(dict(nll=v, energy=v, updated=curve, delta=curve,
                              vs_gaussian=curve, surprise=np.zeros((6, 60))))
        folds.append(block)
    values, alarms = study.combine(folds)
    assert values["nll"].shape == (10, 3, 2)
    assert alarms["surprise"].shape == (10, 6, 60)
    np.testing.assert_array_equal(values["nll"][1].ravel(), np.arange(6)+12)
    candidate = dict(values, nll=values["nll"]-1)
    diffs = study.contrasts({"K2": candidate, "H2": values, "B-time": values})
    np.testing.assert_array_equal(diffs["K2"]["nll"], -np.ones((10, 3)))
    np.testing.assert_array_equal(diffs["K2"]["vs_H_nll"], -np.ones((10, 3)))
    np.testing.assert_array_equal(diffs["K2"]["update500"], np.full((10, 3), 4))
    with pytest.raises(ValueError, match="missing folds"):
        study.combine(folds[:-1])


def test_unchanged_gate():
    negative = dict(ci95=[-1., -.01])
    assert study.decision(negative, [(-1., .85), (-.1, .95)]) == "PASS"
    assert study.decision(negative, [(-1., .95001)]) == "FAIL"
    assert study.decision(negative, [(0., .9)]) == "FAIL"
    assert study.decision(dict(ci95=[-1., 0.]), [(-1., .9)]) == "FAIL"
