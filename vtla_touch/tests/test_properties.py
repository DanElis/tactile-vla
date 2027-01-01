"""Numerical and indexing checks for the offline scene-pair analysis."""
import numpy as np
import pytest

from vtla_touch.stage1.analysis.properties import (
    aggregate, contrasts, evaluate_pairs, exact_test, holm, indices, leave_pair_out, predictions,
    property_label,
)
from vtla_touch.stage1.data import digest
from vtla_touch.stage1.protocol import HORIZON, SEEDS


@pytest.mark.parametrize("task,meta,label", [
    ("weight_classification", {"weight_label": "light"}, "light"),
    ("hardness_classification", {"hardness_label": "soft"}, "soft"),
    ("roughness_classification", {"roughness_label": "rough"}, "rough"),
    ("roughness_guided_regrasp", {"initial_grasp_side": "left", "rough_block_side": "right"}, "smooth"),
    ("roughness_guided_regrasp", {"initial_grasp_side": "right", "rough_block_side": "right"}, "rough"),
    ("empty_can_selection", {"empty_can": "fanta"}, "light"),
    ("empty_can_selection", {"empty_can": "pepsi"}, "heavy"),
])
def test_first_object(task, meta, label):
    assert property_label(task, meta) == label


def test_reorder_by_scene_and_physical_variant():
    task = "weight_classification"
    rows = [dict(task=task, file=str(i), scene=s) for i, s in enumerate([8, 3, 8, 3])]
    records = {str(i): dict(variant=v) for i, v in enumerate(["light", "heavy", "heavy", "light"])}
    scenes, pairs = indices(rows, task, records)
    assert scenes == [3, 8]
    np.testing.assert_array_equal(pairs, [[1, 3], [2, 0]])


def test_no_self_alignment_or_arbitrary_tie_breaks():
    delta = contrasts(np.array([[0, 1], [1, 0], [2, 3]]), 6)
    maps = leave_pair_out(delta)
    np.testing.assert_array_equal(maps[2], np.zeros(6))
    delta[2] *= -1
    np.testing.assert_array_equal(leave_pair_out(delta)[2], maps[2])
    np.testing.assert_array_equal(maps[0], [-1, 1, 1, -1, 0, 0])


def test_exact_null_refits_and_does_not_count_seeds_as_scenes():
    # Perfect separation survives only the two globally consistent label assignments.
    delta = contrasts(np.tile([1, 0], (5, 1)), 2)
    repeated = np.stack([delta, -delta] * 5)
    assert exact_test([repeated]) == 2 / 32
    assert exact_test([repeated, repeated]) == (2 / 32) ** 2
    assert exact_test([np.zeros_like(repeated)]) == 1
    rows = [dict(p=p) for p in (0.03, 0.001, 0.02)]
    holm(rows)
    np.testing.assert_allclose([r["p_holm"] for r in rows], [.04, .003, .04])


@pytest.mark.parametrize("k", [2, 6])
def test_score_prefixes_fixed_input_and_permuted_ids(k):
    # Shape and Gaussian likelihood identities. Only the last scalar differs.
    w = np.zeros((3, 2, k))
    w[:, :, :2] = [.9, .1]
    y = np.zeros((3, 2, HORIZON, 6))
    y[:, 1, -1, 0] = 8
    mu = np.zeros((3, 2, k, HORIZON, 6))
    mu[:, :, 1, -1, 0] = 8
    sd = np.ones_like(mu)
    for order in (np.arange(k), np.arange(k)[::-1]):
        stats, delta, _ = evaluate_pairs(w[:, :, order], mu[:, :, order], sd[:, :, order], y)
        for key in ("post", "ms1000", "separated", "both", "fixed_both", "fixed_active", "nearest"):
            assert np.all(stats[key] == 1)
        for key in ("prior", "ms900", "changed"):
            assert np.all(stats[key] == .5)
        report = aggregate([[(stats, delta) for _ in SEEDS] for _ in range(5)])
        assert report["pairs"] == 15 and report["p"] == (2 / 8) ** 5
    w[:, :, :2] = [.99, .01]
    stats, _, _ = evaluate_pairs(w, mu, sd, y)
    assert np.all(stats["fixed_both"] == 1) and np.all(stats["fixed_active"] == 0)
    # A perfectly predictive prior alone should fail the fixed-input test.
    w[:, 1, :2] = [.1, .9]
    stats, _, _ = evaluate_pairs(w, np.zeros_like(mu), sd, y)
    assert np.all(stats["prior"] == 1) and np.all(stats["post"] == 1)
    assert np.all(stats["fixed_both"] == 0)
    w[:, 1, :2] = [.9, .1]
    stats, _, _ = evaluate_pairs(w, np.zeros_like(mu), sd, y)
    assert np.all(stats["post"] == .5) and np.all(stats["unknown"] == 1)
    assert np.all(stats["both"] == 0)


def test_saved_targets_checked_against_audit(tmp_path):
    path = tmp_path / "test.npz"
    y = np.zeros((1, HORIZON, 6))
    shape = (1, 2, HORIZON, 6)
    np.savez(path, weights=[[.5, .5]], mu=np.zeros(shape), sigma=np.ones(shape),
             y=y, files=["test"], scene=[1], task=["task"], top_changed=[0])
    rows = [dict(file="test", scene=1, task="task")]
    records = {"test": dict(trajectory=digest(y[0].astype("f4")))}
    predictions(path, rows, records, 2)
    records["test"]["trajectory"] = "mismatch"
    with pytest.raises(ValueError, match="wrong target"):
        predictions(path, rows, records, 2)
