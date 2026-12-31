"""Numerical identities and data-boundary tests only. No simulated dataset."""
import math

import numpy as np
import pytest
import torch

from vtla_touch.losses import touch_nll
from vtla_touch.stage1.data import keep_pairs, probe, records
from vtla_touch.stage1.model import Forecaster
from vtla_touch.stage1.protocol import (
    BLOCKS, HELD_OUT, REV, SEEDS, TASKS, attempts, paired_seeds, validate, window,
)
from vtla_touch.stage1.randomization import SCENES, compare, layout
from vtla_touch.stage1.run import inputs, split, summary
from vtla_touch.stage1.scores import event_probability, matched_nll, quantile, score


def test_paired_blocks_and_holdout_scenes(tmp_path):
    seen = set(SCENES)
    paths = set()
    for name in TASKS:
        rows = list(records(tmp_path, name, False, True, None))
        blocks = [list(records(tmp_path, name, False, True, i)) for i in range(BLOCKS)]
        assert all(len(chunk) == 10 for chunk in blocks)
        assert rows == [r for chunk in blocks for r in chunk]
        assert len(rows) == 100
        assert not seen.intersection(paired_seeds(name))
        seen.update(paired_seeds(name))
        for a, b in zip(rows[::2], rows[1::2]):
            assert a[0] == b[0] and a[1] != b[1]
            paths.update((a[2], b[2]))
    assert len(paths) == 500
    with pytest.raises(ValueError):
        paired_seeds(HELD_OUT[0], BLOCKS)


def test_paired_exclusions_keep_complete_no_contact():
    rows = [dict(seed=1, group="a", status="ok"), dict(seed=1, status="early_contact"),
            dict(seed=2, group="b", status="no_contact"), dict(seed=2, group="c", status="ok")]
    assert keep_pairs(rows, ["a", "b", "c"]) == ["b", "c"]
    assert "group" not in rows[0] and rows[0]["excluded"] == "incomplete pair"


def test_screen_only_four_remaining_tasks():
    plan = list(attempts(screen=True))
    assert [s for _, s in plan] == [i + j for i in (100, 200, 300, 400) for j in range(10)]
    assert all(name != "weight_classification" for name, _ in plan)
    assert len(set(plan) - set(attempts(True))) == 36
    with pytest.raises(ValueError):
        list(attempts(True, screen=True))


def test_splits_fixed_and_training_only():
    assert len(set(attempts())) == 500
    assert [s for _, s in attempts(True)] == [0, 100, 200, 300, 400]
    ds = {"held": {"y": torch.full((1, 60, 6), 100.)},
          "train": {"y": torch.ones(2, 60, 6)}}
    _, _, mean, scale, threshold = split(ds, "held")
    assert mean.eq(1).all() and scale.lt(0.001).all() and threshold == 2


def record():
    ticks = np.arange(1, 155)
    frames = np.tile(ticks[:, None], (1, 2))
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    return dict(task=HELD_OUT[0], seed=0, revision=REV, ticks=ticks, seq=ticks.copy(),
                source_tick=ticks.copy(), finger_seq=np.arange(4, 311, 2), frames=frames,
                reset_frames=np.zeros(2), reset_times=np.zeros(2), camera_times=frames / 120,
                camera_ticks=frames.copy(), actions=np.zeros((153, 8)),
                phase=np.array(["Move"] * 33 + ["CloseTo"] * 60 + ["Move"] * 60),
                contacts=np.zeros((154, 2)), head=image, wrist=image, rgb_tick=34, ee_z=np.zeros(154),
                field=np.zeros((154, 2, 1, 1, 3), dtype="f4"))


def test_finger_seq_is_a_publication_counter():
    r = record()
    r["finger_seq"] = r["ticks"].copy()
    with pytest.raises(ValueError, match="finger sequence"):
        validate(r, HELD_OUT[0], 0)


def test_layout_is_repeatable_and_keeps_both_grasp_sides():
    cases = [layout(seed) for seed in SCENES]
    assert cases == [layout(seed) for seed in SCENES]
    assert {c.first_side for c in cases} == {"left", "right"}
    for key in ("xy", "yaw_deg", "brightness", "head_delta", "wrist_delta"):
        assert len({getattr(c, key) for c in cases}) == len(SCENES)


def test_pair_comparison_separates_approach_and_first_close():
    a, b = record(), record()
    for r in (a, b):
        r.update(initial_action=np.zeros(8), instruction="same")
    b["actions"][33, 0] = 0.001
    b["field"][-1] = 1
    result = compare([(a, "ok"), (b, "no_contact")])
    assert result["approach_equal"] and not result["window_equal"]
    assert result["window_max_mm"] == pytest.approx(1)
    assert result["history_max_N"] == 0
    assert result["future_rms_N"] == pytest.approx(1 / math.sqrt(60))
    assert compare([(a, "incomplete"), (b, "ok")]) == {"incomplete_pair": True}


def test_causal_boundary_and_inclusive_horizon():
    r = record()
    assert validate(r, HELD_OUT[0], 0) == "no_contact"
    before = window(r)
    r["field"][34:] = 3
    r["field"][34] = 9  # +1 tick, not on the 60 Hz target grid
    r["field"][-1] = 5
    after = window(r)
    for old, new in zip(before[:3], after[:3]):
        np.testing.assert_array_equal(old, new)
    assert after[1][-1] == 0 and after[1][0] == 0.25
    assert (after[3][0] == 3).all() and (after[3][-1] == 5).all()
    r["contacts"][33, 1] = 1
    assert validate(r, HELD_OUT[0], 0) == "early_contact"


@pytest.mark.parametrize("key", ["seq", "source_tick", "finger_seq", "frames", "camera_ticks", "camera_times"])
def test_stale_rejected(key):
    r = record()
    r[key][10] = r[key][9]
    with pytest.raises(ValueError):
        validate(r, HELD_OUT[0], 0)


def test_no_metadata_or_padding_leak_and_both_attention_paths_train():
    torch.manual_seed(4)
    data = dict(rgb=torch.rand(2, 2, 3, 72, 96), tokens=torch.ones(2, 5, dtype=torch.long),
                hist=torch.randn(2, 16, 6), age=torch.zeros(2, 16), variant="hidden", y=None,
                mask=torch.tensor([[False] * 16, [True] * 12 + [False] * 4]))
    m = Forecaster(6)
    params = m(**inputs(data, 0, 1))
    data["hist"][~data["mask"]] = 5000
    data["variant"] = "changed"
    for old, new in zip(params, m(**inputs(data, 0, 1))):
        torch.testing.assert_close(old, new)
    logp, mu, sigma = params
    assert mu.shape == sigma.shape == (2, 6, 60, 6) and sigma.min() > 0
    torch.testing.assert_close(logp.exp().sum(1), torch.ones(2))
    mu.sum().backward()
    for path in (m.fusion.i2t, m.fusion.t2i):
        assert path.in_proj_weight.grad.abs().sum() > 0


def test_one_component_per_trajectory_and_event():
    logp = torch.tensor([[0.5, 0.5]], dtype=torch.double).log()
    mu = torch.tensor([[-5., 5.]], dtype=torch.double)[:, :, None, None].expand(1, 2, 2, 6)
    sigma = torch.ones_like(mu)
    y = torch.stack([mu[0, 0, 0], mu[0, 1, 0]])[None]
    nll = touch_nll(y, torch.ones(1, 2), logp, mu, sigma)
    assert nll.item() == pytest.approx(300 + 6 * math.log(2 * math.pi))
    assert event_probability(0, logp, mu, sigma).item() == pytest.approx(0.5)
    assert quantile(.95, logp, mu, sigma).mean() > 6


def test_low_rank_reference_and_conditional_score():
    torch.manual_seed(3)
    y = torch.randn(2, 4, 6, dtype=torch.double)
    mu = torch.randn(2, 3, 4, 6, dtype=torch.double)
    sd = torch.rand_like(mu) + 0.1
    p = torch.randn(2, 3, dtype=torch.double).softmax(1)
    mean = (p[:, :, None] * mu.flatten(2)).sum(1)
    diff = mu.flatten(2) - mean[:, None]
    cov = torch.diag_embed(sd.flatten(2).square()) + diff.unsqueeze(3) * diff.unsqueeze(2)
    ref = torch.distributions.MultivariateNormal(mean, (p[:, :, None, None] * cov).sum(1))
    torch.testing.assert_close(matched_nll(y, p.log(), mu, sd), -ref.log_prob(y.flatten(1)) / 24)
    vals, _ = score(y, p.log(), mu, sd, 1, 0, torch.Generator())
    torch.testing.assert_close(vals["nll"] * 2, vals["first_nll"] + vals["second_cond_nll"])


def test_duplicate_groups_and_negative_results():
    assert probe(np.zeros((2, 1)), ["a", "b"], ["same", "same"]) is None
    rows = [dict(seed=s, k1=dict(nll=1.), k6=dict(nll=.5, coverage90=.9, event=.5)) for s in SEEDS]
    report = {name: rows for name in HELD_OUT}
    assert summary(report)["verdict"] == "PASS"
    rows[0]["k6"]["coverage90"] = 0
    assert summary(report)["verdict"] == "FAIL"
    rows[0]["k6"].update(nll=6., coverage90=.9)
    assert summary(report)["verdict"] == "FAIL"
