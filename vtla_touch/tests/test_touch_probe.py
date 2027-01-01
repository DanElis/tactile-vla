"""Boundary, scoring and serialization checks for the supervised diagnostic."""
import base64
import json

import numpy as np
import pytest
import torch

from vtla_touch.stage1.analysis.touch import (
    TIMES, features, for_display, plot_head, rates, report_html, single_head, standardize,
)


def test_control_and_prefixes_are_disjoint():
    h = torch.zeros(2, 16, 6)
    y = torch.arange(720).reshape(2, 60, 6).float()
    assert features(h, y, 0) is h
    for ms in TIMES[1:]:
        end = ms * 60 // 1000
        changed = y.clone()
        changed[:, end:] = 9999
        torch.testing.assert_close(features(h + 1, changed, ms), y[:, :end])
    with pytest.raises(ValueError):
        features(h, y, 50)


def test_normalization_uses_training_channels_only():
    x = torch.arange(72).reshape(4, 3, 6).float()
    train = torch.tensor([True, False, True, False])
    before = standardize(x, train)
    x[~train] += 1000
    after = standardize(x, train)
    torch.testing.assert_close(before[train], after[train])
    ref = after[train].reshape(-1, 6)
    torch.testing.assert_close(ref.mean(0), torch.zeros(6))
    torch.testing.assert_close(ref.std(0, correction=0), torch.ones(6))
    mask = torch.ones(4, 3, dtype=torch.bool)
    mask[:, 0] = False
    valid = standardize(x, train, mask)
    x[:, 0] = -999
    torch.testing.assert_close(valid, standardize(x, train, mask))
    assert valid[:, :6].eq(0).all()


def test_pairs_and_seeds_have_separate_denominators():
    labels = np.array([0, 0, 1, 1])
    scenes = np.array([8, 7, 7, 8])
    probs = np.array([[.2, .2, .8, .8], [.1, .2, .1, .1]])
    result = rates(probs, labels, scenes)
    assert result["accuracy"] == .75 and result["both"] == .5
    assert result["recall"] == [1, .5] and result["per_seed"] == [1, .5]
    with pytest.raises(ValueError):
        rates(probs, labels, np.array([8, 8, 7, 7]))


def test_plot_round_trip_and_html_escaping():
    raw = np.arange(360).reshape(60, 6) / 10
    payload = {"trace": for_display(raw), "note": "</script>"}
    html = report_html(payload)
    body = html.split('id="data">', 1)[1].split('</script>', 1)[0]
    assert json.loads(body) == payload
    restored = np.frombuffer(base64.b64decode(payload["trace"]), dtype="<f4")
    np.testing.assert_array_equal(restored.reshape(60, 6), raw.astype("f4"))
    assert "__DATA__" not in html and "https://" not in html


def test_plot_covariance_and_record_identity(tmp_path):
    path = tmp_path / "c.npz"
    y = np.zeros((2, 60, 6))
    np.savez(path, y=y, files=["a", "b"], mean=y, diag_sd=y + 3, factor=y[..., None] + 4)
    rows = [dict(file="a"), dict(file="b")]
    _, sd = single_head(path, rows, y, "C")
    assert np.all(sd == 5)
    with pytest.raises(ValueError):
        single_head(path, rows[::-1], y, "C")


def test_plot_highlights_joint_likelihood_winner():
    mu = np.zeros((2, 60, 6))
    mu[1, -1, 0] = 4
    result = plot_head(np.array([.9, .1]), mu, np.ones_like(mu), mu[1])
    assert result["winner"] == 1 and result["w"] == [.9, .1]
