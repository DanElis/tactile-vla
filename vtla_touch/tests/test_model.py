from dataclasses import replace

import pytest
import torch

from vtla_touch import types as T
from vtla_touch.model.slow import SlowModel
from vtla_touch.sim.dataset import Norm, make_split


@pytest.fixture(scope="module")
def setup(cfg):
    torch.manual_seed(0)
    sp = make_split(cfg, "train", 0)
    data = T.Sample.cat([sp.pre[slice(0, 64)], sp.post[slice(0, 64)]])
    data = Norm.fit(data).apply(data)
    model = SlowModel(cfg).eval()
    model.init_peaks(data.future[data.fut_mask.all(1)])
    return model, data


def same(a, b):
    return all(torch.equal(getattr(a, k), getattr(b, k)) for k in ("logp", "center", "width", "base", "gain"))


def test_shapes(cfg, setup):
    model, s = setup
    o, d, B = model(s), cfg["dims"], len(s)
    assert o.logp.shape == (B, d["K"])
    assert o.center.shape == o.width.shape == (B, d["K"], d["H"], T.D)
    assert o.base.shape == (B, d["K"], d["H"], T.A)
    assert o.gain.shape == (B, d["K"], T.A, 3)
    assert torch.allclose(o.logp.exp().sum(-1), torch.ones(B))
    assert (o.width >= cfg["model"]["width_min"]).all()


def test_model_ignores_answers(setup):
    model, s = setup
    fake = replace(s, future=s.future * 0 + 7, fut_mask=~s.fut_mask, grip_gt=s.grip_gt + 5,
                   object_id=s.object_id + 1, hidden=s.hidden * 0, kind=s.kind * 0)
    assert same(model(s), model(fake))


def test_only_age_matters_not_absolute_time(setup):
    model, s = setup
    later = replace(s, t0=s.t0 + 512, t_image=s.t_image + 512, t_hist=s.t_hist + 512)
    a, b = model(s), model(later)
    assert torch.allclose(a.center, b.center, atol=1e-5)


def test_masked_touch_is_ignored(setup):
    model, s = setup
    junk = torch.where(s.hist_mask[..., None], s.hist, torch.full_like(s.hist, 50.0))
    assert torch.allclose(model(s).center, model(replace(s, hist=junk)).center, atol=1e-6)


def test_initial_peaks_are_spread(setup):
    model, s = setup
    load = model(s).center[0, :, -1, T.LOAD]
    assert (load.diff() > 0.05).all()
