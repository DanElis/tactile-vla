import numpy as np
import pytest
import torch

from vtla_touch.sim import dataset as ds
from vtla_touch.sim.world import KIND_ID, KINDS, World, make_objects

INPUTS = ["image", "t_image", "hist", "t_hist", "hist_mask", "plan", "t0"]


@pytest.fixture(scope="module")
def scene(cfg):
    rng = np.random.default_rng(0)
    obj = make_objects(cfg, rng, {k: 20 for k in KINDS}, 0)
    ep = ds.make_episodes(cfg, rng, obj)
    return ep, ds.record(cfg, ep, rng)


def cut(cfg, ep, rec, t0):
    n = len(ep)
    return ds.windows(cfg, ep, rec, t0, np.zeros((n, cfg["dims"]["IMG"])), np.zeros(n))


def test_load_matches_formula(cfg, scene):
    ep, _ = scene
    rec = ds.record(cfg, ep, np.random.default_rng(0), noise=False)
    want = ds.load_true(ep, ep.W[:, None], rec.t)
    assert np.abs(rec.touch[..., 1] - want).max() < 0.06   # один шаг физики при 50 Н/с


def test_slip_only_when_grip_too_small(cfg):
    w = World(cfg, W=[2.0, 2.0], mu=[0.5, 0.5])            # нужно 2 Н
    for _ in range(300):
        w.step(np.array([1.8, 2.2]), np.array([10.0, 10.0]))
    assert w.slip.tolist() == [True, False]
    assert w.shear[0] > 0 and w.shear[1] == 0


def test_changing_data_after_t0_does_not_change_input(cfg, scene):
    ep, rec = scene
    t0 = np.full(len(ep), 0.2)
    a = cut(cfg, ep, rec, t0)
    late = rec.t + ep.delay[:, None] > t0[:, None]          # ещё не пришло к t0
    touch, grip = rec.touch.copy(), rec.grip.copy()
    touch[late], grip[late] = 1e3, 1e3
    b = cut(cfg, ep, ds.Record(rec.t, touch, grip), t0)
    for name in INPUTS:
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert not torch.equal(a.future, b.future)


def test_times_and_masks(cfg):
    sp = ds.make_split(cfg, "train", 0)
    for s in (sp.pre, sp.post):
        assert (s.t_image <= s.t0).all()
        assert (s.t_hist <= s.t0[:, None]).all()
    assert not sp.pre.hist_mask.any()                       # до контакта касаний нет
    assert sp.pre.fut_mask.all()
    assert sp.post.hist_mask.any(1).float().mean() > 0.85
    late = sp.post.hist_mask.any(1)
    assert sp.post.hist_mask[late][:, -1].all()             # свежее измерение стоит последним


def test_future_is_on_the_grid(cfg, scene):
    """GT — это записанное касание в моменты t0 + DT*(1..H)."""
    ep, rec = scene
    s = cut(cfg, ep, rec, np.zeros(len(ep)))
    for i, h in [(0, 0), (30, 7), (77, 24)]:
        tq = cfg["dims"]["DT"] * (h + 1)
        want = [np.interp(tq, rec.t[i], rec.touch[i, :, d]) for d in range(4)]
        assert s.future[i, h].numpy() == pytest.approx(want, abs=1e-4)


def test_plan_does_not_reveal_weight(cfg, scene):
    ep, _ = scene
    other = ep.take(slice(None))
    other.W, other.margin = ep.W * 3, ep.margin * 2
    t = np.linspace(0, 0.5, 25)[None].repeat(len(ep), 0)
    assert np.array_equal(ds.plan_at(cfg, ep, t), ds.plan_at(cfg, other, t))


def test_splits_share_no_objects(cfg):
    ids = [set(ds.make_split(cfg, n, 0).pre.object_id.tolist()) for n in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_unseen_only_in_test(cfg):
    for name, want in [("train", False), ("val", False), ("test", True)]:
        s = ds.make_split(cfg, name, 0).pre
        assert bool((s.kind == KIND_ID["unseen"]).any()) is want


def test_opaque_image_does_not_reveal_level(cfg):
    """У непрозрачных картинка не меняется от наполнения, у прозрачных меняется."""
    rng = np.random.default_rng(0)
    cam = ds.Camera(cfg)
    for kind, seen in [("clear", True), ("noisy", True), ("opaque_binary", False), ("opaque_any", False)]:
        obj = make_objects(cfg, rng, {kind: 5}, 0)
        same = np.array_equal(cam.features(obj, np.zeros(5)), cam.features(obj, np.ones(5)))
        assert same is not seen
