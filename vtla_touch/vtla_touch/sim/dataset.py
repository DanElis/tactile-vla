"""Запись показов и нарезка на окна t_pre / t_post.

Время внутри показа отсчитывается от контакта; общие часы = clock + это время.
"""
from dataclasses import dataclass

import numpy as np
import torch

from ..types import D, Sample
from .world import KIND_ID, KINDS, Camera, World, make_objects, sample_level, weight


@dataclass
class Episodes:
    obj: object
    level: np.ndarray
    W: np.ndarray
    rate: np.ndarray         # скорость роста нагрузки, Н/с
    lift_delay: np.ndarray   # от контакта до подъёма, с
    margin: np.ndarray       # запас, с которым сжимает оператор
    phase: np.ndarray        # сдвиг тактов датчика, целые мс
    delay: np.ndarray        # задержка датчика, с
    t_end: np.ndarray        # конец записи, с
    clock: np.ndarray        # общие часы в момент контакта, с

    def take(self, idx):
        return Episodes(**{k: v.take(idx) if k == "obj" else v[idx] for k, v in self.__dict__.items()})

    def __len__(self):
        return len(self.W)


def make_episodes(cfg, rng, obj):
    s, n = cfg["sim"], len(obj.oid)
    level = sample_level(rng, obj.kind)
    op = cfg["operator"]
    return Episodes(obj=obj, level=level, W=weight(cfg, obj, level),
                    rate=rng.uniform(*s["load_rate"], n), lift_delay=rng.uniform(*s["lift_delay"], n),
                    margin=op["margin"] * (1 + rng.normal(0, op["margin_std"], n)),
                    phase=rng.integers(0, 1000 // s["touch_hz"], n), delay=rng.uniform(*s["touch_delay"], n),
                    t_end=rng.uniform(*s["record_after"], n), clock=rng.uniform(0, 1000, n))


@dataclass
class Record:
    """Что записали датчики. t — время съёмки от контакта, с."""
    t: np.ndarray      # [N, T]
    touch: np.ndarray  # [N, T, D]
    grip: np.ndarray   # [N, T] заданная сила сжатия


def record(cfg, ep, rng, noise=True, chunk=4000):
    s = cfg["sim"]
    pre = int(round(s["pre_time"] / s["dt"]))
    # запас на интерполяцию последнего момента
    total = pre + int(round(s["record_after"][1] / s["dt"])) + 2 * 1000 // s["touch_hz"]
    every = 1000 // s["touch_hz"]
    ticks = np.arange(total // every)
    t = (ep.phase[:, None] + ticks[None] * every - pre) * s["dt"]
    n = len(ep)
    touch = np.empty((n, len(ticks), D), np.float32)
    grip = np.empty((n, len(ticks)), np.float32)
    for a in range(0, n, chunk):
        e = ep.take(slice(a, a + chunk))
        w = World(cfg, e.W, e.obj.mu)
        need = e.W / (2 * e.obj.mu)
        target = e.margin * need + cfg["operator"]["grip_min"]
        rows = np.arange(len(e))
        for i in range(total):
            tau = (i - pre) * s["dt"]
            hit = (i - e.phase) % every == 0
            if hit.any() and i >= e.phase.min():
                r = rows[hit & (i >= e.phase)]
                k = (i - e.phase[r]) // every
                ok = k < len(ticks)
                touch[a + r[ok], k[ok]] = w.touch()[r[ok]]
                grip[a + r[ok], k[ok]] = w.grip[r[ok]]
            w.step(target * (tau >= 0), e.rate * (tau >= e.lift_delay))
    if noise:
        sigma = np.asarray(s["sensor_noise"]) * np.where(
            ep.obj.kind == KIND_ID["noisy"], s["noisy_factor"], 1.0)[:, None]
        touch += (rng.normal(size=touch.shape) * sigma[:, None]).astype(np.float32)
    return Record(t, touch, grip)


def plan_at(cfg, ep, t):
    """План руки в моменты t [N, H]: скорость, высота, время от контакта. Силы сжатия нет."""
    s = cfg["sim"]
    speed = (ep.rate / s["stiffness"])[:, None]              # м/с
    lift = np.maximum(t - ep.lift_delay[:, None], 0)
    top = s["load_rate"][1] / s["stiffness"]
    # делители приводят величины к порядку 1
    return np.stack([speed * (lift > 0) / top, speed * lift / (0.1 * top), np.clip(t, 0, 0.5) / 0.5], -1)


def load_true(ep, W, t):
    """Нагрузка по формуле, без шума. Нужна для «настоящих» исходов; сверена с World в тестах.

    W и t приводятся друг к другу: [N, 1] и [N, T] или [N, S] и [N, 1]."""
    return np.minimum(ep.rate[:, None] * np.maximum(t - ep.lift_delay[:, None], 0), W)


def interp_rows(t, x, tq):
    """Линейная интерполяция по строкам: t [N, T] с постоянным шагом, x [N, T, C], tq [N, Q]."""
    step = t[:, 1:2] - t[:, :1]
    pos = np.clip((tq - t[:, :1]) / step, 0, t.shape[1] - 1.000001)
    i = pos.astype(int)
    w = (pos - i)[..., None]
    row = np.arange(len(t))[:, None]
    return x[row, i] * (1 - w) + x[row, i + 1] * w


def windows(cfg, ep, rec, t0, image, image_age):
    """Окна в моменты t0 [N] (от контакта). В истории только то, что уже пришло к t0."""
    dm, s = cfg["dims"], cfg["sim"]
    n = len(ep)
    grid = t0[:, None] + dm["DT"] * np.arange(1, dm["H"] + 1)
    usable = (rec.t + ep.delay[:, None] <= t0[:, None]) & (rec.t >= 0)   # до контакта касания нет
    last = np.where(usable.any(1), usable.shape[1] - 1 - usable[:, ::-1].argmax(1), -1)
    idx = last[:, None] - np.arange(dm["N_HIST"] - 1, -1, -1)
    row = np.arange(n)[:, None]
    mask = (idx >= 0) & usable[row, np.maximum(idx, 0)]
    idx = np.where(mask, idx, 0)
    hist = np.where(mask[..., None], rec.touch[row, idx], 0.0)
    t_hist = np.where(mask, rec.t[row, idx], t0[:, None])
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    f64 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
    return Sample(
        image=f32(image), t_image=f64(ep.clock + t0 - image_age), hist=f32(hist),
        t_hist=f64(ep.clock[:, None] + t_hist), hist_mask=torch.as_tensor(mask),
        plan=f32(plan_at(cfg, ep, grid)), t0=f64(ep.clock + t0),
        future=f32(interp_rows(rec.t, rec.touch, grid)),
        fut_mask=torch.as_tensor(grid <= ep.t_end[:, None]),
        grip_gt=f32(interp_rows(rec.t, rec.grip[..., None], grid)),
        object_id=torch.as_tensor(ep.obj.oid), hidden=f32(np.column_stack([ep.W, ep.obj.mu])),
        kind=torch.as_tensor(ep.obj.kind))


@dataclass
class Split:
    ep: Episodes
    pre: Sample    # перед контактом: видна только картинка
    post: Sample   # через 50–400 мс: касания уже есть
    t_pre: np.ndarray


def make_split(cfg, name, seed):
    """name: train | val | test. Предметы у выборок разные, деление по object_id."""
    ds = cfg["dataset"]
    order = ["train", "val", "test"].index(name)
    rng = np.random.default_rng([seed, order])
    counts = {k: ds[f"{name}_objects"] for k in ds["types"]}
    if name == "train" and "rare" in counts:
        counts["rare"] = ds["rare_objects"]
    if name == "test":
        counts["unseen"] = ds["test_objects"]
    obj = make_objects(cfg, rng, counts, first_id=order * 1_000_000)
    rep = np.full(len(obj.oid), ds[f"{name}_episodes"])
    if name == "train":
        rep[obj.kind == KIND_ID["rare"]] = ds["rare_episodes"]
    ep = make_episodes(cfg, rng, obj.take(np.repeat(np.arange(len(rep)), rep)))
    rec = record(cfg, ep, rng)
    cam, n = Camera(cfg), len(ep)
    t_pre = -rng.uniform(*ds["pre_lead"], n)
    t_post = t_pre + rng.uniform(*ds["post_delta"], n)
    make = lambda t: windows(cfg, ep, rec, t, cam.shoot(ep.obj, ep.level, rng),
                             rng.uniform(*cfg["sim"]["image_age"], n))
    return Split(ep, make(t_pre), make(t_post), t_pre)


@dataclass
class Norm:
    """Стандартные отклонения величин касания по обучающей выборке."""
    std: torch.Tensor  # [D]

    @staticmethod
    def fit(sample):
        return Norm(sample.future[sample.fut_mask].std(0))

    def apply(self, s):
        return Sample(**{**s.__dict__, "hist": s.hist / self.std, "future": s.future / self.std})


def kind_mask(sample, name):
    return sample.kind == KIND_ID[name]


__all__ = ["make_split", "Norm", "KINDS", "kind_mask", "record", "windows", "make_episodes", "load_true"]
