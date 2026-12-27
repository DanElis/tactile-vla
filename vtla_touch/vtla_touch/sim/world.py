"""Физика подъёма предмета двумя пальцами и предметы, которые поднимают.

World шагает по 1 мс сразу для N сцен. Один и тот же World используется и для
записи показов (этап 1), и для замкнутого цикла (этап 2).
"""
from dataclasses import dataclass

import numpy as np

from ..types import D, LOAD, NORMAL, SHEAR, VIB

KINDS = ["clear", "opaque_binary", "opaque_any", "noisy", "rare", "unseen"]
KIND_ID = {k: i for i, k in enumerate(KINDS)}
N_LOOK = 3    # признаки внешнего вида, по которым типы отличаются на глаз
N_COLOR = 4   # цвет: ни на что не влияет


class World:
    """load(t) = min(load_rate * t, W); скольжение, если load > 2 * mu * grip."""

    def __init__(self, cfg, W, mu):
        self.c = cfg["sim"]
        self.W, self.mu = np.asarray(W, float), np.asarray(mu, float)
        n = len(self.W)
        self.grip, self.load, self.shear, self.pulse = (np.zeros(n) for _ in range(4))
        self.slip = np.zeros(n, bool)
        self.lifted = np.zeros(n, bool)

    def step(self, grip_cmd, load_rate):
        """grip_cmd — целевая сила, Н; load_rate — скорость роста нагрузки, Н/с."""
        c, dt = self.c, self.c["dt"]
        lim = c["grip_rate_max"] * dt
        self.grip = np.maximum(self.grip + np.clip(grip_cmd - self.grip, -lim, lim), 0.0)
        self.load = np.minimum(self.load + load_rate * dt, self.W)
        self.slip = self.load > 2 * self.mu * self.grip
        self.shear = self.shear + c["slip_speed"] * dt * self.slip
        off = (self.load >= self.W) & ~self.lifted
        lo, hi = c["vib_liftoff"]
        frac = np.clip(load_rate / c["load_rate"][1], 0, 1)
        self.pulse = self.pulse * np.exp(-dt / c["vib_decay"]) + off * (lo + (hi - lo) * frac)
        self.lifted |= off

    def touch(self):
        """Показания без шума датчика, [N, D]."""
        out = np.empty((len(self.W), D))
        out[:, NORMAL], out[:, LOAD], out[:, SHEAR] = self.grip, self.load, self.shear
        out[:, VIB] = self.pulse + self.c["vib_slip"] * self.slip
        return out


@dataclass
class Objects:
    """Постоянные свойства предметов; наполнение задаётся отдельно в каждом показе."""
    oid: np.ndarray
    kind: np.ndarray
    size: np.ndarray       # 0..1, видно
    mu: np.ndarray         # видно по фактуре
    jitter: np.ndarray     # невидимый множитель веса
    thickness: np.ndarray  # толщина стенки: у rare задаёт вес, у остальных 0
    look: np.ndarray       # [N, N_LOOK]
    color: np.ndarray      # [N, N_COLOR]

    def take(self, idx):
        return Objects(**{k: v[idx] for k, v in self.__dict__.items()})


# Центры внешнего вида. Номер типа в картинку не попадает, только эти признаки с разбросом.
_LOOK = {"clear": (0.0, 0.0, 0.0), "opaque_binary": (1.0, 0.0, 0.0), "opaque_any": (0.0, 1.0, 0.0),
         "noisy": (0.0, 0.0, 1.0), "rare": (1.0, 1.0, 0.0), "unseen": (-1.0, -1.0, 1.0)}


def make_objects(cfg, rng, counts, first_id):
    """counts: {тип: число предметов}."""
    o = cfg["objects"]
    kind = np.concatenate([np.full(n, KIND_ID[k]) for k, n in counts.items()]).astype(int)
    n = len(kind)
    look = np.stack([_LOOK[KINDS[k]] for k in kind]) + rng.normal(0, o["look_jitter"], (n, N_LOOK))
    thick = np.where(kind == KIND_ID["rare"], rng.uniform(0, 1, n), 0.0)
    return Objects(oid=first_id + np.arange(n), kind=kind, size=rng.uniform(0, 1, n),
                   mu=rng.uniform(*o["mu"], n), jitter=1 + rng.normal(0, o["weight_jitter"], n),
                   thickness=thick, look=look, color=rng.uniform(-1, 1, (n, N_COLOR)))


def sample_level(rng, kind):
    """Наполнение 0..1: у opaque_binary только пусто или полно."""
    level = rng.uniform(0, 1, len(kind))
    return np.where(kind == KIND_ID["opaque_binary"], (level > 0.5).astype(float), level)


def weight(cfg, obj, level):
    o = cfg["objects"]
    (ea, eb), (ca, cb) = o["empty_weight"], o["content_weight"]
    W = ea + eb * obj.size + level * (ca + cb * obj.size)
    W = np.where(obj.kind == KIND_ID["rare"], 0.5 + 5.0 * obj.thickness, W)
    W = np.where(obj.kind == KIND_ID["unseen"], 0.3 + 5.7 * level, W)
    return W * obj.jitter


class Camera:
    """Превращает видимые признаки в вектор-картинку. Матрицы одни на все выборки."""

    def __init__(self, cfg):
        rng = np.random.default_rng(cfg["dataset"]["render_seed"])
        self.noise = cfg["objects"]["image_noise"]
        self.mu_range = cfg["objects"]["mu"]
        n_in, n_out = 5 + N_LOOK + N_COLOR, cfg["dims"]["IMG"]
        self.A = rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_out))
        self.B = rng.normal(0, 2 / np.sqrt(n_in), (n_in, n_out))

    def features(self, obj, level):
        clear = np.isin(obj.kind, [KIND_ID["clear"], KIND_ID["noisy"]]).astype(float)
        mu = (obj.mu - self.mu_range[0]) / (self.mu_range[1] - self.mu_range[0])
        # уровень виден только сквозь прозрачные стенки
        return np.column_stack([clear, clear * level, obj.size, mu, obj.thickness, obj.look, obj.color])

    def shoot(self, obj, level, rng):
        f = self.features(obj, level)
        img = f @ self.A + 0.5 * np.tanh(f @ self.B)
        return img + rng.normal(0, self.noise, img.shape)
