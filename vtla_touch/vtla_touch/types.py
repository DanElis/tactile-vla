"""Форматы данных (разделы 2, 4 и 5 задания)."""
from dataclasses import dataclass, fields
from enum import Enum
from typing import Optional

import torch
from torch import Tensor

NORMAL, LOAD, SHEAR, VIB = 0, 1, 2, 3
CHANNELS = ["NORMAL", "LOAD", "SHEAR", "VIB"]
UNITS = ["Н", "Н", "мм", "усл. ед."]
D = len(CHANNELS)
A = 1


class _Batch:
    def map(self, fn):
        return type(self)(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def __getitem__(self, idx):
        return self.map(lambda x: x[idx])

    def __len__(self):
        return len(getattr(self, fields(self)[0].name))


@dataclass
class Sample(_Batch):
    # вход: всё известно к моменту t0
    image: Tensor      # [B, IMG]
    t_image: Tensor    # [B] время съёмки, с (float64)
    hist: Tensor       # [B, N_HIST, D]
    t_hist: Tensor     # [B, N_HIST] время съёмки, с (float64)
    hist_mask: Tensor  # [B, N_HIST] True, если измерение есть
    plan: Tensor       # [B, H, P], без силы сжатия
    t0: Tensor         # [B] (float64)
    # GT: записано после t0
    future: Tensor     # [B, H, D]
    fut_mask: Tensor   # [B, H]
    grip_gt: Tensor    # [B, H, A]
    # только для проверки, в модель НЕ подаётся
    object_id: Tensor  # [B]
    hidden: Tensor     # [B, 2] вес и трение
    kind: Tensor       # [B] номер типа предмета

    @staticmethod
    def cat(items):
        return Sample(**{f.name: torch.cat([getattr(s, f.name) for s in items]) for f in fields(Sample)})


@dataclass
class SlowOutput(_Batch):
    t0: Tensor      # [B]
    logp: Tensor    # [B, K]
    center: Tensor  # [B, K, H, D], нормированные единицы
    width: Tensor   # [B, K, H, D], > 0
    base: Tensor    # [B, K, H, A]; учится с этапа 2
    gain: Tensor    # [B, K, A, R]; учится с этапа 2
    plan: Tensor    # [B, H, P]


class Mode(Enum):
    ACT = "act"
    PROBE = "probe"
    REPLAN = "replan"


@dataclass
class Decision:
    mode: Mode
    grip: float
    lift_speed: Optional[float] = None
