"""Медленная ветка: картинка + история касаний + план -> распределение касания."""
import torch
from torch import nn
from torch.nn import functional as F

from .. import types as T
from .core import MLPCore
from .encoders import Exchange, ImageEncoder, TimeCode, TouchEncoder


class SlowModel(nn.Module):
    """Все величины касания на входе и выходе — в нормированных единицах."""

    def __init__(self, cfg):
        super().__init__()
        dm, m = cfg["dims"], cfg["model"]
        self.K, self.H = dm["K"], dm["H"]
        self.R, d = len(m["rule_channels"]), m["d"]
        self.width_min = m["width_min"]
        self.time = TimeCode(m["n_time_freqs"], d)
        self.image = ImageEncoder(dm["IMG"], d, m["n_img_tokens"])
        self.touch = TouchEncoder(T.D, d)
        self.exchange = Exchange(d, m["n_heads"])
        self.core = MLPCore(d, m["n_img_tokens"], self.H * dm["P"], m["core_hidden"], m["core_layers"])
        h, KH = self.core.d_out, self.K * self.H
        self.head_logp = nn.Linear(h, self.K)
        self.head_center = nn.Linear(h, KH * T.D)
        self.head_width = nn.Linear(h, KH * T.D)
        self.head_base = nn.Linear(h, KH * T.A)                  # учатся с этапа 2
        self.head_gain = nn.Linear(h, self.K * T.A * self.R)
        for head in (self.head_logp, self.head_center, self.head_width):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    @torch.no_grad()
    def init_peaks(self, future):
        """Начальные центры — средние по K квантильным группам нагрузки в конце прогноза.

        future [N, H, D] без пропусков, нормированное."""
        order = future[:, -5:, T.LOAD].mean(1).argsort()
        groups = [future[g] for g in order.chunk(self.K)]
        center = torch.stack([g.mean(0) for g in groups])
        width = torch.stack([g.std(0) for g in groups]).clamp(min=2 * self.width_min) - self.width_min
        self.head_center.bias.copy_(center.flatten())
        self.head_width.bias.copy_(torch.log(torch.expm1(width)).flatten())   # обратная к softplus

    def forward(self, s: T.Sample) -> T.SlowOutput:
        """Читает только вход: GT, object_id, hidden и kind здесь не используются."""
        img = self.image(s.image, self.time(s.t0 - s.t_image))
        touch, mask = self.touch(s.hist, s.hist_mask, self.time(s.t0[:, None] - s.t_hist))
        img, touch = self.exchange(img, touch, mask)
        h = self.core(img, touch, s.plan, mask)
        B, K, H = len(h), self.K, self.H
        return T.SlowOutput(
            t0=s.t0,
            logp=F.log_softmax(self.head_logp(h), -1),
            center=self.head_center(h).view(B, K, H, T.D),
            width=F.softplus(self.head_width(h)).view(B, K, H, T.D) + self.width_min,
            base=self.head_base(h).view(B, K, H, T.A),
            gain=self.head_gain(h).view(B, K, T.A, self.R),
            plan=s.plan)
