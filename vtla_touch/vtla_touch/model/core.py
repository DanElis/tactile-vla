"""Ядро медленной ветки. На этапе 5 MLP заменяется готовой VLA с тем же интерфейсом."""
import torch
from torch import nn

from .encoders import mlp


class Core(nn.Module):
    d_out: int

    def forward(self, img_tokens, touch_tokens, plan, touch_mask):
        """-> h [B, d_out]"""
        raise NotImplementedError


class MLPCore(Core):
    def __init__(self, d, n_img_tokens, plan_dim, hidden, layers):
        super().__init__()
        self.net = mlp([d * (n_img_tokens + 1) + plan_dim] + [hidden] * layers, last=True)
        self.d_out = hidden

    def forward(self, img_tokens, touch_tokens, plan, touch_mask):
        m = touch_mask[..., None].float()
        touch = (touch_tokens * m).sum(1) / m.sum(1).clamp(min=1)
        return self.net(torch.cat([img_tokens.flatten(1), touch, plan.flatten(1)], -1))
