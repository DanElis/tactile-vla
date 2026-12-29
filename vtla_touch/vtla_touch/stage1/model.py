"""Stage 1 only. A compact encoder trained from scratch, shared across tasks."""
import torch
from torch import nn
from torch.nn import functional as F

from ..model.encoders import Exchange, TimeCode, TouchEncoder
from .protocol import HORIZON


class Forecaster(nn.Module):
    def __init__(self, k, d=64):
        super().__init__()
        self.k = k
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 5, 2, 2), nn.GELU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GELU(),
            nn.Conv2d(48, d, 3, 2, 1), nn.GELU(), nn.AvgPool2d(3))
        self.position = nn.Parameter(0.02 * torch.randn(1, 24, d))
        self.time = TimeCode(8, d)
        self.touch = TouchEncoder(6, d)
        self.fusion = Exchange(d, 4)
        self.language = nn.Embedding(257, 32, padding_idx=0)
        self.words = nn.Conv1d(32, d, 5, padding=2)
        self.core = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, 2 * d),
                                  nn.GELU(), nn.Linear(2 * d, d))
        self.head = nn.Linear(d, k * (1 + 12 * HORIZON))

    def forward(self, rgb, tokens, hist, age, mask):
        b = len(rgb)
        visual = self.vision(rgb.flatten(0, 1)).flatten(2).transpose(1, 2)
        visual = visual.reshape(b, 24, -1) + self.position
        tactile, valid = self.touch(hist, mask, self.time(age))
        visual, tactile = self.fusion(visual, tactile, valid)
        pooled = (tactile * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        words = self.words(self.language(tokens).transpose(1, 2))
        command = words.masked_fill(tokens[:, None] == 0, -torch.inf).amax(-1)
        features = self.core(torch.cat([visual.mean(1), pooled, command], dim=-1))
        raw = self.head(features).reshape(b, self.k, -1)
        logp = raw[:, :, 0].log_softmax(1)
        mu, scale = raw[:, :, 1:].reshape(b, self.k, 2, HORIZON, 6).unbind(2)
        return logp, mu, F.softplus(scale) + 0.01
