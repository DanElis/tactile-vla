"""Энкодеры картинки и касания, код времени, обмен между ними."""
import torch
from torch import nn


def mlp(sizes, last=False):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    return nn.Sequential(*(layers if last else layers[:-1]))


class TimeCode(nn.Module):
    """Синусы и косинусы от возраста измерения (t0 - t), с. Периоды от 20 мс до 2 с."""

    def __init__(self, n_freqs, d):
        super().__init__()
        periods = torch.logspace(torch.log10(torch.tensor(0.02)), torch.log10(torch.tensor(2.0)), n_freqs)
        self.register_buffer("freq", 2 * torch.pi / periods)
        self.proj = nn.Linear(2 * n_freqs, d)

    def forward(self, age):
        x = age[..., None].float() * self.freq
        return self.proj(torch.cat([x.sin(), x.cos()], -1))


class ImageEncoder(nn.Module):
    def __init__(self, img_dim, d, n_tokens):
        super().__init__()
        self.net, self.n, self.d = mlp([img_dim, 2 * d, 2 * d, n_tokens * d]), n_tokens, d

    def forward(self, image, time_code):
        return self.net(image).view(-1, self.n, self.d) + time_code[:, None]


class TouchEncoder(nn.Module):
    """MLP по каждому измерению. Если касаний ещё нет — обучаемый токен «нет касания»."""

    def __init__(self, n_channels, d):
        super().__init__()
        self.net = mlp([n_channels, d, d])
        self.none = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, hist, mask, time_code):
        x = self.net(hist) + time_code
        empty = ~mask.any(1, keepdim=True)
        x = torch.cat([x, self.none.expand(len(x), 1, -1)], 1)
        return x, torch.cat([mask, empty], 1)


class Exchange(nn.Module):
    """Картинка читает касание, касание читает картинку. Остаточные связи."""

    def __init__(self, d, heads):
        super().__init__()
        self.ni, self.nt = nn.LayerNorm(d), nn.LayerNorm(d)
        self.i2t = nn.MultiheadAttention(d, heads, batch_first=True)
        self.t2i = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, img, touch, mask):
        i, t = self.ni(img), self.nt(touch)
        img2 = img + self.i2t(i, t, t, key_padding_mask=~mask, need_weights=False)[0]
        touch2 = touch + self.t2i(t, i, i, need_weights=False)[0]
        return img2, touch2
