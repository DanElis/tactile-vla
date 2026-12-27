"""Метрики прогноза: честность, NLL, пики."""
from dataclasses import dataclass

import torch

from .losses import touch_nll


def mix_cdf(x, logp, center, width):
    """Функция распределения смеси. x [B, ...], center/width [B, K, ...]."""
    p = logp.exp().view(*logp.shape, *[1] * (center.dim() - 2))
    return (p * torch.special.ndtr((x[:, None] - center) / width)).sum(1)


def mix_moments(logp, center, width):
    p = logp.exp().view(*logp.shape, *[1] * (center.dim() - 2))
    mean = (p * center).sum(1)
    var = (p * (width ** 2 + (center - mean[:, None]) ** 2)).sum(1)
    return mean, var


def coverage(s, out, levels=(0.5, 0.8, 0.9)):
    """Доля GT в центральном интервале: общая и по величинам касания."""
    u = mix_cdf(s.future, out.logp, out.center, out.width)[s.fut_mask]   # [n, D]
    res = {}
    for q in levels:
        inside = ((u - 0.5).abs() <= q / 2).float()
        res[q] = (inside.mean().item(), inside.mean(0).tolist())
    return res


def nll(s, out):
    """NLL траектории на одно число (tau = 1), нормированные единицы."""
    n = s.fut_mask.sum(1) * s.future.shape[-1]
    ok = n > 0
    return (touch_nll(s.future, s.fut_mask, out.logp, out.center, out.width)[ok] / n[ok]).mean().item()


@dataclass
class Peaks:
    prob: torch.Tensor     # [B, K] у слитого пика; лишние места — 0
    center: torch.Tensor   # [B, K, H]
    width: torch.Tensor    # [B, K, H]


def merge_peaks(logp, center, width, sep=2.0, dust=0.01):
    """Сливает компоненты, описывающие один исход. center, width [B, K, H] — одна величина.

    Две компоненты считаются разными, если хоть в один момент расходятся больше чем на sep
    общих сигм. Потере всё равно, одна компонента описывает исход или две одинаковые."""
    p = logp.exp()
    B, K, _ = center.shape
    pooled = ((width[:, :, None] ** 2 + width[:, None] ** 2) / 2).sqrt()
    dist = ((center[:, :, None] - center[:, None]).abs() / pooled).amax(-1)
    alive = p > dust
    link = (dist < sep) & alive[:, :, None] & alive[:, None]
    link |= torch.eye(K, dtype=torch.bool)
    for _ in range(K):                                       # транзитивное замыкание
        link = (link.float() @ link.float()) > 0
    leader = (link * torch.arange(K, 0, -1)).argmax(-1)      # наименьший номер в группе
    member = torch.nn.functional.one_hot(leader, K).float().transpose(1, 2)   # [B, группа, k]
    w = member * p[:, None]
    prob = w.sum(-1)
    w = w / prob[..., None].clamp(min=1e-12)
    mean = w @ center
    var = w @ (width ** 2 + center ** 2) - mean ** 2
    return Peaks(prob, mean, var.clamp(min=1e-12).sqrt())
