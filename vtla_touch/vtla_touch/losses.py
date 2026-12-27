"""Функции потерь (раздел 6). loss_rule появится на этапе 2."""
import math

import torch

LOG_2PI = math.log(2 * math.pi)


def log_normal(x, mu, s):
    return -0.5 * ((x - mu) / s) ** 2 - torch.log(s) - 0.5 * LOG_2PI


def peak_ll(future, fut_mask, center, width):
    """Сумма log N по моментам и величинам для каждого пика -> [B, K]."""
    ll = log_normal(future[:, None], center, width)
    return (ll * fut_mask[:, None, :, None]).sum((2, 3))


def touch_nll(future, fut_mask, logp, center, width, tau=1.0):
    """-log p(касание) для каждого примера [B]. tau смягчает зависимость соседних моментов."""
    return -torch.logsumexp(logp + peak_ll(future, fut_mask, center, width) / tau, -1)


def loss_touch(future, fut_mask, logp, center, width, tau=1.0):
    return touch_nll(future, fut_mask, logp, center, width, tau).mean()
