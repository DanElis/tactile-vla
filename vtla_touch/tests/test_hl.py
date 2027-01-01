"""H–L protocol and unit conversions."""
import torch

from vtla_touch.stage1.analysis import fg, hl
from vtla_touch.stage1.protocol import HORIZON


def test_normalization_and_scoring():
    y = torch.arange(3 * HORIZON * 6).float().reshape(3, HORIZON, 6)
    y[:, 0] = 0
    offset, scale = y.mean((0, 1)), y.std((0, 1), correction=0)
    for plan in hl.PLANS:
        center, spread = hl.target_stats(plan, y, offset, scale)
        if plan in ("H", "K"):
            torch.testing.assert_close(center, y.mean(0))
            torch.testing.assert_close(spread, y.std(0, correction=0).clamp_min(1e-4))
        else:
            assert center is offset and spread is scale
        mu = torch.stack([y, -y], 1) / 100
        sd = torch.ones_like(mu)
        logp = torch.zeros(3, 2).log_softmax(1)
        model = hl.ForScoring(lambda: (logp, mu, sd), offset, scale, center, spread)
        p, m, s = model()
        torch.testing.assert_close(p, logp)
        torch.testing.assert_close(m * scale + offset, mu.double() * spread + center)
        torch.testing.assert_close(s * scale, sd.double() * spread)


def test_wta_schedules():
    for k in (2, 6):
        distance = torch.arange(k, dtype=torch.float32).flip(0)[None].requires_grad_()
        counts = []
        for epoch in range(1, hl.WARMUP + 1):
            weights = hl.assignment("I", distance, epoch)
            torch.testing.assert_close(weights.sum(1), torch.ones(1))
            counts.append(int((weights > 0).sum()))
        assert counts == [n for n in range(k, 0, -1) for _ in range(30 // k)]
        assert weights[0, -1] == 1
        for plan in ("J", "K"):
            first = hl.assignment(plan, distance, 1)
            last = hl.assignment(plan, distance, hl.WARMUP)
            torch.testing.assert_close(first, (-distance).softmax(1))
            assert not first.requires_grad and last[0, -1] > first[0, -1]


def test_warmup_and_fitting():
    y = torch.zeros(2, HORIZON, 6)
    mu = torch.stack([y + .1, y + .5], 1).requires_grad_()
    sd = torch.ones_like(mu, requires_grad=True)
    logp = torch.zeros(2, 2, requires_grad=True).log_softmax(1)
    params = logp, mu, sd
    nll = fg.objective(y, params, 1.)
    for plan in ("I", "J", "K"):
        loss = hl.objective(plan, 30, y, params)
        gp, gm, gs = torch.autograd.grad(loss, params, allow_unused=True)
        assert gp is None and gs is None and gm.abs().sum() > 0
        torch.testing.assert_close(hl.objective(plan, 31, y, params), nll)
    torch.testing.assert_close(hl.objective("H", 1, y, params), nll)


def test_balance_is_batch_level_and_does_not_require_six_modes():
    collapsed = torch.tensor([[10., 0.]]).log_softmax(1)
    assert hl.balance(collapsed) > .6
    assert hl.balance(torch.cat([collapsed, collapsed.flip(1)])) < 1e-6
    assert hl.balance(torch.tensor([[0., 0., -50., -50., -50., -50.]]).log_softmax(1)) < 1e-6
    y = torch.zeros(1, HORIZON, 6)
    mu = y[:, None].expand(-1, 2, -1, -1)
    params = collapsed, mu, torch.ones_like(mu)
    assert hl.objective("L", 60, y, params) > fg.objective(y, params, 1.)
