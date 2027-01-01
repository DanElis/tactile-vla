"""Verify the temperature affects only component likelihoods during training."""
import torch

from vtla_touch.losses import log_normal, loss_touch
from vtla_touch.stage1.analysis.fg import PLANS, objective, schedule
from vtla_touch.stage1.protocol import HORIZON
from vtla_touch.stage1.run import EPOCHS


def test_schedules():
    assert len(PLANS) == 6
    for start in (6, 60, 360):
        assert PLANS[f"F{start}"] == [start] * EPOCHS
        curve = PLANS[f"G{start}"]
        assert curve[0] == start and len(curve) == EPOCHS
        assert all(a > b for a, b in zip(curve[:44], curve[1:45]))
        assert curve[44:] == [1.] * 16
    assert schedule("G", 1) == [1.] * EPOCHS


def test_tempered_trajectory_loss_and_gradient():
    y = torch.zeros(1, HORIZON, 6, dtype=torch.double)
    mu = torch.stack((y, y + .2), dim=1)
    sd = torch.ones_like(mu)
    logits = torch.tensor([[.3, -.7]], dtype=y.dtype, requires_grad=True)
    logp = logits.log_softmax(1)
    params = (logp, mu, sd)
    dim = y.numel()
    original = loss_touch(y, torch.ones_like(y[..., 0]), *params) / dim
    torch.testing.assert_close(objective(y, params, 1.), original)
    ll = log_normal(y[:, None], mu, sd).sum((2, 3))
    expected = logp + ll / 60
    loss = objective(y, params, 60)
    torch.testing.assert_close(loss, -expected.logsumexp(1).mean() / dim)
    grad, = torch.autograd.grad(loss, logits)
    torch.testing.assert_close(grad, (logp.exp() - expected.softmax(1)) / dim)
