import pytest
import torch

from vtla_touch.losses import loss_touch
from vtla_touch.metrics import coverage, merge_peaks, mix_moments
from vtla_touch.types import D, Sample, SlowOutput

NARROW = ([0.5], [0.1], [1.0])
WIDE = ([2.75], [2.25], [1.0])
TWO = ([0.5, 5.0], [0.1, 0.1], [0.5, 0.5])


@pytest.mark.parametrize("peaks, want", [(NARROW, 504.87), (WIDE, 2.230), (TWO, -0.690)])
def test_loss_values_from_spec(peaks, want):
    c, w, p = (torch.tensor(x) for x in peaks)
    K = len(c)
    future = torch.tensor([0.5, 5.0]).view(2, 1, 1)
    got = loss_touch(future, torch.ones(2, 1, dtype=torch.bool), p.log().expand(2, K),
                     c.view(1, K, 1, 1).expand(2, -1, -1, -1), w.view(1, K, 1, 1).expand(2, -1, -1, -1))
    assert got.item() == pytest.approx(want, abs=0.006)


def test_masked_future_does_not_matter():
    torch.manual_seed(0)
    f, c, w = torch.randn(3, 5, D), torch.randn(3, 2, 5, D), torch.rand(3, 2, 5, D) + 0.1
    logp = torch.log_softmax(torch.randn(3, 2), -1)
    mask = torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool).expand(3, -1)
    f2 = f.clone()
    f2[:, 3:] = 99.0
    assert torch.equal(loss_touch(f, mask, logp, c, w), loss_touch(f2, mask, logp, c, w))


def test_coverage_is_honest_for_true_distribution():
    torch.manual_seed(0)
    n, H = 4000, 5
    pick = torch.rand(n) < 0.3
    mu = torch.where(pick, -2.0, 1.0).view(n, 1, 1)
    f = mu + 0.5 * torch.randn(n, H, D)
    logp = torch.tensor([0.3, 0.7]).log().expand(n, 2)
    c = torch.tensor([-2.0, 1.0]).view(1, 2, 1, 1).expand(n, 2, H, D)
    w = torch.full((n, 2, H, D), 0.5)
    z = torch.zeros(n)
    s = Sample(z, z, z, z, z, z, z, f, torch.ones(n, H, dtype=torch.bool), z, z, z, z)
    for q, (got, _) in coverage(s, SlowOutput(z, logp, c, w, z, z, z)).items():
        assert got == pytest.approx(q, abs=0.015)


def test_merge_peaks():
    p = torch.tensor([[0.3, 0.2, 0.495, 0.005]])
    c = torch.tensor([0.5, 0.52, 5.0, 2.0]).view(1, 4, 1).expand(1, 4, 3)
    w = torch.full((1, 4, 3), 0.1)
    m = merge_peaks(p.log(), c, w)
    assert sorted(m.prob[0].tolist()) == pytest.approx([0, 0.005, 0.495, 0.5], abs=1e-5)  # слабая компонента не сливается
    assert m.center[0, 0, 0].item() == pytest.approx(0.508, abs=1e-4)


def test_mix_moments():
    mean, var = mix_moments(torch.tensor([[0.5, 0.5]]).log(), torch.tensor([[0.0, 2.0]]), torch.tensor([[1.0, 1.0]]))
    assert mean.item() == pytest.approx(1.0) and var.item() == pytest.approx(2.0)
