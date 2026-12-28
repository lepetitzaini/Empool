"""Two-sided coupled margins, conditioning and training compatibility."""
from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from Lefschetz.Lifting import simplicial_complex
from Lefschetz.Model import EmpoolLayer
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.Scorer import Scorer, _bounded_margin
from Lefschetz.Training import Config, _check_experiment


@pytest.mark.unit
@pytest.mark.parametrize("low,high", [(-4., 4.), (-2., 4.), (-2., 2.)])
def test_two_softpluses_and_derivative(low, high):
    r = torch.linspace(-12, 12, 49, dtype=torch.double, requires_grad=True)
    rho = _bounded_margin(r, low, high)
    expected = low + F.softplus(r - low) - F.softplus(r - high)
    torch.testing.assert_close(rho, expected, atol=1e-13, rtol=1e-13)
    derivative, = torch.autograd.grad(rho.sum(), r)
    torch.testing.assert_close(derivative, torch.sigmoid(r - low) - torch.sigmoid(r - high))
    assert (derivative > 0).all()


@pytest.mark.unit
def test_extreme_logits_keep_limits_and_tail_gradients():
    r = torch.tensor([-1e20, -25., 25., 1e20], requires_grad=True)
    rho = _bounded_margin(r, -2., 4.)
    torch.testing.assert_close(rho, torch.tensor([-2., -2., 4., 4.]))
    rho.sum().backward()
    assert torch.isfinite(r.grad).all()
    assert (r.grad[1:3] > 0).all()


@pytest.mark.unit
@pytest.mark.parametrize("low,high,merge", [(-4., 4., 0.), (-2., 4., 0.), (-2., 2., 1.5), (-2., 4., -1.99)])
def test_initial_margin_and_endpoint_reference(low, high, merge):
    cx, _ = simplicial_complex([[0, 1, 2], [1, 2, 3]])
    h = [torch.randn(n, 3) for n in cx.num_cells]
    scorer = Scorer(2, 3, gap=high, min_margin=low, merge=merge)
    for k in (1, 2):
        graph = PairingGraph.build(cx, k)
        x, y = graph.ends.T
        if k == 2:
            assert (y < 0).any() and (y >= 0).any()
        a, b = scorer(k, graph, h)
        assert a.count_nonzero() == 0
        torch.testing.assert_close(b, torch.full_like(b, merge), atol=3e-7, rtol=1e-6)
        with torch.no_grad():
            scorer.root[k - 1].weight.fill_(1.)
        a, b = scorer(k, graph, h)
        smaller = torch.minimum(a[x], a[torch.where(y < 0, x, y)])
        torch.testing.assert_close(b - smaller, torch.full_like(b, merge), atol=1e-6, rtol=1e-6)


@pytest.mark.unit
def test_span_preserves_the_bounded_margin_on_interior_and_ground_links():
    # Two graphs. Last link is grounded, with the same safe endpoint index twice.
    a = torch.tensor([4., -60., -40., 2., -45.], dtype=torch.double, requires_grad=True)
    graph = torch.tensor([0, 0, 0, 1, 1])
    x, y = torch.tensor([0, 1, 4]), torch.tensor([1, 2, 4])
    r = torch.tensor([-3., 1., 2.], dtype=torch.double, requires_grad=True)
    rho = _bounded_margin(r, -2., 4.)
    b = torch.minimum(a[x], a[y]) + rho
    layer = EmpoolLayer(2, 3, min_margin=-2., gap=4., span=30.)
    roots, links = layer.sampler._condition(a, b, graph, x, y, 2)
    observed = links - torch.minimum(roots[x], roots[y])
    torch.testing.assert_close(observed, rho)
    da, dr = torch.autograd.grad(observed.sum(), (a, r))
    torch.testing.assert_close(da, torch.zeros_like(a))
    torch.testing.assert_close(dr, torch.sigmoid(r + 2.) - torch.sigmoid(r - 4.))
    legacy = EmpoolLayer(2, 3, gap=4., span=30.)
    _, old_links = legacy.sampler._condition(a, b, graph, x, y, 2)
    torch.testing.assert_close(old_links, b - a[[0, 0, 3]])


@pytest.mark.unit
@pytest.mark.parametrize("kwargs", [
    dict(min_margin=0), dict(min_margin=-2, merge=-3), dict(min_margin=-2, gap=None),
    dict(min_margin=-2, merge=4), dict(min_margin=float("-inf")), dict(min_margin=-2, gap=float("nan")),
    dict(min_margin=False), dict(min_margin=-2, score_mode="independent"),
])
def test_invalid_bounds(kwargs):
    with pytest.raises(ValueError, match="min_margin"):
        Scorer(2, 3, **kwargs)
    with pytest.raises(ValueError, match="min_margin"):
        Config(**kwargs)


@pytest.mark.unit
def test_bound_is_opt_in_and_part_of_checkpoint_identity():
    original = Config()
    old = asdict(original)
    del old["min_margin"]
    _check_experiment(original, old)
    bounded = Config.from_file(overrides=["gap=4.0", "min_margin=-2.0"])
    assert bounded.min_margin == -2.
    assert len({cfg.run_name() for cfg in (original, bounded, bounded.replace(min_margin=-4.))}) == 3
    with pytest.raises(ValueError, match="min_margin"):
        _check_experiment(bounded, old)
    with pytest.raises(ValueError, match="min_margin"):
        _check_experiment(original, asdict(bounded))
