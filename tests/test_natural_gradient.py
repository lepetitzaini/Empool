"""Matrix-free NG against dense small-problem references and nonlinear guards."""
from dataclasses import replace

import pytest
import torch

from Lefschetz.Fisher import FisherMetric
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler, _Blocks
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.NaturalGradient import (NaturalGradientOptions, ProjectedFisherOperator,
                                       conjugate_gradient, solve_natural_gradient)
from Lefschetz.ScoreReplay import ScoreReplay
from Lefschetz.Scorer import Scorer


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.cuda,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
]


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_cg8_matches_dense_spd_and_skips_zero(device):
    gen = torch.Generator(device=device).manual_seed(301)
    a = torch.randn(5, 5, dtype=torch.float64, device=device, generator=gen)
    matrix = a.T @ a + torch.eye(5, dtype=a.dtype, device=device) * 0.4
    rhs = torch.randn(5, dtype=a.dtype, device=device, generator=gen)
    result = conjugate_gradient(lambda z: matrix @ z, rhs)
    torch.testing.assert_close(result.solution, torch.linalg.solve(matrix, rhs), atol=1e-9, rtol=1e-8)
    assert 0 < int(result.iterations) <= 8
    assert not bool(result.breakdown)
    assert float(result.relative_residual) < 1e-8

    def unexpected(_):
        pytest.fail("zero RHS should skip all CG operator work")

    zero = conjugate_gradient(unexpected, torch.zeros_like(rhs))
    assert int(zero.iterations) == 0
    assert not bool(zero.breakdown)
    torch.testing.assert_close(zero.solution, torch.zeros_like(rhs))
    failed = conjugate_gradient(lambda z: -z, rhs)
    assert bool(failed.breakdown)
    assert int(failed.iterations) == 0
    torch.testing.assert_close(failed.solution, torch.zeros_like(rhs))


def _real_replay(device):
    # Two original graphs, with dual and primal levels. The scorer's
    # independent mode has a small parameter count and a nonlinear ground
    # endpoint, permitting explicit dense Jacobian comparison in tests only.
    cx = MuLefschetzComplex.disjoint_union([
        simplicial_complex([[0, 1, 2], [1, 2, 3]])[0],
        simplicial_complex([[0, 1, 2]])[0],
    ]).to(device)
    gen = torch.Generator(device=device).manual_seed(171)
    scorer = Scorer(2, 2, gap=None, score_mode="independent").to(device).double()
    with torch.no_grad():
        for p in scorer.parameters():
            p.copy_(0.2 * torch.randn(p.shape, device=device, dtype=p.dtype, generator=gen))
    h = [torch.randn(n, 2, device=device, dtype=torch.float64, generator=gen) for n in cx.num_cells]
    sampler = MatchingSampler(gap=None, span=None, block_layout="component", fallback=None)
    sample = sampler(cx, scorer.bind(h), mode="map", probabilities=False, capture_replay=True)
    levels = [lv.conditional_scores for lv in sample.levels.values() if lv.conditional_scores is not None]
    return ScoreReplay(scorer, sampler, h, levels, cx.num_graphs)


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["full", "diagonal"])
def test_pullback_mean_scaling_and_dense_step(device, mode):
    replay = _real_replay(device)
    options = NaturalGradientOptions(step_size=0.03, cg_iterations=24, cg_rtol=1e-12,
                                     parameter_damping=0.05, score_cap=1000.0, fisher_mode=mode)
    op = ProjectedFisherOperator(replay, options)
    primal = op.pack(op.params)
    # A conventional dense Jacobian is allowed only in this small test.
    jac = torch.autograd.functional.jacobian(lambda x: replay.scores(op.unpack(x)),
                                             primal, vectorize=False)
    actions = []
    for metric in op.metrics:
        eye = torch.eye(metric.size, device=device, dtype=primal.dtype)
        covariance = torch.stack([metric.matvec(col) for col in eye], dim=1)
        projector = torch.stack([metric.project(col) for col in eye], dim=1)
        actions.append(projector @ (covariance + options.score_damping * eye) @ projector)
    score_matrix = torch.block_diag(*actions)
    dense = jac.T @ score_matrix @ jac / replay.num_graphs
    dense += options.parameter_damping * torch.eye(primal.numel(), device=device, dtype=primal.dtype)
    z = torch.linspace(-0.8, 0.9, primal.numel(), device=device, dtype=primal.dtype)
    torch.testing.assert_close(op.matvec(z), dense @ z, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(op.jvp(z), jac @ z, atol=1e-9, rtol=1e-8)
    cotangent = torch.linspace(-1.0, 1.0, replay.size, device=device, dtype=primal.dtype)
    torch.testing.assert_close(op.vjp(cotangent), jac.T @ cotangent, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(op.score_action(torch.ones_like(cotangent)),
                               torch.zeros_like(cotangent), atol=1e-10, rtol=0)
    assert float(z @ op.matvec(z)) > 0

    # g is a mean-loss gradient: no second division by the batch size.
    gradient = jac.T @ cotangent / replay.num_graphs
    expected = torch.linalg.solve(dense, -options.step_size * gradient)
    before = {k: v.clone() for k, v in replay.parameters().items()}
    result = solve_natural_gradient(replay, op.unpack(gradient), options)
    assert result.accepted
    assert result.step_scale == 1.0
    assert 0 < result.cg_iterations <= options.cg_iterations
    torch.testing.assert_close(op.pack(result.delta), expected, atol=1e-8, rtol=1e-6)
    assert result.actual_score_change <= options.score_cap
    for name, p in replay.parameters().items():
        torch.testing.assert_close(p, before[name])
    assert all(p.grad is None for p in replay.scorer.parameters())


class _QuadraticReplay:
    """One real two-option forest Fisher with an intentionally curved score map.

    s(p) = (p^2, -p^2) makes a first-order score cap insufficient.
    Ground and root options are distinct coordinates on a singleton.
    """

    def __init__(self, device):
        self.p = torch.tensor([0.1], device=device, dtype=torch.float64, requires_grad=True)
        self.size = 2
        self.num_graphs = 1
        self.fisher_builds = 0

    def parameters(self):
        return {"p": self.p.detach()}

    def scores(self, params):
        p = params["p"].square()
        return torch.cat((p, -p))

    def observed_scores(self):
        return self.scores(self.parameters())

    def split(self, vector):
        return (vector,)

    def fisher_metrics(self, **options):
        self.fisher_builds += 1
        device = self.p.device
        count = torch.ones(1, device=device, dtype=torch.long)
        e = torch.zeros(1, device=device, dtype=torch.long)
        blocks = _Blocks.for_links(count, count.cpu(), e, e, e, False)
        s = self.observed_scores()
        return (FisherMetric.from_blocks(blocks, s[:1], s[1:], e, e, e.bool(), **options),)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_actual_score_safeguard_backtracks_without_mutation(device):
    replay = _QuadraticReplay(device)
    opts = NaturalGradientOptions(step_size=1.0, score_cap=0.1)
    grads = {"p": -torch.ones_like(replay.p)}
    before = replay.p.detach().clone()
    result = solve_natural_gradient(replay, grads, opts)
    assert result.accepted
    assert result.backtracks > 0
    assert result.step_scale < 1
    assert replay.fisher_builds == 1
    assert 0 < result.linearized_score_change <= opts.score_cap
    after_scores = replay.scores({"p": before + result.delta["p"]})
    actual = (after_scores - replay.observed_scores()).abs().max()
    torch.testing.assert_close(actual, actual.new_tensor(result.actual_score_change))
    assert float(actual) <= opts.score_cap
    assert float(result.delta["p"]) > 0
    torch.testing.assert_close(replay.p, before)

    rejected = solve_natural_gradient(replay, grads, replace(opts, max_backtracks=0))
    assert rejected.status == "cap_rejected"
    assert not rejected.accepted
    torch.testing.assert_close(rejected.delta["p"], torch.zeros_like(before))
    torch.testing.assert_close(replay.p, before)
    assert replay.p.grad is None


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_zero_missing_and_nonfinite_gradients_skip_fisher(device):
    replay = _QuadraticReplay(device)
    for grads in ({}, {"p": None}, {"p": torch.zeros_like(replay.p)}):
        result = solve_natural_gradient(replay, grads)
        assert result.status == "zero_gradient"
        assert result.cg_iterations == 0
        torch.testing.assert_close(result.delta["p"], torch.zeros_like(replay.p))
    result = solve_natural_gradient(replay, {"p": torch.full_like(replay.p, float("nan"))})
    assert result.status == "nonfinite_gradient"
    assert replay.fisher_builds == 0

    class EmptyReplay(_QuadraticReplay):
        def __init__(self, device):
            super().__init__(device)
            self.size = 0

        def observed_scores(self):
            return self.p.new_empty(0)

    empty = EmptyReplay(device)
    result = solve_natural_gradient(empty, {"p": torch.ones_like(empty.p)})
    assert result.status == "empty_replay"
    assert empty.fisher_builds == 0


@pytest.mark.unit
def test_selected_experiment_defaults_and_invalid_options():
    opts = NaturalGradientOptions()
    assert (opts.cg_iterations, opts.score_damping, opts.parameter_damping,
            opts.score_cap, opts.step_size, opts.fisher_mode) == (8, 1e-3, 1e-3, 2.0, 0.25, "full")
    with pytest.raises(ValueError):
        NaturalGradientOptions(parameter_damping=0)
    with pytest.raises(ValueError):
        NaturalGradientOptions(score_cap=0)
    with pytest.raises(ValueError):
        NaturalGradientOptions(cg_iterations=0)
