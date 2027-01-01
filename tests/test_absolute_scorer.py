"""Absolute root criticality, symmetric compatibility and the actual bounded NG step."""
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler
from Lefschetz.Model import EmpoolLayer
from Lefschetz.NaturalGradient import NaturalGradientOptions, ProjectedFisherOperator, solve_natural_gradient
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.ScoreReplay import ScoreReplay
from Lefschetz.Scorer import Scorer
from Lefschetz.Training import Config, _check_experiment


MODES = ("absolute_linear", "absolute_sigmoid")


def _unit(x):
    return x / (1 + x.square().sum(-1, keepdim=True)).sqrt()


@pytest.mark.unit
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("layers", [1, 2])
def test_scores_against_uncentered_formula(mode, layers):
    torch.manual_seed(101)
    cx, _ = simplicial_complex([[0, 1, 2], [1, 2, 3]])
    widths = [2, 3, 4]
    h = [torch.randn(n, w, dtype=torch.double) for n, w in zip(cx.num_cells, widths)]
    scorer = Scorer(2, widths, rank=2, layers=layers, score_mode=mode).double()
    for k in (1, 2):
        graph = PairingGraph.build(cx, k)
        a, b = scorer(k, graph, h)
        assert not a.any() and not b.any()
    with torch.no_grad():
        for p in scorer.parameters():
            p.normal_()
        for name in scorer.readout_bounds:
            scorer.get_parameter(name).mul_(100)
    scorer.project_readouts_()
    for k in (1, 2):
        graph = PairingGraph.build(cx, k)
        a, b = scorer(k, graph, h)
        i = k - 1
        root, link, proj = scorer.root[i], scorer.link[i], scorer.proj[i]
        assert root.bias is None and link[-1].bias is None
        assert root.weight.norm().item() == pytest.approx(2)
        assert link[-1].weight.norm().item() == pytest.approx(1)
        nodes = _unit(h[graph.node_dim])
        expected_a = (nodes @ root.weight.T).flatten()
        torch.testing.assert_close(a, expected_a)
        if mode == "absolute_linear":
            c = (a + 2) / 4
        else:
            lo, hi = a.new_tensor([-2., 2.]).sigmoid()
            c = (a.sigmoid() - lo) / (hi - lo)
        for j, (x, y) in enumerate(graph.ends.tolist()):
            hx = nodes[x]
            hy = nodes[y] if y >= 0 else _unit(scorer.ground[str(k)])
            z = torch.cat((_unit(h[graph.link_dim][graph.links[j]]), hx + hy,
                           _unit(proj(hx)) * _unit(proj(hy))))
            hidden = F.relu(link[0](z)) if layers == 2 else z
            f = (link[-1].weight @ _unit(hidden)).squeeze()
            if y < 0:
                expected = a[x] + 1 - 2 * c[x] + f
            else:
                mix = c[x] * (1 - c[y]) + c[y] * (1 - c[x])
                r = -2 * c[x] * c[y] + (1 + 2 * math.log(2)) * mix + f
                expected = -torch.logsumexp(-a[[x, y]], dim=0) + r
            torch.testing.assert_close(b[j], expected)
        mask = graph.ends[:, 1] >= 0
        graph.ends[mask] = graph.ends[mask].flip(1)
        torch.testing.assert_close(scorer(k, graph, h)[1], b)


@pytest.mark.unit
@pytest.mark.parametrize("mode", MODES)
def test_large_features_keep_link_readout_gradient(mode):
    cx, _ = simplicial_complex([[0, 1]])
    graph = PairingGraph.build(cx, 1)
    scorer = Scorer(1, 1, layers=1, score_mode=mode).double()
    with torch.no_grad():
        scorer.root[0].weight.fill_(2.)
        scorer.link[0][-1].weight[0, 0] = 1.
        scorer.proj[0].weight.zero_()
    h = [torch.tensor([[1e6], [-1e6]], dtype=torch.double),
         torch.tensor([[1e6]], dtype=torch.double)]
    a, b = scorer(1, graph, h)
    assert (a.abs() <= 2).all() and b.max() - a.min() < 4
    # For one isolated edge the merge probability is exactly sigmoid(r).
    p = (b + torch.logsumexp(-a, dim=0)).sigmoid()
    grad, = torch.autograd.grad(p, scorer.link[0][-1].weight)
    assert grad[0, 0] > 0.02 and torch.isfinite(grad).all()


@pytest.mark.integration
@pytest.mark.parametrize("mode", MODES)
def test_natural_guard_measures_projected_increment(mode):
    torch.manual_seed(9)
    cx, _ = simplicial_complex([[0, 1, 2], [1, 2, 3]])
    scorer = Scorer(2, 3, score_mode=mode).double()
    h = [torch.randn(n, 3, dtype=torch.double) for n in cx.num_cells]
    sampler = MatchingSampler()
    draw = sampler(cx, scorer.bind(h), mode="map", probabilities=False, capture_replay=True)
    states = [lv.conditional_scores for lv in draw.levels.values() if lv.conditional_scores is not None]
    replay = ScoreReplay(scorer, sampler, h, states, cx.num_graphs)
    params = replay.parameters()
    before = {name: p.clone() for name, p in params.items()}
    gradients = {name: torch.ones_like(p) for name, p in params.items()}
    options = NaturalGradientOptions(step_size=100., score_cap=1e5, parameter_damping=1.)
    result = solve_natural_gradient(replay, gradients, options)
    assert result.accepted
    torch.testing.assert_close(params, before)
    trial = {name: p + result.delta[name] for name, p in params.items()}
    for name, radius in scorer.readout_bounds.items():
        assert trial[name].norm().item() == pytest.approx(radius)
    op = ProjectedFisherOperator(replay, options)
    actual = op.project(replay.scores(trial) - op.base_scores).abs().amax()
    assert 0 < actual <= options.score_cap
    assert result.actual_score_change == pytest.approx(float(actual))


@pytest.mark.unit
def test_pilot_config_and_resume():
    path = Path(__file__).resolve().parents[1] / "configs" / "zinc-absolute.yaml"
    linear = Config.from_file(path)
    sigmoid = Config.from_file(path, ["score_mode=absolute_sigmoid"])
    control = Config.from_file(path, ["score_mode=coupled", "min_margin=-4.0"])
    assert linear.score_mode == "absolute_linear" and linear.log_scorer_gradients
    assert linear.run_name() == linear.replace(log_scorer_gradients=False).run_name()
    assert len({linear.run_name(), sigmoid.run_name(), control.run_name()}) == 3
    with pytest.raises(ValueError, match="score_mode"):
        _check_experiment(linear, asdict(sigmoid))
    for key, value in (("merge", 1.), ("min_margin", -4.), ("gap", 3.), ("span", 3.)):
        with pytest.raises(ValueError, match=key):
            linear.replace(**{key: value})
        with pytest.raises(ValueError, match=key):
            EmpoolLayer(2, 4, score_mode="absolute_sigmoid", **{key: value})
