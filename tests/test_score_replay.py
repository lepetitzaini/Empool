"""Fixed-history scorer replay: exact scores, autograd, torch.func and opt-in behavior."""
import pytest
import torch

from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler
from Lefschetz.Model import EmpoolNet
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.OneSample import one_sample_loss
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.ScoreReplay import ScoreReplay
from Lefschetz.Scorer import Scorer


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.cuda,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
]


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _complex3(device):
    # The top draw removes some triangles from the next dual graph.
    # A separate graph with no 3-cells also exercises empty graph blocks.
    first = simplicial_complex([[0, 1, 2, 3], [0, 1, 2, 4]])[0]
    second = simplicial_complex([[0, 1, 2], [2, 3]], dim=3)[0]
    return MuLefschetzComplex.disjoint_union([first, second]).to(device)


def _state(sample):
    return [lv.conditional_scores for lv in sample.levels.values() if lv.conditional_scores is not None]


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("score_mode", ["coupled", "independent", "absolute_linear", "absolute_sigmoid"])
def test_replay_exact_scores_fisher_and_derivatives(device, score_mode, monkeypatch):
    cx = _complex3(device)
    gen = _generator(device, 123)
    h = [torch.randn((n, 4), device=device, dtype=torch.float64, generator=gen).requires_grad_()
         for n in cx.num_cells]
    merge = 0.0 if score_mode.startswith("absolute_") else 1.5
    scorer = Scorer(3, 4, gap=4.0, merge=merge, score_mode=score_mode,
                    min_margin=-4.0 if score_mode == "coupled" else None).to(device).double()
    with torch.no_grad():
        # Avoid initial ties in the max/min conditioning and zero last layers.
        for p in scorer.parameters():
            p.add_(0.08 * torch.randn(p.shape, dtype=p.dtype, device=device, generator=gen))
        if score_mode.startswith("absolute_"):
            # Ensure the top MAP draw removes triangles even without a positive merge bias.
            scorer.link[2][0].bias.add_(2.)
            scorer.link[2][-1].weight.fill_(0.35)
    sampler = MatchingSampler(gap=1.8, span=0.25, block_layout="component",
                              preserve_margin=score_mode == "coupled", fallback=None)
    raw = {}

    def score(k, graph):
        raw[k] = scorer(k, graph, h)
        return raw[k]

    sample = sampler(cx, score, mode="map", probabilities=True, capture_replay=True)
    states = _state(sample)
    assert [state.graph.level for state in states] == [3, 2, 1]
    assert not bool(sample.levels[2].graph.node_mask.all())
    replay = ScoreReplay(scorer, sampler, h, states, cx.num_graphs)
    assert replay.num_graphs == cx.num_graphs
    assert not any(t.requires_grad for t in replay.features)
    assert not replay.observed_scores().requires_grad
    assert all(not t.requires_grad for t in replay.parameters().values())
    # In addition to the captured values, retain an independent reverse-mode
    # reference via the original scorer calls made during the real forward.
    reference = []
    for state in states:
        a, b = raw[state.graph.level]
        a, b = sampler._condition(a[state.node_cell], b, state.node_graph,
                                   state.e0, state.e1s, state.num_graphs)
        reference.append(torch.cat((a, b)))
    reference = torch.cat(reference)
    torch.testing.assert_close(replay.observed_scores(), reference)

    for state, metric in zip(states, replay.fisher_metrics()):
        level = sample.levels[state.graph.level]
        expected = torch.cat((level.root_prob, level.link_prob))
        torch.testing.assert_close(metric.marginals, expected, atol=1e-9, rtol=1e-8)

    # Every replay operation below must use the fixed sampled history.
    def unexpected(*args, **kwargs):
        pytest.fail("score replay must not rebuild the pairing graph or sample forests")

    monkeypatch.setattr(PairingGraph, "build", unexpected)
    monkeypatch.setattr(MatchingSampler, "_sample", unexpected)
    monkeypatch.setattr(MatchingSampler, "_map", unexpected)
    monkeypatch.setattr(MatchingSampler, "_paired_draw", unexpected)

    params = replay.parameters()
    direction = {k: torch.randn(v.shape, device=device, dtype=v.dtype, generator=gen)
                 for k, v in params.items()}
    cotangent = torch.randn(reference.shape, device=device, dtype=reference.dtype, generator=gen)
    value, jv = torch.func.jvp(replay.scores, (params,), (direction,))
    value2, pullback = torch.func.vjp(replay.scores, params)
    jt_u, = pullback(cotangent)
    torch.testing.assert_close(value, reference)
    torch.testing.assert_close(value2, reference)
    torch.testing.assert_close(torch.cat(replay.split(value)), value)

    # Independent conventional reverse-mode autograd, and JVP/VJP adjointness.
    direct = torch.autograd.grad(reference, tuple(scorer.parameters()), cotangent,
                                 allow_unused=True)
    for (name, parameter), expected in zip(scorer.named_parameters(), direct):
        expected = torch.zeros_like(parameter) if expected is None else expected
        torch.testing.assert_close(jt_u[name], expected, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(jv @ cotangent,
                               sum((direction[k] * jt_u[k]).sum() for k in params),
                               atol=1e-9, rtol=1e-8)

    eps = 1e-6
    plus = {k: p + eps * direction[k] for k, p in params.items()}
    minus = {k: p - eps * direction[k] for k, p in params.items()}
    fd = (replay.scores(plus) - replay.scores(minus)) / (2 * eps)
    torch.testing.assert_close(jv, fd, atol=2e-6, rtol=2e-5)
    assert all(t.grad is None for t in h)
    assert all(p.grad is None for p in scorer.parameters())


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
def test_replay_opt_in_preserves_rb_prediction_gradient_and_rng(device):
    cx = MuLefschetzComplex.disjoint_union([
        simplicial_complex([[0, 1, 2], [1, 2, 3]])[0],
        simplicial_complex([[0, 1, 2]])[0],
    ]).to(device)
    model = EmpoolNet(2, [0, 0, 0], 1, channels=5, encoder_layers=1,
                      pools=2, block_layers=1, one_sample="rb",
                      gap=1.0, span=4.0, block_layout="component").to(device).double()
    model.train()
    inputs = [None] * 3

    def run(capture):
        gen = _generator(device, 917)
        out = model(cx, inputs, generator=gen, capture_replay=capture)
        loss = one_sample_loss(out.prediction.squeeze(-1).square(), out.samples)
        grad = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
        return out, grad, gen

    ordinary, ordinary_grad, gen0 = run(False)
    captured, captured_grad, gen1 = run(True)
    torch.testing.assert_close(ordinary.prediction, captured.prediction)
    assert ordinary.sizes == captured.sizes
    torch.testing.assert_close(gen0.get_state(), gen1.get_state())
    for before, after in zip(ordinary_grad, captured_grad):
        if before is None:
            assert after is None
        else:
            assert after is not None
            torch.testing.assert_close(before, after)

    for regular, recorded in zip(ordinary.samples, captured.samples):
        assert regular.score_replay is None
        for k, lv in regular.levels.items():
            assert lv.conditional_scores is None
            torch.testing.assert_close(lv.parent, recorded.levels[k].parent)
        torch.testing.assert_close(regular.score_delta, recorded.score_delta)
        replay = recorded.score_replay
        assert replay is not None
        # The replay is independent of the original forward graph: its
        # saved features are detached, even after the task backward.
        torch.testing.assert_close(replay.scores(replay.parameters()), replay.observed_scores())
        assert len(replay.fisher_metrics()) == len(replay.levels)

    # Replaying scores and constructing Fisher metrics consume no RNG.
    torch.testing.assert_close(gen0.get_state(), gen1.get_state())
    with pytest.raises(ValueError, match="single trajectory"):
        model(cx, inputs, copies=2, capture_replay=True)


@pytest.mark.unit
def test_empty_conditional_levels_are_skipped():
    cx = simplicial_complex([[0, 1]], dim=3)[0]
    h = [torch.randn(n, 3) for n in cx.num_cells]
    scorer = Scorer(3, 3)
    sampler = MatchingSampler(fallback=None)
    sample = sampler(cx, scorer.bind(h), mode="map", probabilities=False, capture_replay=True)
    assert sample.levels[3].conditional_scores is None
    assert sample.levels[2].conditional_scores is None
    states = _state(sample)
    assert [s.graph.level for s in states] == [1]
    replay = ScoreReplay(scorer, sampler, h, states, cx.num_graphs)
    torch.testing.assert_close(replay.scores(replay.parameters()), replay.observed_scores())
    assert len(replay.fisher_metrics()) == 1

    empty = ScoreReplay(scorer, sampler, h, [], cx.num_graphs)
    assert empty.size == 0
    assert empty.observed_scores().numel() == 0
    assert empty.scores(empty.parameters()).numel() == 0
    assert empty.split(empty.observed_scores()) == ()
    assert empty.fisher_metrics() == ()
