"""Explicit small path sums are test oracles only."""
import pytest
import torch

from Lefschetz import (EmpoolNet, FlowMP, FlowState, MorseMatching, MuLefschetzComplex,
                       PairingGraph, graph_complex, reduce, simplicial_complex)
from Lefschetz.FlowMP import _recover
from Lefschetz.Training import Config, _experiment


def explicit(graph, h, weights):
    rows = {v: i for i, v in enumerate(graph.critical.tolist())}
    arrows = [[] for _ in range(graph.num_blocks)]
    for i, (s, t) in enumerate(zip(graph.src.tolist(), graph.dst.tolist())):
        arrows[s].append((t, i))
    result = [torch.zeros_like(x) for x in h]

    def visit(s, value, depth):
        assert depth < graph.num_blocks
        for t, i in arrows[s]:
            term = weights[i] * value
            if t in rows:
                result[rows[t]] = result[rows[t]] + term
            visit(t, term, depth + 1)  # intermediate critical cells also transmit

    for s, index in rows.items():
        visit(s, h[index], 0)
    return torch.stack(result)


def primal(cx, parents):
    m = MorseMatching(cx, {1: PairingGraph.build(cx, 1)}, {1: torch.tensor(parents)})
    m.validate()
    return m


@pytest.mark.unit
def test_triangle_strict_faces_and_multiple_flags():
    cx = simplicial_complex([[0, 1, 2]])[0]
    graph = FlowState(cx).graph()
    assert graph.src.numel() == 12
    K = graph.messages(torch.eye(7))
    assert not K.diag().any()
    torch.testing.assert_close(K[:, 6], torch.tensor([3., 3., 3., 1., 1., 1., 0.]))
    torch.testing.assert_close(K[:3, 3:6].sum(0), torch.full((3,), 2.))


@pytest.mark.unit
def test_second_cancellation_reconstructs_original_pairs():
    # Cancel (v,uv), then (u,vw). The cumulative pairs must be (u,uv),(v,vw).
    cx = graph_complex(3, [(0, 1), (1, 2), (2, 0)])
    state = FlowState(cx)
    m = primal(cx, [-1, 0, -1])
    reduced = reduce(m).complex
    state.advance(m, reduced)
    state.advance(primal(reduced, [0, -1]))
    graph = state.graph()
    assert graph.critical.tolist() == [0, 3]
    assert sorted(zip(graph.src.tolist(), graph.dst.tolist())) == [(1, 2), (2, 0), (3, 0), (3, 1)]
    h = torch.tensor([[7.], [1.]])
    # Two sides of the reduced loop. The paths have lengths one and three.
    torch.testing.assert_close(graph.messages(h), torch.tensor([[2.], [0.]]))
    torch.testing.assert_close(graph.messages(h, torch.full((4,), 2.)), torch.tensor([[10.], [0.]]))


@pytest.mark.unit
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")])])
def test_parallel_arrows_and_transposed_solve(device):
    # Pair one triangle with an edge. From the other triangle one can reach
    # the pair, which has parallel arrows to both endpoints of that edge.
    cx = simplicial_complex([[0, 1, 2], [0, 1, 3]])[0].to(device)
    dual = PairingGraph.build(cx, 2)
    link = (~dual.is_ground()).nonzero().item()
    available = torch.ones(cx.num_cells[1], dtype=torch.bool, device=device)
    available[dual.links[link]] = False
    m = MorseMatching(cx, {1: PairingGraph.build(cx, 1, available), 2: dual},
                      {1: torch.full((4,), -1, device=device), 2: torch.tensor([link, -1], device=device)})
    m.validate()
    state = FlowState(cx)
    state.advance(m)
    graph = state.graph()
    assert graph.src.numel() == 21  # 10 facets of edges, 6 facets of faces, 6 strict vertices, minus one
    assert len(set(zip(graph.src.tolist(), graph.dst.tolist()))) == 19
    h = torch.linspace(-1., 2., 2 * graph.critical.numel(), dtype=torch.double,
                       device=device).reshape(-1, 2).requires_grad_()
    w = torch.linspace(-.6, 1., graph.src.numel(), dtype=torch.double, device=device, requires_grad=True)
    actual = graph.messages(h, w)
    expected = explicit(graph, h, w)
    torch.testing.assert_close(actual, expected)
    seed = torch.cos(h.detach())
    torch.testing.assert_close(torch.autograd.grad(actual, (h, w), seed),
                               torch.autograd.grad(expected, (h, w), seed))
    if device == "cpu":
        assert torch.autograd.gradcheck(graph.messages, (h, w))


@pytest.mark.unit
def test_empty_ranks_identity_and_invalid_inputs():
    cx = simplicial_complex([[0]], dim=3)[0]
    h = torch.randn(1, 3, requires_grad=True)
    out = FlowState(cx).graph().messages(h)
    torch.testing.assert_close(out, torch.zeros_like(h))
    out.sum().backward()
    assert not h.grad.any()
    with pytest.raises(ValueError, match="regular CW"):
        FlowState(graph_complex(1, [(0, 0)]))
    roles = torch.tensor([False, False, True, True])
    with pytest.raises(ValueError, match="no unique"):
        _recover(torch.tensor([[2, 2, 3, 3], [0, 1, 0, 1]]), roles, ~roles, 2)


@pytest.mark.integration
def test_stacked_flow_and_independent_copies(projective_plane):
    torch.manual_seed(35)
    cx = MuLefschetzComplex.disjoint_union([projective_plane, simplicial_complex([[0, 1]], dim=2)[0]])
    model = EmpoolNet(2, [0, 0, 0], 2, channels=8, pools=3, block_layers=2,
                      one_sample="rb", message_passing="flow")
    out = model(cx, [None] * 3)
    assert len(out.samples) == 3
    out.prediction.square().sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(layer.logits.grad is not None and layer.logits.grad.abs().sum() > 0
               for block in model.blocks for layer in block.layers)
    model.eval()
    with torch.no_grad():
        single = model(cx, [None] * 3, mode="map").prediction
        copies = model(cx, [None] * 3, copies=3, mode="map").prediction
        torch.testing.assert_close(copies, single.repeat(3, 1))
        separate = model(projective_plane, [None] * 3, mode="map").prediction
        torch.testing.assert_close(single[:1], separate)


@pytest.mark.integration
def test_modes_and_run_identity():
    cfg = Config()
    assert _experiment({}) == _experiment({"message_passing": "cellular"})
    assert len({cfg.replace(message_passing=m).run_name() for m in ("cellular", "flow", "flow_unit")}) == 3
    with pytest.raises(ValueError, match="rule"):
        cfg.replace(rule="kappa", message_passing="flow")
    with pytest.raises(ValueError, match="message_passing"):
        cfg.replace(message_passing="unknown")
    model = EmpoolNet(1, [0, 0], 1, channels=8, pooling=False, message_passing="flow_unit")
    assert isinstance(model.blocks[0].layers[0], FlowMP)
    assert model.blocks[0].layers[0].logits is None
    out = model(graph_complex(2, [(0, 1)]), [None, None], copies=2)
    assert out.prediction.shape == (2, 1)
    torch.testing.assert_close(out.prediction[0], out.prediction[1])


@pytest.mark.unit
def test_small_messages_are_not_lost_against_large_self_features():
    graph = FlowState(graph_complex(2, [(0, 1)])).graph()
    h = torch.tensor([[1e10], [1e10], [1.]], requires_grad=True)
    out = graph.messages(h)
    torch.testing.assert_close(out, torch.tensor([[1.], [1.], [0.]]))
    out.backward(torch.tensor([[1.], [1.], [1e10]]))
    torch.testing.assert_close(h.grad, torch.tensor([[0.], [0.], [2.]]))
