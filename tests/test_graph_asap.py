"""Offline checks for weighted ASAP on small disjoint graphs."""
import pytest
import torch

pytest.importorskip("torch_geometric")
from torch_geometric.nn import ASAPooling

from empool_benchmarks.graph import ASAPPool, make_sparse_pools

pytestmark = pytest.mark.integration


def _adj(n, edges, weights):
    return weights.new_zeros(n, n).index_put(tuple(edges), weights, accumulate=True)


@pytest.mark.parametrize("weighted", [False, True])
@torch.no_grad()
def test_matches_weighted_pyg_forward(weighted):
    torch.manual_seed(37)
    op = ASAPPool(4).eval()
    native = ASAPooling(4, ratio=0.5).eval()
    native.load_state_dict(op.pool.state_dict())
    x = torch.randn(9, 4)
    # Interleaved graphs with an isolated singleton and a parallel edge.
    batch = torch.tensor([0, 1, 0, 1, 0, 1, 0, 0, 2])
    arcs = torch.tensor([[0, 2, 4, 6, 1, 3, 1], [2, 4, 6, 7, 3, 5, 3]])
    edges = torch.cat((arcs, arcs.flip(0)), dim=1)
    w = torch.linspace(0.2, 1.5, edges.size(1)) if weighted else torch.ones(edges.size(1))
    out = op(x, edges, batch, w if weighted else None, state=object())
    out.validate(3, 4)
    assert out.batch.bincount().tolist() == [3, 2, 1]
    assert out.state is None and out.sample is None and not out.aux_losses
    assert out.edge_weight is not None and out.edge_weight.numel() > 0
    assert not (out.edge_index[0] == out.edge_index[1]).any()
    # The native implementation discards the output weights if w is omitted.
    y, ei, ew, ids, _ = native(x, edges, edge_weight=w, batch=batch)
    torch.testing.assert_close(out.x, y)
    assert torch.equal(out.batch, ids)
    torch.testing.assert_close(_adj(len(y), out.edge_index, out.edge_weight), _adj(len(y), ei, ew))


def test_two_stage_adjacency_gradient():
    torch.manual_seed(23)
    first, second = make_sparse_pools("asap", 4)
    assert set(first.parameters()).isdisjoint(second.parameters())
    # Every selected pair is within three hops on a seven-cycle.
    nodes = torch.arange(7)
    cycle = torch.stack((nodes, nodes.roll(1)))
    edges = torch.cat((cycle, cycle.flip(0)), dim=1)
    batch = torch.zeros_like(nodes)
    x = torch.randn(7, 4, requires_grad=True)
    w = torch.linspace(0.4, 1.8, edges.size(1), requires_grad=True)
    a = first(x, edges, batch, w)
    a.edge_weight.retain_grad()
    # Exclude the feature path so this checks gradients through S^T A S alone.
    b = second(a.x.detach(), a.edge_index, a.batch, a.edge_weight)
    assert (len(a.x), len(b.x)) == (4, 2)
    b.edge_weight.square().sum().backward()
    for tensor in (w, x, a.edge_weight, first.pool.att.weight, second.pool.att.weight):
        assert tensor.grad is not None and tensor.grad.isfinite().all()
        assert tensor.grad.abs().sum() > 0


def test_edgeless_graphs_and_capacity():
    op = ASAPPool(3, max_nodes=3)
    edges = torch.empty((2, 0), dtype=torch.long)
    x = torch.randn(4, 3)
    out = op(x, edges, torch.tensor([0, 0, 0, 1]))
    out.validate(2, 3)
    assert out.batch.tolist() == [0, 0, 1]
    assert out.edge_index.shape == (2, 0) and out.edge_weight.shape == (0,)
    with pytest.raises(ValueError, match="max_nodes"):
        op(x, edges, torch.zeros(4, dtype=torch.long))
    with pytest.raises(ValueError, match="ratio"):
        ASAPPool(3, ratio=1.)
