"""Sparse pooling checks on small disjoint graphs, without downloads."""
import json
from pathlib import Path

import pytest
import torch

from Lefschetz import MuLefschetzComplex, graph_complex
from Lefschetz.data import Batch

pytest.importorskip("torch_geometric")
from torch_geometric.nn import EdgePooling, SAGPooling, TopKPooling

from empool_benchmarks.graph import (
    EdgePool, GCNBackbone, IdentityPool, SAGPool, TopKPool, make_sparse_pools,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("adapter,native", [
    (TopKPool, TopKPooling), (SAGPool, SAGPooling), (EdgePool, EdgePooling),
])
def test_matches_native_pyg_and_clears_stale_state(adapter, native):
    torch.manual_seed(7)
    op = adapter(4).eval()
    ref = native(4).eval()
    ref.load_state_dict(op.pool.state_dict())
    x = torch.randn(9, 4)
    batch = torch.tensor([0] * 5 + [1] * 3 + [2])
    arcs = torch.tensor([[0, 1, 2, 3, 5, 6], [1, 2, 3, 4, 6, 7]])
    edges = torch.cat([arcs, arcs.flip(0)], dim=1)
    out = op(x, edges, batch, state=object(), graph_ids=torch.tensor([50, 8, 2]))
    out.validate(3, 4)
    assert out.state is None and out.sample is None and not out.aux_losses
    assert out.edge_weight is None
    if adapter is EdgePool:
        y, ei, ids, _ = ref(x, edges, batch)
    else:
        y, ei, _, ids, _, _ = ref(x, edges, batch=batch)
        assert out.batch.bincount().tolist() == [3, 2, 1]
    torch.testing.assert_close(out.x, y)
    assert torch.equal(out.edge_index, ei)
    assert torch.equal(out.batch, ids)


@pytest.mark.parametrize("adapter", [TopKPool, SAGPool])
def test_selection_filters_weights_and_preserves_gradients(adapter):
    # Two parallel arcs, a loop and an edge whose lower-scoring endpoint is removed.
    op = adapter(2, ratio=0.6)
    x = torch.tensor([[3., 1.], [2., 2.], [1., 3.]], requires_grad=True)
    edges = torch.tensor([[0, 0, 1, 1, 2], [1, 1, 1, 2, 1]])
    weights = torch.arange(1., 6., requires_grad=True)
    with torch.no_grad():
        if adapter is SAGPool:
            for p in op.pool.gnn.parameters():
                p.zero_()
            op.pool.gnn.lin_root.weight[0, 0] = 1
            op.pool.select.weight.fill_(1)
        else:
            op.pool.select.weight.copy_(torch.tensor([[1., 0.]]))
    out = op(x, edges, torch.zeros(3, dtype=torch.long), weights)
    out.validate(1, 2)
    assert out.edge_index.tolist() == [[0, 0, 1], [1, 1, 1]]
    assert out.edge_weight.tolist() == [1., 2., 3.]
    (out.x.sum() + out.edge_weight.sum()).backward()
    assert weights.grad.tolist() == [1., 1., 1., 0., 0.]
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in op.parameters())


def test_edge_weighted_quotient_sums_parallel_arcs_and_keeps_isolate():
    # All three arcs map to the contracted node's loop. The second graph is isolated.
    x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
    edges = torch.tensor([[0, 1, 0], [1, 0, 1]])
    weights = torch.tensor([2., 3., 4.], requires_grad=True)
    out = EdgePool(2)(x, edges, torch.tensor([0, 0, 1]), weights)
    out.validate(2, 2)
    assert out.batch.tolist() == [0, 1]
    assert out.edge_index.tolist() == [[0], [0]]
    assert out.edge_weight.tolist() == [9.]
    torch.testing.assert_close(out.x[1], x[2])
    out.edge_weight.sum().backward()
    torch.testing.assert_close(weights.grad, torch.ones_like(weights))


@pytest.mark.parametrize("adapter", [TopKPool, SAGPool, EdgePool])
def test_edgeless_graphs(adapter):
    out = adapter(3)(torch.randn(4, 3), torch.empty((2, 0), dtype=torch.long),
                     torch.tensor([0, 0, 0, 1]), torch.empty(0))
    out.validate(2, 3)
    assert out.edge_index.shape == (2, 0) and out.edge_weight.shape == (0,)
    assert out.batch.bincount().tolist() == ([3, 1] if adapter is EdgePool else [2, 1])


@pytest.mark.parametrize("method,cls", [
    ("identity", IdentityPool), ("topk", TopKPool), ("sag", SAGPool), ("edge", EdgePool),
])
def test_frozen_zinc_two_stages_and_backward(method, cls):
    torch.manual_seed(17)
    path = Path(__file__).resolve().parents[1] / "configs/benchmarks/zinc-graph-v1.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    backbone = spec["backbone"]
    pools = make_sparse_pools(method, backbone["channels"], spec["stages"],
                              **spec["sparse_methods"][method])
    assert len(pools) == 2 and all(isinstance(p, cls) for p in pools)
    assert pools[0] is not pools[1]
    assert set(pools[0].parameters()).isdisjoint(pools[1].parameters())
    cx = MuLefschetzComplex.disjoint_union([
        graph_complex(7, [(i, i + 1) for i in range(6)]), graph_complex(1, []),
    ])
    batch = Batch(cx, [torch.arange(8).view(-1, 1), None], torch.zeros(2, 1), torch.tensor([9, 6]))
    model = GCNBackbone([28], 1, pools, **backbone)
    out = model(batch)
    assert out.prediction.shape == (2, 1) and out.prediction.isfinite().all()
    assert not out.aux_losses and out.samples == [None, None]
    nodes = [n for n, _ in out.sizes]
    if cls is IdentityPool:
        assert nodes == [8, 8, 8]
    elif cls is EdgePool:
        assert 2 <= nodes[2] <= nodes[1] < 8
    else:
        assert nodes == [8, 5, 3]
    out.prediction.sum().backward()
    for pool in pools:
        for p in pool.parameters():
            assert p.grad is not None and p.grad.isfinite().all()


def test_sparse_options():
    for adapter in (TopKPool, SAGPool):
        for ratio in (0., -0.1, 1., 2, float("nan")):
            with pytest.raises(ValueError, match="fraction"):
                adapter(3, ratio=ratio)
    with pytest.raises(ValueError, match="unknown"):
        make_sparse_pools("other", 4)
    with pytest.raises(ValueError, match="positive"):
        make_sparse_pools("sag", 4, 0)
    with pytest.raises(TypeError, match="ratio"):
        make_sparse_pools("edge", 4, ratio=0.5)
