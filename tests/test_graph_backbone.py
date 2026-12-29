"""Offline checks of the graph benchmark and the pooling adapter contract."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from Lefschetz import MuLefschetzComplex, graph_complex, ring_complex
from Lefschetz.data import Batch

pytest.importorskip("torch_geometric")
from empool_benchmarks.graph import (
    GCNBackbone, IdentityPool, PoolingOperator, PoolingResult, graph_edges,
)

pytestmark = pytest.mark.integration


def make_batch(cx, x):
    ids = torch.arange(cx.num_graphs) + 11
    return Batch(cx, [x, None], torch.zeros(len(ids), 1), ids)


def test_weighted_multigraph_matches_dense_normalization():
    cx = graph_complex(3, [(0, 0), (0, 1), (0, 1), (0, 0)])
    data = make_batch(cx, torch.tensor([[1.], [3.], [7.]]))
    assert graph_edges(cx).tolist() == [[0, 0, 0, 0, 1, 1], [0, 1, 1, 0, 0, 0]]
    model = GCNBackbone(1, 1, pools=[], channels=1, encoder_layers=1, head_layers=1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.fill_(0 if name.endswith("bias") else 1)
    weights = torch.tensor([2., 3., 4., 5., 3., 4.], requires_grad=True)
    out = model(data, edge_weight=weights)
    adj = torch.tensor([[7., 7., 0.], [7., 0., 0.], [0., 0., 0.]]) + torch.eye(3)
    d = adj.sum(1).rsqrt().diag()
    torch.testing.assert_close(out.prediction, (d @ adj @ d @ data.x[0]).sum(0, keepdim=True))
    out.prediction.sum().backward()
    assert weights.grad.isfinite().all() and weights.grad.abs().min() > 0
    torch.testing.assert_close(model(data).prediction, model(data, torch.ones(6)).prediction)


@pytest.mark.parametrize("jk,readout", [("cat", "sum"), ("last", "mean")])
def test_disjoint_union_matches_individual_graphs(jk, readout):
    a, b = graph_complex(2, [(0, 1)]), graph_complex(1, [])
    x = torch.tensor([[2, 0], [0, 0], [1, 1]])
    data = make_batch(MuLefschetzComplex.disjoint_union([a, b]), x)
    model = GCNBackbone([3, 2], 4, channels=8, jk=jk, readout=readout, dropout=0.5).eval()
    out = model(data)
    assert out.sizes == [(3, 2)] * 3 and out.samples == [None, None] and not out.aux_losses
    assert model.head[0].in_features == (24 if jk == "cat" else 8)
    separate = [model(make_batch(a, x[:2])), model(make_batch(b, x[2:]))]
    torch.testing.assert_close(out.prediction, torch.cat([s.prediction for s in separate]))
    data.x[1] = torch.tensor([[999]])
    torch.testing.assert_close(out.prediction, model(data).prediction)


def test_featureless_edgeless_batch():
    data = make_batch(graph_complex(3, []), None)
    out = GCNBackbone(0, 1)(data)
    assert out.prediction.shape == (1, 1) and out.prediction.isfinite().all()
    assert out.sizes == [(3, 0)] * 3


class WeightedPool(PoolingOperator):
    """Drop one node. Only the new adjacency depends on the learned value."""
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        assert graph_ids.tolist() == [11] and state.num_cells == [3, 0]
        assert edge_index.numel() == 0 and edge_weight is None
        # A weighted loop on node 0 and a learnable link between 0 and 1.
        adj = x.new_tensor([[[1., 0.], [0., 0.]]]) + self.weight * x.new_tensor([[[0., 1.], [1., 0.]]])
        return PoolingResult.from_dense(x[:2].unsqueeze(0), adj, aux_losses={"reg": self.weight.square()},
                                        state="reduced", sample="draw")


class CheckPool(IdentityPool):
    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        assert state == "reduced" and graph_ids.tolist() == [11]
        assert edge_weight.tolist() == [1., 0.25, 0.25]
        assert edge_index.tolist() == [[0, 0, 1], [0, 1, 0]]
        return PoolingResult(x, edge_index, batch, edge_weight, aux_losses={"reg": edge_weight.sum()})


def test_pooled_weights_carry_task_gradient_and_losses_stay_separate():
    data = make_batch(graph_complex(3, []), torch.tensor([[1.], [3.], [6.]]))
    pool = WeightedPool()
    model = GCNBackbone(1, 1, [pool, CheckPool()], channels=1, jk="last")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p is not pool.weight:
                p.fill_(0 if name.endswith("bias") else 1)
    out = model(data)
    assert "pools.0.weight" in model.state_dict()
    assert out.sizes == [(3, 0), (2, 3), (2, 3)] and out.samples == ["draw", None]
    assert set(out.aux_losses) == {"pool0.reg", "pool1.reg"}
    grad, = torch.autograd.grad(out.prediction.sum(), pool.weight, retain_graph=True)
    assert grad.isfinite() and grad.abs() > 1.e-5
    sum(out.aux_losses.values()).backward()
    torch.testing.assert_close(pool.weight.grad, torch.tensor(2.5))


def test_dense_conversion_keeps_isolates_and_small_values():
    x = torch.ones(2, 2, 3)
    adj = torch.tensor([[[0., 0.], [0., 0.]], [[0., 1.e-8], [0., 0.]]], requires_grad=True)
    out = PoolingResult.from_dense(x, adj)
    out.validate(2, 3)
    assert out.batch.tolist() == [0, 0, 1, 1] and out.edge_index.tolist() == [[2], [3]]
    out.edge_weight.sum().backward()
    assert adj.grad[1, 0, 1] == 1


def test_reject_bad_adapter_outputs_and_non_graph_lifting():
    graph = PoolingResult(torch.ones(3, 4), torch.tensor([[0], [2]]), torch.tensor([1, 0, 1]))
    graph.validate(2, 4)  # node order can change
    for changes, message in [
        (dict(edge_index=torch.tensor([[0], [1]])), "cross-graph"),
        (dict(edge_index=torch.tensor([[0], [-1]])), "endpoint"),
        (dict(batch=torch.zeros(3, dtype=torch.long)), "each graph"),
        (dict(edge_weight=torch.ones(1, 2)), "edge_weight"),
        (dict(edge_weight=torch.tensor([-1.])), "nonnegative"),
        (dict(aux_losses={"loss": torch.ones(2)}), "scalar"),
    ]:
        with pytest.raises(ValueError, match=message):
            replace(graph, **changes).validate(2, 4)
    with pytest.raises(ValueError, match="lifting"):
        graph_edges(ring_complex(3, [(0, 1), (1, 2), (0, 2)])[0])
