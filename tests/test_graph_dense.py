"""Parity with individual unpadded PyG calls and disjoint-batch checks."""
import pytest
import torch

pytest.importorskip("torch_geometric")
from torch_geometric.nn import dense_diff_pool, dense_mincut_pool
from torch_geometric.utils import add_self_loops, to_dense_adj

from empool_benchmarks.graph import DiffPool, MinCutPool, make_dense_pools

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("operator,reference,keys", [
    (DiffPool, dense_diff_pool, ("link", "entropy")),
    (MinCutPool, dense_mincut_pool, ("cut", "orthogonality")),
])
def test_padded_batch_matches_individual_pyg(operator, reference, keys):
    torch.manual_seed(9)
    op = operator(4, max_nodes=8).double()
    # Interleaved nodes, unequal sizes, a loop and two parallel bonds.
    batch = torch.tensor([0, 1, 0, 1, 0, 1, 1, 1])
    src = torch.tensor([0, 2, 0, 1, 3, 5, 6])
    dst = torch.tensor([2, 4, 2, 3, 5, 6, 7])
    edges = torch.cat([torch.stack([src, dst]), torch.stack([dst, src]),
                       torch.tensor([[4], [4]])], dim=1)
    w = torch.arange(1, 8, dtype=torch.double).repeat(2)
    w = torch.cat([w, w.new_ones(1)]).requires_grad_()
    x = torch.randn(8, 4, dtype=torch.double, requires_grad=True)
    out = op(x, edges, batch, w)
    out.validate(2, 4)
    assert out.batch.tolist() == [0, 0, 1, 1, 1]
    actual = to_dense_adj(out.edge_index, out.batch, out.edge_weight)
    penalties = []
    for g, k in enumerate((2, 3)):
        mask = batch == g
        idx = mask.long().cumsum(0) - 1
        keep = mask[edges[0]]
        e, weight = idx[edges[:, keep]], w[keep]
        adj = to_dense_adj(e, edge_attr=weight, max_num_nodes=int(mask.sum()))
        a, b = add_self_loops(e, weight, num_nodes=int(mask.sum()))
        logits = op.assign(x[mask], a, b)[:, :k]
        features, coarse, first, second = reference(x[mask], adj, logits)
        torch.testing.assert_close(out.x[out.batch == g], features[0])
        torch.testing.assert_close(actual[g, :k, :k], coarse[0])
        penalties.append(torch.stack((first, second)))
    assert set(out.aux_losses) == set(keys)
    observed = torch.stack([out.aux_losses[key] for key in keys])
    torch.testing.assert_close(observed, torch.stack(penalties).mean(0))
    (out.x.square().sum() + out.edge_weight.square().sum() + observed.sum()).backward()
    for tensor in (w, x, *op.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0


@pytest.mark.parametrize("method", ["diffpool", "mincut"])
def test_empty_edges_singletons_and_two_stages(method):
    pools = make_dense_pools(method, 3, 2, max_nodes=7, ratio=0.5)
    x = torch.randn(8, 3, requires_grad=True)
    batch = torch.tensor([0] + [1] * 7)
    edges = torch.empty(2, 0, dtype=torch.long)
    first = pools[0](x, edges, batch)
    second = pools[1](first.x, first.edge_index, first.batch, first.edge_weight)
    for out, counts in [(first, [1, 4]), (second, [1, 2])]:
        out.validate(2, 3)
        assert out.batch.bincount().tolist() == counts
        assert out.edge_weight.numel() == 0
        if method == "mincut":
            assert out.aux_losses["cut"].item() == 0
    loss = second.x.square().sum() + sum(first.aux_losses.values()) + sum(second.aux_losses.values())
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for pool in pools:
        assert all(torch.isfinite(p.grad).all() for p in pool.parameters())
    with pytest.raises(ValueError, match="max_nodes"):
        pools[0](x, edges, torch.zeros_like(batch))


@pytest.mark.parametrize("operator", [DiffPool, MinCutPool])
def test_packed_assignment_matches_coo_forward_and_backward(operator):
    torch.manual_seed(12)
    reference = operator(4, max_nodes=16).double()
    packed = operator(4, max_nodes=16, packed=True).double()
    # Exercise the post-aggregation bias as well as the default projection.
    with torch.no_grad():
        reference.assign.bias.normal_()
    packed.load_state_dict(reference.state_dict())
    batch = torch.tensor([0, 1, 0, 1, 0, 1, 1, 1, 2])
    # Directed, weighted, parallel edges, genuine loops and an isolated singleton.
    edges = torch.tensor([[0, 0, 2, 4, 1, 3, 5, 6, 7, 7],
                          [2, 2, 4, 4, 3, 5, 6, 7, 1, 7]])
    x = torch.randn(9, 4, dtype=torch.double, requires_grad=True)
    w = torch.linspace(.2, 2., edges.size(1), dtype=torch.double, requires_grad=True)

    def evaluate(op):
        out = op(x, edges, batch, w)
        out.validate(3, 4)
        loss = out.x.square().sum() + out.edge_weight.square().sum() + sum(out.aux_losses.values())
        grads = torch.autograd.grad(loss, (x, w, *op.parameters()))
        return (out.batch, out.edge_index, out.x, out.edge_weight, out.aux_losses, grads)

    torch.testing.assert_close(evaluate(packed), evaluate(reference), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("method", ["diffpool", "mincut"])
def test_packed_stages_use_graph_specific_sizes(method, monkeypatch):
    pools = make_dense_pools(method, 4, 2, max_nodes=8192, ratio=.5, packed=True)

    def no_wide_messages(*args, **kwargs):
        pytest.fail("packed assignment must not form per-edge logits")

    for pool in pools:
        monkeypatch.setattr(pool.assign, "forward", no_wide_messages)
    x = torch.randn(134, 4, requires_grad=True)
    batch = torch.tensor([0] * 5 + [1] * 129)
    src = torch.cat([torch.arange(4), torch.arange(5, 133)])
    edges = torch.stack([src, src + 1])
    first = pools[0](x, edges, batch)
    second = pools[1](first.x, first.edge_index, first.batch, first.edge_weight)
    assert first.batch.bincount().tolist() == [3, 65]
    assert second.batch.bincount().tolist() == [2, 33]
    loss = second.x.square().sum() + sum(first.aux_losses.values()) + sum(second.aux_losses.values())
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for pool, active in zip(pools, (65, 33)):
        grad = pool.assign.lin.weight.grad
        assert torch.isfinite(grad).all()
        assert grad[:active].abs().sum() > 0
        assert grad[active:].count_nonzero() == 0
