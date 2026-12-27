"""Reference loops here visit individual routes. The training path stays sparse."""
from dataclasses import asdict

import pytest
import torch

from Lefschetz import (EmpoolNet, FeaturePooling, MorseMatching, PairingGraph,
                       one_sample_loss, reduce, simplicial_complex, used_links)
from Lefschetz.Training import Config, _check_experiment

MODES = ("legacy", "full", "critical", "no_relevance", "no_separation", "sum")


def mixed_reduction(device="cpu"):
    # Face 1 joins face 0 along edge 12. Face 2 goes outside via 45.
    # Vertices 1 and 6 collapse to 0 and 4, respectively. Thus the
    # outside triangle contributes 2/3 to vertex 4 and 1/3 to vertex 5.
    cx = simplicial_complex([[0, 1, 2], [1, 2, 3], [4, 5, 6], [7]])[0].to(device)
    dual = PairingGraph.build(cx, 2)
    p2 = torch.tensor([-1, 2, 5], device=device)
    primal = PairingGraph.build(cx, 1, ~used_links(dual, p2, cx.num_cells[1]))
    p1 = torch.tensor([-1, 0, -1, -1, -1, -1, 4, -1], device=device)
    matching = MorseMatching(cx, {1: primal, 2: dual}, {1: p1, 2: p2})
    matching.validate()
    return reduce(matching, weight_dtype=torch.double)


def reference(pool, h):
    # (source rank, source local ID, weight) indexed by original critical cell.
    routes = {
        (0, 0): [(0, 1, 1), (1, 0, 1)],
        (0, 4): [(0, 6, 1), (1, 6, 1), (1, 5, .5), (2, 2, 2/3)],
        (0, 5): [(1, 5, .5), (2, 2, 1/3)],
        (2, 0): [(1, 2, 1), (2, 1, 1)],
    }
    mode = pool.feature_pooling
    out = {}
    for k, survivors in enumerate([[0, 2, 3, 4, 5, 7], [1, 3, 4, 7], [0]]):
        rows = []
        for c in survivors:
            own = h[k][c]
            inbound = routes.get((k, c), [])
            if mode == "sum":
                rows.append(sum((w * h[j][x] for j, x, w in inbound), own))
                continue
            groups = [(0, 1, 2), (), (1, 2)][k]
            if mode == "critical":
                groups = ()
            if mode == "no_separation" and groups:
                groups = (0,)
            parts = [own]
            for j in groups:
                name = f"{j}to{k}"
                plain, gated = torch.zeros_like(h[j][0]), torch.zeros_like(h[j][0])
                for rank, x, weight in inbound:
                    if mode != "no_separation" and rank != j:
                        continue
                    v = h[rank][x]
                    plain = plain + weight * v
                    if mode in ("full", "no_separation"):
                        key, query = pool.key[str(j)](v), pool.query[str(k)](own)
                        g = torch.sigmoid(key.dot(query) / (key.numel() ** 0.5) + pool.beta[name])
                        gated = gated + weight * g * v
                pair = torch.cat([plain, gated]) if mode in ("full", "no_separation") else plain
                parts.append(pool.chi[name](pair))
            value = pool.phi[k](torch.cat(parts))
            rows.append(value if mode == "legacy" else value + pool.self_proj[k](own))
        out[k] = torch.stack(rows)
    return out


@pytest.mark.unit
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")])])
def test_explicit_routes_values_and_gradients(mode, device):
    torch.manual_seed(225)
    r = mixed_reduction(device)
    widths = [2, 4, 3] if mode in ("full", "no_relevance") else [3] * 3
    pool = FeaturePooling(2, widths, 3, layers=1, feature_pooling=mode, relevance_dim=5).double().to(device)
    h = [torch.randn(n, w, device=device, dtype=torch.double, requires_grad=True)
         for n, w in zip(r.matching.complex.num_cells, widths)]
    with torch.no_grad():
        for i, bias in enumerate(getattr(pool, "beta", {}).values()):
            bias.fill_(.3 * i - .8)
    actual, expected = pool(r, h), reference(pool, h)
    torch.testing.assert_close(actual, expected)
    variables = [*h, *pool.parameters()]
    a, b = [torch.autograd.grad(sum(v.square().sum() for v in result.values()), variables)
            for result in (actual, expected)]
    torch.testing.assert_close(a, b)
    if mode == "sum":
        assert not list(pool.parameters())
        torch.testing.assert_close(torch.cat(list(actual.values())).sum(0), torch.cat(h).sum(0))
    if mode == "full":
        assert all(grad.abs().sum() > 0 for grad in a)


@pytest.mark.unit
def test_shared_mode_removes_sender_rank_but_full_mode_retains_it():
    r = mixed_reduction()
    torch.manual_seed(60)
    h = [torch.randn(n, 4) for n in r.matching.complex.num_cells]
    swapped = [x.clone() for x in h]
    swapped[0][1], swapped[1][0] = h[1][0], h[0][1]  # both go exclusively to vertex 0
    shared = FeaturePooling(2, 4, feature_pooling="no_separation")
    torch.testing.assert_close(shared(r, h), shared(r, swapped))
    full = FeaturePooling(2, 4, layers=1, feature_pooling="full")
    assert not torch.allclose(full(r, h)[0], full(r, swapped)[0])


@pytest.mark.unit
@pytest.mark.parametrize("mode", MODES)
def test_empty_ranks_and_no_routes(mode):
    cx = simplicial_complex([[0], [1]], dim=3)[0]
    graphs = {k: PairingGraph.build(cx, k) for k in (1, 2, 3)}
    parents = {k: torch.full((g.num_nodes,), -1, dtype=torch.long) for k, g in graphs.items()}
    r = reduce(MorseMatching(cx, graphs, parents))
    h = [torch.randn(n, 3, requires_grad=True) for n in cx.num_cells]
    out = FeaturePooling(3, 3, feature_pooling=mode)(r, h)
    assert [v.shape for v in out.values()] == [x.shape for x in h]
    out[0].sum().backward()
    assert torch.isfinite(h[0].grad).all()


@pytest.mark.integration
def test_stacked_flow_rb_and_relevance(projective_plane):
    torch.manual_seed(35)
    model = EmpoolNet(2, [0] * 3, 2, channels=8, pools=2, one_sample="rb",
                      message_passing="flow", feature_pooling="full", relevance_dim=5)
    batch = projective_plane.repeat(3)
    out = model(batch, [None] * 3)
    loss = one_sample_loss(out.prediction.square().sum(1), out.samples)
    loss.backward()
    for stage in model.pools:
        assert stage.pool.query["0"].out_features == 5
        for module in (stage.pool.query, stage.pool.key, stage.pool.beta, stage.scorer):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert all(g.isfinite().all() for g in grads)
            assert any(g.abs().sum() > 0 for g in grads)
    model.eval()
    with torch.no_grad():
        pred = model(projective_plane, [None] * 3, mode="map").prediction
        copies = model(batch, [None] * 3, mode="map", copies=2).prediction
        torch.testing.assert_close(copies, pred.repeat(6, 1))


@pytest.mark.unit
def test_pooling_config_and_checkpoint_compatibility():
    cfg = Config()
    old = asdict(cfg)
    del old["feature_pooling"], old["relevance_dim"]
    _check_experiment(cfg, old)
    full = Config.from_file(overrides=["feature_pooling=full", "relevance_dim=5"])
    with pytest.raises(ValueError, match="feature_pooling"):
        _check_experiment(full, old)
    assert full.run_name() != full.replace(relevance_dim=8).run_name()
    assert len({cfg.replace(feature_pooling=m).run_name() for m in MODES}) == len(MODES)
    with pytest.raises(ValueError, match="feature_pooling"):
        cfg.replace(feature_pooling="unknown")
    with pytest.raises(ValueError, match="relevance_dim"):
        cfg.replace(relevance_dim=0)
    with pytest.raises(ValueError, match="equal input widths"):
        FeaturePooling(1, [2, 3], feature_pooling="no_separation")
    with pytest.raises(ValueError, match="matching input"):
        FeaturePooling(1, 2, 3, feature_pooling="sum")
