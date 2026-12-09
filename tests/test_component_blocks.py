"""Component factorisation of the forest normaliser and the chain-rule sampler."""
import pytest
import torch

from Lefschetz.Datasets import Batch, DatasetInfo
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler, _Blocks
from Lefschetz.Model import EmpoolLayer
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.Training import Config, Stats, build_model, train_step


def dual(n, ends):
    # A single-vertex CW presentation. Each link is a loop and visits one or
    # two face boundaries. Its cellular boundary is zero.
    index1 = torch.stack([torch.arange(len(ends)), torch.zeros(len(ends), dtype=torch.long)])
    incidences = [(node, edge) for edge, pair in enumerate(ends) for node in pair if node >= 0]
    incidences.sort()
    index2 = torch.tensor(incidences, dtype=torch.long).reshape(-1, 2).T.contiguous()
    one = torch.ones(len(ends), dtype=torch.long)
    signs = torch.tensor([int(node == ends[edge][0]) for node, edge in incidences], dtype=torch.long)
    cx = MuLefschetzComplex([1, len(ends), n], {1: index1, 2: index2},
                            {1: one, 2: signs}, {1: one, 2: 1 - signs})
    cx.validate()
    return cx


def mixed():
    # Interleaved components, parallel links, repeated ground options on a
    # singleton, an isolated node, and a separate input graph with no faces.
    return MuLefschetzComplex.disjoint_union([
        dual(8, [(0, 2), (1, 4), (2, 5), (0, 2), (1, -1), (5, -1), (3, -1), (3, -1)]),
        dual(0, []), dual(3, [(0, -1), (0, 2), (1, -1), (2, -1)]),
    ])


@pytest.mark.unit
def test_component_storage_and_connected_fast_path():
    count = torch.tensor([1024, 0])
    nodes = torch.zeros(1024, dtype=torch.long)
    x = torch.arange(768)
    # 256 interleaved paths of length 3.
    split = _Blocks.for_links(count, count, nodes, x, x + 256, True)
    dense = _Blocks.for_links(count, count, nodes, x, x + 256, False)
    assert split.numel == 256 * 4**2 and dense.numel == 1024**2
    x = torch.arange(1023)
    connected = _Blocks.for_links(count, count, nodes, x, x + 1, True)
    assert not connected.split and connected.numel == dense.numel


@pytest.mark.unit
@pytest.mark.parametrize("request_mode", [True, "rloo", "rloo_entropy"])
def test_singletons_include_all_ground_options_without_cholesky(monkeypatch, request_mode):
    def unexpected(*args, **kwargs):
        pytest.fail("singleton blocks should use scalar arithmetic")
    monkeypatch.setattr(torch.linalg, "cholesky_ex", unexpected)
    monkeypatch.setattr(torch, "cholesky_inverse", unexpected)
    cx = dual(3, [(0, -1), (0, -1), (1, -1)])
    graph = PairingGraph.build(cx, 2)
    a = torch.tensor([.3, -.2, .7], dtype=torch.double, requires_grad=True)
    b = torch.tensor([.1, -.8, .4], dtype=torch.double, requires_grad=True)
    sample = MatchingSampler(block_layout="component").level(cx, graph, a, b, "map", request_mode)
    logz = torch.stack([torch.logsumexp(torch.cat([a[:1], b[:2]]), 0), torch.logaddexp(a[1], b[2]), a[2]])
    score = torch.where(sample.parent < 0, a, b[sample.parent.clamp_min(0)]).sum()
    exact = score - logz.sum()
    torch.testing.assert_close(sample.log_prob.sum(), exact)
    torch.testing.assert_close(torch.autograd.grad(sample.log_prob.sum(), (a, b)), torch.autograd.grad(exact, (a, b)))
    if request_mode is True:
        torch.testing.assert_close(sample.root_prob, (a - logz).exp())
        torch.testing.assert_close(sample.link_prob, (b - logz[torch.tensor([0, 0, 1])]).exp())


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
])])
@pytest.mark.parametrize("request_mode", [True, "rloo", "rloo_entropy"])
def test_conditional_statistics_and_vjp_match_dense(device, request_mode):
    cx = mixed().to(device)
    available = torch.ones(cx.num_cells[2], dtype=torch.bool, device=device)
    available[5] = False  # a former interior link now has only one active endpoint
    graph = PairingGraph.build(cx, 2, available)
    a = torch.linspace(-.3, .6, graph.num_nodes, dtype=torch.double, device=device, requires_grad=True)
    b = torch.linspace(.1, 1., graph.num_links, dtype=torch.double, device=device, requires_grad=True)

    def run(layout):
        sampler = MatchingSampler(block_layout=layout, fallback=None)
        level = sampler.level(cx, graph, a, b, probabilities=request_mode,
                              generator=torch.Generator(device=device).manual_seed(701))
        fields = [level.log_prob]
        if request_mode != "rloo":
            fields.append(level.entropy)
        if request_mode is True:
            fields += [level.expected_roots, level.root_prob, level.link_prob, level.log_q_node, level.log_q_link]
        objective = sum((v * torch.linspace(.2, .9, v.numel(), device=device, dtype=v.dtype)).sum() for v in fields)
        return level.parent, fields, torch.autograd.grad(objective, (a, b))

    torch.testing.assert_close(run("component"), run("graph"), rtol=1e-9, atol=1e-11)


@pytest.mark.integration
def test_split_fallback_preserves_choices_and_random_stream(monkeypatch):
    cx = mixed().repeat(12)
    graph = PairingGraph.build(cx, 2)
    a = torch.zeros(graph.num_nodes, dtype=torch.double)
    b = torch.where(graph.ends[:, 1] < 0, -.3, 2.1).double()
    original = MatchingSampler._chain_rule
    switches = []

    def fallback(self, *args, **kwargs):
        switches.append(self.block_layout)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MatchingSampler, "_chain_rule", fallback)

    def run(layout):
        gen = torch.Generator().manual_seed(953)
        level = MatchingSampler(block_layout=layout, fallback=0).level(cx, graph, a, b, generator=gen)
        return level.parent, level.log_prob, gen.get_state()

    torch.testing.assert_close(run("graph"), run("component"))
    assert switches == ["graph", "component"]


@pytest.mark.integration
@pytest.mark.parametrize("probabilities", [True, "rloo", "rloo_entropy"])
def test_shared_top_and_reduced_ranks_match_with_interleaved_components(probabilities):
    cx = mixed()
    gen = torch.Generator().manual_seed(936)
    features = [torch.randn(n, 5, dtype=torch.double, generator=gen) for n in cx.num_cells]
    layer = EmpoolLayer(2, 5, fallback=None).double()

    def run(layout):
        layer.sampler.block_layout = layout
        out, pooled, draw = layer(cx, features, mode="sample", probabilities=probabilities,
                                  generator=torch.Generator().manual_seed(814), copies=4)
        return out.num_cells, pooled, draw.log_prob, draw.rloo_score, draw.entropy, draw.log_routing

    torch.testing.assert_close(run("component"), run("graph"), rtol=1e-9, atol=1e-10)


@pytest.mark.integration
def test_auto_splits_small_middle_rank_in_training(monkeypatch):
    cx = simplicial_complex([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])[0]
    batch = Batch(cx, [None] * 4, torch.tensor([[0.8]], dtype=torch.double), torch.tensor([0]))
    info = DatasetInfo("tetrahedra", 3, [0] * 4, 1, "regression", "mse", "mae", False)
    cfg = Config(channels=6, pools=2, copies=4, device="cpu")
    split = []
    original = _Blocks.matrix

    def track(self, *args):
        split.append(self.split)
        return original(self, *args)

    monkeypatch.setattr(_Blocks, "matrix", track)

    def run(settings):
        torch.manual_seed(824)
        model = build_model(settings, info).double()
        loss = train_step(model, batch, settings, info, Stats())
        return loss, torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)

    dense = run(cfg.replace(block_layout="graph"))
    assert not any(split)
    split.clear()
    automatic = run(cfg)
    assert any(split)
    torch.testing.assert_close(automatic, dense, rtol=1e-9, atol=1e-10)
