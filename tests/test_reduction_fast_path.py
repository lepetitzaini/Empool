"""Cached tree labels and sparse routing across compact and original cell IDs."""
from importlib import import_module

import pytest
import torch

from Lefschetz import MatchingSampler, MorseMatching, MuLefschetzComplex, graph_complex, reduce, simplicial_complex
from Lefschetz.MatchingSampler import _follow

pytestmark = pytest.mark.integration


def test_exact_power_of_two_path_to_ground():
    # Main chain 0 -> 1 -> 2 -> 3 -> outside, auxiliary chain to root 0.
    # The final step to ground must fit in the per-graph jump bound.
    root, flip, aux = _follow(torch.tensor([1, 2, 3, 4]), 4,
                              torch.tensor([True, True, True, False]), torch.tensor([0, 0, 1, 2]))
    assert root.tolist() == [4] * 4
    assert flip.tolist() == [True, False, True, False]
    assert aux.tolist() == [0] * 4


def scores(k, graph):
    x = torch.zeros(graph.num_nodes, device=graph.links.device)
    return x, x.new_zeros(graph.num_links)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")])])
@pytest.mark.parametrize("request_mode", ["rb", "mc", "rloo", True, False, "map"])
def test_cached_trees_match_independent_parent_walks(device, request_mode):
    # Coexistence of a tetrahedron, an open disk and a graph gives unequal
    # tree sizes, missing ranks and potentially unavailable dual nodes.
    cells = [[[0, 1, 2, 3]], [[0, 1, 2], [1, 2, 3]], [[0, 1], [2]]]
    cx = MuLefschetzComplex.disjoint_union([simplicial_complex(f, dim=3)[0] for f in cells]).to(device)
    generator = torch.Generator(device=device).manual_seed(128)
    mode = "map" if request_mode == "map" else "sample"
    for _ in range(2):
        m = MatchingSampler()(cx, scores, mode, False if mode == "map" else request_mode, generator).matching
        reference = MorseMatching(cx, m.graphs, m.parents)
        critical = [torch.ones(n, dtype=torch.bool, device=device) for n in cx.num_cells]
        for k in m.graphs:
            torch.testing.assert_close(m.root(k), reference.root(k))
            torch.testing.assert_close(m.flip(k), reference.flip(k))
            torch.testing.assert_close(m.used_links(k), reference.used_links(k))
            low, high = m.pairs(k)
            critical[k - 1][low] = False
            critical[k][high] = False
        for j, mask in enumerate(critical):
            torch.testing.assert_close(m.critical(j), mask)
        result = reduce(m)
        cx = result.complex
        cx.validate()


def test_reduction_reuses_dual_masks_and_signed_roots(monkeypatch):
    cx = simplicial_complex([[0, 1, 2], [1, 2, 3]])[0]
    m = MatchingSampler()(cx, scores, probabilities="rb", generator=torch.Generator().manual_seed(56)).matching
    module = import_module("Lefschetz.MorseMatching")
    original = module.used_links
    built = []

    def record(graph, *args):
        built.append(graph.level)
        return original(graph, *args)

    def fail(*args):
        pytest.fail("sampled main forest was traversed twice")

    monkeypatch.setattr(module, "used_links", record)
    monkeypatch.setattr(MorseMatching, "_trees", fail)
    reduce(m)
    reduce(m)
    assert built == [1]  # only the primal mask was missing after top-down sampling


def test_primal_reduction_skips_outside_work(monkeypatch):
    cx = graph_complex(4, [(0, 1), (1, 2), (2, 2), (0, 1)])
    m = MatchingSampler()(cx, scores, probabilities="rb", generator=torch.Generator().manual_seed(83)).matching

    def fail(*args):
        pytest.fail("primal forests cannot have outside trees")

    monkeypatch.setattr(import_module("Lefschetz.Reduction"), "_split", fail)
    result = reduce(m, weight_dtype=torch.float64)
    for src, dst, weight in result.split.values():
        assert src.numel() == dst.numel() == weight.numel() == 0
        assert weight.dtype == torch.float64
