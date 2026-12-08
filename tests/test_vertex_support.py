"""Sparse vertex support and feature routing across successive Morse reductions."""

import pytest
import torch
from torch import nn

from Lefschetz.Datasets import ComplexStore
from Lefschetz.FeaturePooling import FeaturePooling
from Lefschetz.Homology import unbatch
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MorseMatching import MorseMatching, used_links
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.Reduction import reduce


pytestmark = pytest.mark.integration


def reduce_pairs(cx, pairs):
    """Build a legal forest using (node cell ID, parent link cell ID) at each level."""
    graphs, parents = {}, {}
    available = None
    for k in range(cx.dim, 0, -1):
        graph = PairingGraph.build(cx, k, available)
        parent = torch.full((graph.num_nodes,), -1, dtype=torch.long, device=cx.device)
        for node, link in pairs.get(k, ()):
            parent[node] = torch.searchsorted(graph.links, parent.new_tensor(link))
        graphs[k], parents[k] = graph, parent
        if k >= 2:
            available = ~used_links(graph, parent, cx.num_cells[k - 1])
    matching = MorseMatching(cx, graphs, parents)
    matching.validate()
    result = reduce(matching)
    result.complex.validate()
    return result


def tetrahedron_with_no_edges(device="cpu"):
    cx, _ = simplicial_complex([[0, 1, 2, 3]])
    # Root the faces at 123 through edges 12, 13, 23. Root the vertices at 0.
    first = reduce_pairs(cx.to(device), {2: [(0, 3), (1, 4), (2, 5)], 1: [(1, 0), (2, 1), (3, 2)]})
    assert first.complex.num_cells == [1, 0, 1, 1]
    return first.complex


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_second_tetrahedron_pool_routes_face_and_volume(device):
    first = tetrahedron_with_no_edges(device)
    second = reduce_pairs(first, {3: [(0, 0)]})
    assert second.complex.num_cells == [1, 0, 0, 0]
    for k in (2, 3):
        src, dst, weight = second.routing(k)
        assert (src.tolist(), dst.tolist(), weight.tolist()) == ([0], [0], [1.0])

    pool = FeaturePooling(3, 1, layers=1).to(device)
    with torch.no_grad():
        for module in pool.modules():
            if isinstance(module, nn.Linear):
                module.weight.fill_(1)
                if module.bias is not None:
                    module.bias.zero_()
    h = [torch.full((n, 1), k + 1.0, device=device, requires_grad=True) for k, n in enumerate(first.num_cells)]
    vertex = pool(second, h)[0]
    assert vertex.item() == 8.0  # vertex (1) + face (3) + volume (4)
    vertex.sum().backward()
    for k in (0, 2, 3):
        torch.testing.assert_close(h[k].grad, torch.ones_like(h[k]))


def test_merged_support_counts_current_vertices_before_mapping_to_sinks():
    cx, _ = simplicial_complex([[0, 1, 2], [1, 2, 3], [4]])
    # Join the faces across 12 and send vertex 1 to 0 along 01.
    first = reduce_pairs(cx, {2: [(1, 2)], 1: [(1, 0)]}).complex
    assert first.vertex_support(2).tolist() == [[0, 0, 0], [0, 1, 2]]
    # Ground the face through the old 02 edge, and merge old vertex 3 into 0.
    second = reduce_pairs(first, {2: [(0, 0)], 1: [(2, 1)]})
    for k, expected in ((2, [2 / 3, 1 / 3]), (1, [0.5, 0.5])):
        src, dst, weight = second.split[k]
        assert src.tolist() == [0, 0] and dst.tolist() == [0, 1]
        torch.testing.assert_close(weight, torch.tensor(expected))


def test_merged_cell_inherits_its_absorbed_links_support():
    # An explicitly supported intermediate complex. A shared face carries a
    # vertex beyond the supports of the two volumes whose tree absorbs it.
    empty = torch.empty(2, 0, dtype=torch.long)
    index = {1: empty, 2: empty, 3: torch.tensor([[0, 1], [0, 0]])}
    plus = {1: empty[0], 2: empty[0], 3: torch.tensor([1, 0])}
    minus = {1: empty[0], 2: empty[0], 3: torch.tensor([0, 1])}
    support = {2: torch.tensor([[0, 0], [0, 2]]), 3: torch.tensor([[0, 1], [0, 1]])}
    cx = MuLefschetzComplex([3, 0, 1, 2], index, plus, minus, vertex_index=support)
    cx.validate()
    pooled = reduce_pairs(cx, {3: [(1, 0)]}).complex
    assert pooled.vertex_support(3).tolist() == [[0, 0, 0], [0, 1, 2]]


def test_batch_repeat_and_cache_preserve_support():
    raw, _ = simplicial_complex([[0, 1, 2, 3]])
    pooled = tetrahedron_with_no_edges()
    features = [[None] * 4]
    y = torch.zeros(1, 1)
    legacy = ComplexStore.build([raw], features, y).state()
    assert "vertex_index" not in legacy
    stored = ComplexStore.build([pooled], features, y)
    mixed = ComplexStore.concat([ComplexStore.from_state(legacy), ComplexStore.from_state(stored.state())])
    batch = mixed.batch([1, 0, 1]).complex.repeat(2).to("cpu")
    expected = MuLefschetzComplex.disjoint_union([pooled, raw, pooled] * 2)
    batch.validate()
    for k in range(4):
        assert torch.equal(batch.vertex_support(k), expected.vertex_support(k))
    for i, single in enumerate(unbatch(batch)):
        if i % 3 != 1:
            last = reduce_pairs(single, {3: [(0, 0)]})
            assert last.routing(3)[2].tolist() == [1.0]


def test_imported_complex_with_irrecoverable_geometry_reports_missing_support():
    first = tetrahedron_with_no_edges()
    stripped = MuLefschetzComplex(first.num_cells, first.mu_index, first.mu_plus, first.mu_minus)
    with pytest.raises(ValueError, match="no vertex support"):
        reduce_pairs(stripped, {3: [(0, 0)]})
