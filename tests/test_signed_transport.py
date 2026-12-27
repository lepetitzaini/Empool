"""Integral boundary transport through dual and primal unit pivots."""

import numpy as np
import pytest
import torch

from Lefschetz.Homology import boundary, homology_z
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.Reduction import reduce


pytestmark = pytest.mark.integration


def reduce_tree(cx, level, root, links, rule):
    """Choose one tree by MAP and leave every other node critical."""
    def scores(k, graph):
        roots = torch.zeros(graph.num_nodes, device=cx.device)
        link_scores = roots.new_full((cx.num_cells[graph.link_dim],), -2)
        if k == level:
            roots[root] = 1
            link_scores[links] = 2
        return roots, link_scores[graph.links]

    matching = MatchingSampler(rule=rule)(cx, scores, mode="map", probabilities=False).matching
    matching.validate(rule)
    assert matching.used_links(level).nonzero().flatten().tolist() == sorted(links)
    result = reduce(matching)
    result.complex.validate()
    return result


def reverse_basis(cx, rank, cell):
    """Swap all incidences of one basis element of a simplicial input."""
    plus, minus = dict(cx.mu_plus), dict(cx.mu_minus)
    for k, axis in ((rank, 0), (rank + 1, 1)):
        if k in cx.mu_index:
            flip = cx.mu_index[k][axis] == cell
            p, m = plus[k], minus[k]
            plus[k], minus[k] = torch.where(flip, m, p), torch.where(flip, p, m)
    result = MuLefschetzComplex(cx.num_cells, cx.mu_index, plus, minus)
    result.validate()
    return result


def cancel_unit(block, row, col):
    """Dense integer elimination of one matched row and column."""
    pivot = block[row, col]
    assert abs(pivot) == 1
    updated = block - pivot * np.outer(block[:, col], block[row])
    return np.delete(np.delete(updated, row, axis=0), col, axis=1)


@pytest.mark.parametrize("reverse", [False, True])
def test_kappa_pivot_reached_from_six_triangles(reverse):
    facets = [(0, 1, 2), (0, 1, 3), (0, 1, 4), (0, 1, 5), (0, 2, 3), (1, 3, 4)]
    cx, cells = simplicial_complex(facets)
    ids = {tuple(cell): i for rank in cells for i, cell in enumerate(rank.tolist())}
    root = ids[0, 1, 2]
    if reverse:
        cx = reverse_basis(cx, 2, root)
    links = [ids[0, 2], ids[0, 3], ids[1, 3], ids[1, 4]]
    first = reduce_tree(cx, 2, root, links, "mu")

    mid = first.complex
    pivot = first.new_id[1][ids[0, 1]].item()
    child = first.new_id[2][root].item()
    survivor = first.new_id[2][ids[0, 1, 5]].item()
    rows, cols = mid.mu_index[2]
    entry = (rows == child) & (cols == pivot)
    counts = mid.mu_plus[2][entry].item(), mid.mu_minus[2][entry].item()
    assert counts == ((1, 2) if reverse else (2, 1))
    assert mid.mu(2)[entry].item() == 3
    assert mid.kappa(2)[entry].item() == (-1 if reverse else 1)
    assert mid.kappa_mod2(2)[entry].item() == 1
    assert pivot in PairingGraph.build(mid, 2, rule="kappa").links.tolist()
    assert pivot not in PairingGraph.build(mid, 2, rule="mu").links.tolist()

    out = reduce_tree(mid, 2, survivor, [pivot], "kappa").complex
    np.testing.assert_array_equal(boundary(out, 2), cancel_unit(boundary(mid, 2), child, pivot))
    assert homology_z(cx) == homology_z(mid) == homology_z(out)


@pytest.mark.parametrize("rule", ["mu", "kappa"])
@pytest.mark.parametrize("root", [0, 1])
def test_primal_contraction_with_a_reversed_vertex(rule, root):
    raw, _ = simplicial_complex([[0, 1, 2]])
    cx = reverse_basis(raw, 0, 1)
    # Edge 01 now has two negative incidences. Its non-root vertex changes sign.
    child = 1 - root
    first = reduce_tree(cx, 1, root, [0], rule)
    assert first.matching.flip(1).tolist() == [v == child for v in range(3)]
    np.testing.assert_array_equal(boundary(first.complex, 1), cancel_unit(boundary(cx, 1), 0, child))
    assert homology_z(cx) == homology_z(first.complex)

    # Contract one of the two surviving edges. The other becomes a loop at the
    # sink. Both endpoint occurrences survive even though its boundary is zero.
    loop = reduce_tree(first.complex, 1, 0, [0], rule).complex
    assert loop.num_cells == [1, 1, 1]
    assert loop.mu_plus[1].tolist() == loop.mu_minus[1].tolist() == [1]
