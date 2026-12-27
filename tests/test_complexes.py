"""Exact boundary conventions, input validation and coefficient-sensitive homology."""
import numpy as np
import pytest
import torch

from Lefschetz.Datasets import molecule
from Lefschetz.Homology import betti_numbers, boundary, homology_z, torsion_counts
from Lefschetz.Lifting import barycentric_subdivision, graph_complex, ring_complex, simplicial_complex
from Lefschetz.MorseMatching import MorseMatching
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.PairingGraph import PairingGraph

pytestmark = pytest.mark.unit


def test_multigraph_keeps_loop_attachment_parallel_edges_and_isolate():
    cx = graph_complex(3, [(1, 0), (0, 1), (1, 1)])
    cx.validate()
    np.testing.assert_array_equal(boundary(cx, 1), [[-1, 1, 0], [-1, 1, 0], [0, 0, 0]])
    assert cx.vertex_support(1).tolist() == [[0, 0, 1, 1, 2], [0, 1, 0, 1, 1]]
    assert (cx.mu_plus[1][-1].item(), cx.mu_minus[1][-1].item()) == (1, 1)
    assert cx.mu(1).tolist() == [1, 1, 1, 1, 2]
    assert cx.kappa(1).tolist() == [-1, 1, -1, 1, 0]
    assert cx.kappa_mod2(1).tolist() == [1, 1, 1, 1, 0]
    assert PairingGraph.build(cx, 1).links.tolist() == [0, 1]
    assert homology_z(cx) == ([2, 2], [[], []])


def test_incidence_accessors_recover_counts_with_cancellation():
    index = {1: torch.tensor([[0, 0, 0], [0, 1, 2]])}
    plus, minus = torch.tensor([1, 2, 4]), torch.tensor([4, 2, 0])
    cx = MuLefschetzComplex([3, 1], index, {1: plus}, {1: minus})
    cx.validate()
    mu, kappa = cx.mu(1), cx.kappa(1)
    assert mu.tolist() == [5, 4, 4]
    assert kappa.tolist() == [-3, 0, 4]
    assert torch.equal(cx.kappa_mod2(1), mu % 2)
    assert torch.equal((mu + kappa) // 2, plus)
    assert torch.equal((mu - kappa) // 2, minus)
    with pytest.warns(DeprecationWarning, match="mu_abs"):
        assert torch.equal(cx.mu_abs(1), mu)
    with pytest.warns(DeprecationWarning, match="eps"):
        assert torch.equal(cx.eps(1), kappa)


def test_ring_bound_and_chords_control_which_cycles_are_filled():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    empty, rings = ring_complex(4, edges, max_ring=3)
    assert rings == [] and betti_numbers(empty) == [1, 1, 0]
    disk, rings = ring_complex(4, edges, max_ring=4)
    assert rings == [(0, 1, 2, 3)]
    np.testing.assert_array_equal(boundary(disk, 2), [[1, 1, 1, -1]])
    assert betti_numbers(disk) == [1, 0, 0]
    split, rings = ring_complex(4, edges + [(2, 0)], max_ring=4)
    split.validate()
    assert rings == [(0, 1, 2), (0, 2, 3)] and betti_numbers(split) == [1, 0, 0]


def test_molecule_aligns_bond_features_with_sorted_undirected_edges():
    arcs = torch.tensor([[2, 1, 0, 2, 1, 0], [0, 0, 1, 1, 2, 2]])
    cx, (atoms, bonds, rings) = molecule(3, arcs, torch.tensor([4, 5, 6]),
                                          torch.tensor([7, 8, 8, 9, 9, 7]), 3)
    cx.validate()
    assert cx.num_cells == [3, 3, 1]
    assert atoms.tolist() == [[4], [5], [6]]
    assert bonds.tolist() == [[8], [7], [9]] and rings.tolist() == [[0]]


def test_simplex_alternating_faces_and_subdivision():
    facets = [[90, -3, 20], [90, 20, -3]]
    before, cells = simplicial_complex(facets, dim=3)
    assert cells[0].ravel().tolist() == [-3, 20, 90]
    assert before.num_cells == [3, 3, 1, 0]
    np.testing.assert_array_equal(boundary(before, 2), [[1, -1, 1]])
    after, _ = simplicial_complex(barycentric_subdivision(facets[:1]), dim=3)
    after.validate()
    assert after.num_cells == [7, 12, 6, 0]
    assert homology_z(before) == homology_z(after) == ([1, 0, 0, 0], [[], [], [], []])


@pytest.mark.parametrize("order", [2, 3, 6])
def test_degree_map_detects_even_and_odd_torsion(order):
    # One loop and one 2-cell of attaching degree n. H_1(Z) = Z/n.
    index = {k: torch.tensor([[0], [0]]) for k in (1, 2)}
    cx = MuLefschetzComplex([1, 1, 1], index, {1: torch.tensor([1]), 2: torch.tensor([order])},
                            {1: torch.tensor([1]), 2: torch.tensor([0])})
    cx.validate()
    assert homology_z(cx) == ([1, 0, 0], [[], [order], []])
    for p in (2, 3, 5):
        divides = int(order % p == 0)
        assert betti_numbers(cx, p) == [1, divides, divides]
        assert torsion_counts(cx, p) == [0, divides, 0]


@pytest.mark.parametrize("factory,message", [
    (lambda: graph_complex(2, [(0, 2)]), "endpoint out of range"),
    (lambda: ring_complex(2, [(1, 1)]), "self-loop"),
    (lambda: ring_complex(2, [(0, 1), (1, 0)]), "multi-edge"),
    (lambda: simplicial_complex([[1, 1, 2]]), "repeated vertex"),
])
def test_invalid_lifts_fail_at_conversion(factory, message):
    with pytest.raises(ValueError, match=message):
        factory()


def test_validation_distinguishes_integer_and_mod_two_boundaries():
    cx, _ = simplicial_complex([[0, 1, 2]])
    p, m = cx.mu_plus[2].clone(), cx.mu_minus[2].clone()
    p[0], m[0] = m[0].item(), p[0].item()
    broken = MuLefschetzComplex(cx.num_cells, cx.mu_index, {**cx.mu_plus, 2: p}, {**cx.mu_minus, 2: m})
    product = boundary(broken, 2) @ boundary(broken, 1)
    assert np.any(product) and not np.any(product % 2)
    with pytest.raises(ValueError, match="kappa_2 kappa_1"):
        broken.validate()


def test_pairing_graph_distinguishes_interior_ground_and_branching():
    cx, cells = simplicial_complex([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    edge = cells[1].tolist().index([0, 1])
    full = PairingGraph.build(cx, 2)
    assert edge not in full.links.tolist()
    for available, expected in [([True, False, True], [0, 2]), ([False, True, False], [1, -1])]:
        graph = PairingGraph.build(cx, 2, torch.tensor(available))
        i = graph.links.tolist().index(edge)
        assert graph.ends[i].tolist() == expected
        assert graph.node_mask.tolist() == available
        assert graph.signs(cx)[i].tolist() == ([1, 1] if expected[1] >= 0 else [1, 0])


@pytest.mark.parametrize("index,p,m,message", [
    ([[0, 0], [0, 0]], [1, 1], [0, 0], "sorted, without repeats"),
    ([[0], [1]], [-1], [2], "negative count"),
    ([[0], [1]], [0], [0], "stored entry"),
    ([[0], [2]], [1], [0], "column out of range"),
])
def test_raw_incidence_validation(index, p, m, message):
    cx = MuLefschetzComplex([2, 1], {1: torch.tensor(index)}, {1: torch.tensor(p)}, {1: torch.tensor(m)})
    with pytest.raises(ValueError, match=message):
        cx.validate()


@pytest.mark.parametrize("parent,message", [
    ([0, 1, 2], "cycle in the parent pointers"),
    ([0, 0, -1], "a link has two children"),
    ([1, -1, -1], "not an end of its parent link"),
])
def test_matching_validation_rejects_illegal_parents(parent, message):
    cx = graph_complex(3, [(0, 1), (1, 2), (2, 0)])
    matching = MorseMatching(cx, {1: PairingGraph.build(cx, 1)}, {1: torch.tensor(parent)})
    with pytest.raises(ValueError, match=message):
        matching.validate()
