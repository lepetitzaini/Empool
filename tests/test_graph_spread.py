"""Small offline checks for the full-score SpreadEdgePool hierarchy."""
import random

import networkx as nx
import numpy as np
import pytest
import torch

pytest.importorskip("torch_geometric")
from empool_benchmarks.graph import SpreadEdgePool
from empool_benchmarks.graph.spread import _contract, _scores

pytestmark = pytest.mark.integration


def _reference(graph):
    # Independent spectral construction from the authors' diffusion metric.
    total = 0.
    for nodes in nx.connected_components(graph):
        if len(nodes) == 1:
            total += 1.
            continue
        adj = nx.to_numpy_array(graph.subgraph(nodes))
        scale = np.diag(adj.sum(1) ** -0.5)
        values, vectors = np.linalg.eigh(np.eye(len(adj)) - scale @ adj @ scale)
        embedding = vectors * values
        distances = np.linalg.norm(embedding[:, None] - embedding[None, :], axis=-1)
        total += (1 / np.exp(-distances).sum(1)).sum()
    return total


def test_full_scores_against_explicit_contractions():
    graph = nx.Graph()
    graph.add_nodes_from(range(9))
    graph.add_edges_from([(0, 1), (1, 2), (0, 2), (1, 3), (2, 4), (4, 5), (6, 7)])
    original = _reference(graph)
    scores = _scores(nx.to_numpy_array(graph, dtype=bool))
    assert len(scores) == graph.number_of_edges()
    for score, u, v in scores:
        reduced = nx.contracted_nodes(graph, u, v, self_loops=False)
        assert score == pytest.approx(abs(original - _reference(reduced)), abs=1e-11)


def test_rescore_star_and_stop_at_component_count():
    # Only one edge of a star can be selected per round.
    adj = nx.to_numpy_array(nx.star_graph(6), dtype=bool)
    labels, coarse = _contract(adj, 0.5, random.Random(4))
    assert sorted(np.bincount(labels)) == [1, 1, 1, 4]
    assert coarse.shape == (4, 4) and coarse.sum() == 6
    assert not coarse.diagonal().any()
    assert np.array_equal(labels, _contract(adj, 0.5, random.Random(4))[0])
    disconnected = np.zeros((5, 5), dtype=bool)
    disconnected[1, 3] = disconnected[3, 1] = True
    labels, coarse = _contract(disconnected, 0.5, random.Random(0))
    assert labels[1] == labels[3] and len(coarse) == 4 and not coarse.any()


def test_mean_features_topology_and_gradients():
    # Dataset IDs in reverse order, with interleaved nodes and a singleton.
    op = SpreadEdgePool(torch.tensor([[0, -1, -1], [0, 0, 1]]))
    x = torch.tensor([[1.], [9.], [5.], [7.]], requires_grad=True)
    edges = torch.tensor([[0, 2, 2, 3], [2, 0, 3, 2]])
    batch = torch.tensor([0, 1, 0, 0])
    result = op(x, edges, batch, graph_ids=torch.tensor([1, 0]))
    result.validate(2, 1)
    assert result.batch.tolist() == [0, 0, 1]
    assert result.x.flatten().tolist() == [3., 7., 9.]
    assert result.edge_index.tolist() == [[0, 0, 1], [0, 1, 0]]
    assert result.edge_weight is None and not result.aux_losses
    result.x.sum().backward()
    assert x.grad.flatten().tolist() == [0.5, 1., 0.5, 1.]
    with pytest.raises(ValueError, match="graph_ids"):
        op(x, edges, batch)


def test_repeated_ids_keep_separate_graphs():
    op = SpreadEdgePool(torch.tensor([[0, 0]]))
    x = torch.arange(4.).view(-1, 1)
    result = op(x, torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]]),
                torch.tensor([0, 0, 1, 1]), graph_ids=torch.tensor([0, 0]))
    result.validate(2, 1)
    assert result.x.flatten().tolist() == [0.5, 2.5]
    assert result.edge_index.tolist() == [[0, 1], [0, 1]]


@pytest.mark.parametrize("graph", [
    nx.empty_graph(1), nx.path_graph(2), nx.path_graph(9), nx.cycle_graph(7),
    nx.complete_graph(6), nx.star_graph(13), nx.barbell_graph(5, 2),
])
def test_sparse_geometry_matches_laplacian_and_spectral_spread(graph):
    from scipy.sparse import csr_matrix
    from empool_benchmarks.graph.spread_sparse import (
        component_spread, normalized_laplacian, similarity_rows, similarity_sums,
    )

    dense = nx.to_numpy_array(graph, dtype=bool)
    adj = csr_matrix(dense)
    lap = normalized_laplacian(adj)
    inv = 1 / np.sqrt(np.maximum(dense.sum(1), 1))
    expected = np.eye(len(graph)) - dense * inv[:, None] * inv[None, :]
    assert lap.format == "csr" and lap.dtype == np.float64
    np.testing.assert_allclose(lap.toarray(), expected, atol=1e-14)
    # Pairs outside two hops have zero inner product but positive similarity.
    kernel = np.exp(-np.linalg.norm(expected[:, None, :] - expected[None, :, :], axis=2))
    rows = np.arange(len(graph))[::-2]
    actual = similarity_rows(lap, (expected ** 2).sum(axis=1), rows)
    np.testing.assert_allclose(actual, kernel[rows], rtol=1e-12, atol=1e-13)
    for block_rows in (1, 3, 128):
        np.testing.assert_allclose(similarity_sums(lap, block_rows), kernel.sum(1), rtol=1e-12)
        assert component_spread(adj, block_rows) == pytest.approx(_reference(graph), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("graph", [
    nx.empty_graph(4), nx.complete_graph(2), nx.star_graph(9), nx.complete_graph(7),
    nx.Graph([(0, 3), (1, 4), (3, 5), (0, 5), (1, 2)]),
    nx.gnp_random_graph(17, 0.24, seed=17),
])
def test_sparse_scores_match_each_dense_candidate(graph):
    from scipy.sparse import csr_matrix
    from empool_benchmarks.graph.spread_sparse import sparse_scores

    adj = nx.to_numpy_array(graph, nodelist=range(len(graph)), dtype=bool)
    expected = {(u, v): score for score, u, v in _scores(adj)}
    actual = sparse_scores(csr_matrix(adj), block_rows=3)
    assert actual == sorted(actual)
    assert len(actual) == len(expected) == graph.number_of_edges()
    assert {(u, v) for _, u, v in actual} == set(expected)
    for score, u, v in actual:
        assert score == pytest.approx(expected[u, v], rel=1e-11, abs=1e-12)


def test_sparse_quotient_removes_loops_and_duplicates():
    from empool_benchmarks.graph.spread_sparse import simple_adjacency

    adj = simple_adjacency(4, np.array([0, 0, 1, 2, 2]), np.array([0, 1, 0, 1, 1]))
    assert adj.dtype == bool and adj.nnz == 4
    np.testing.assert_array_equal(adj.toarray(), [[0, 1, 0, 0], [1, 0, 1, 0],
                                                 [0, 1, 0, 0], [0, 0, 0, 0]])


def test_sparse_star_bounds_dense_workspace(monkeypatch):
    from scipy.sparse import csr_matrix
    from empool_benchmarks.graph.spread_sparse import component_spread

    adj = csr_matrix(nx.to_numpy_array(nx.star_graph(72), dtype=bool))
    original = csr_matrix.toarray
    shapes = []

    def bounded(matrix, *args, **kwargs):
        shapes.append(matrix.shape)
        assert matrix.shape[0] <= 7
        return original(matrix, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, "toarray", bounded)
    assert np.isfinite(component_spread(adj, block_rows=7))
    assert shapes == [(7, 73)] * 10 + [(3, 73)]


def test_sparse_hierarchy_stops_at_component_count():
    from scipy.sparse import csr_matrix

    # Several matching rounds, a two-node component and an isolate.
    graph = nx.disjoint_union_all([nx.star_graph(5), nx.path_graph(2), nx.empty_graph(1)])
    adj = csr_matrix(nx.to_numpy_array(graph, dtype=bool))
    labels, coarse = _contract(adj, .2, random.Random(9), block_rows=2)
    assert coarse.format == "csr" and coarse.shape == (3, 3) and coarse.nnz == 0
    np.testing.assert_array_equal(labels, [0] * 6 + [1, 1, 2])
    assert adj.nnz == 12


def test_sparse_auto_and_subset_assignments(monkeypatch):
    from Lefschetz import graph_complex
    from Lefschetz.data import ComplexStore
    from empool_benchmarks.graph import spread

    graphs = [graph_complex(n, [(i, i + 1) for i in range(n - 1)]) for n in (5, 65)]
    store = ComplexStore.build(graphs, [[torch.ones(g.num_cells[0], 1), None] for g in graphs],
                               torch.zeros(2, 1))
    options = dict(seed=3, stages=2, ratio=.5, max_nodes=65, block_rows=8)
    full = spread.prepare_spread(store, **options)
    dense = spread.prepare_spread(store, **options, ids=torch.tensor([0]), backend="dense")
    for table, ref in zip(full, dense):
        assert torch.equal(table[0], ref[0])
    monkeypatch.setattr(spread, "_scores", lambda *_: pytest.fail("unexpected dense candidate stack"))
    selected = torch.tensor([1, 1])
    for backend in ("sparse", "auto"):
        partial = spread.prepare_spread(store, **options, ids=selected, backend=backend)
        for table, ref in zip(partial, full):
            assert (table[0] == -1).all() and torch.equal(table[1], ref[1])
        assert [int(table[1].max()) + 1 for table in partial] == [33, 17]
    with pytest.raises(ValueError, match="dense reference"):
        spread.prepare_spread(store, **options, ids=selected, backend="dense")
    with pytest.raises(ValueError, match="block_rows"):
        spread.prepare_spread(store, **{**options, "block_rows": 0})
    with pytest.raises(ValueError, match="max_nodes"):
        spread.prepare_spread(store, **{**options, "max_nodes": 64})
