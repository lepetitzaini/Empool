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
