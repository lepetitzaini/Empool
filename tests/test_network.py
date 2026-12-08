"""Incidence messages, permutation symmetry, copy order, and device parity."""
import numpy as np
import pytest
import torch

from Lefschetz.Backbone import CellularLayer
from Lefschetz.Homology import boundary
from Lefschetz.Lifting import graph_complex, simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler
from Lefschetz.Model import EmpoolNet
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.PairingGraph import PairingGraph
from Lefschetz.Reduction import reduce
from Lefschetz.Scorer import Scorer


@pytest.mark.unit
def test_backbone_can_distinguish_the_torus_attachment_from_a_constant_one():
    # Same one-vertex chain complex over Z. Only the torus 2-cell visits each loop twice.
    edges = graph_complex(1, [(0, 0), (0, 0)])
    def example(face_index):
        visits = torch.ones(face_index.shape[1], dtype=torch.long)
        cx = MuLefschetzComplex([1, 2, 1], {**edges.mu_index, 2: face_index},
                                {**edges.mu_plus, 2: visits}, {**edges.mu_minus, 2: visits})
        cx.validate()
        return cx

    wedge = example(torch.empty(2, 0, dtype=torch.long))
    torus = example(torch.tensor([[0, 0], [0, 1]]))
    for k in (1, 2):
        np.testing.assert_array_equal(boundary(wedge, k), boundary(torus, k))

    layer = CellularLayer(2, 2, max_multiplicity=2)
    with torch.no_grad():
        for param in layer.parameters():
            param.zero_()
        # With both input channels zero, the only signal into the face is the
        # down-message embedding for (|mu|, |eps|) = (2, 0).
        layer.down_type[1].weight[6, 0] = 1
        layer.update[2][0].weight[0, 2] = 1
        layer.update[2][-1].weight[0, 0] = 1
        layer.norm[2].weight.fill_(1)
    h = [torch.zeros(n, 2) for n in torus.num_cells]
    torch.testing.assert_close(layer(wedge, h)[2], torch.zeros(1, 2))
    face = layer(torus, h)[2]
    assert face[0, 0] > 0 and face[0, 1] < 0


@pytest.mark.unit
def test_learned_scores_commute_with_vertex_relabelling_and_obey_gap():
    rng = torch.Generator().manual_seed(905)
    edges = torch.tensor([[0, 1], [0, 2], [1, 2], [1, 3]])
    perm = torch.tensor([3, 0, 2, 1])
    original = PairingGraph.build(graph_complex(4, edges), 1)
    relabelled = PairingGraph.build(graph_complex(4, perm[edges]), 1)
    scorer = Scorer(1, 4, gap=1.3)
    with torch.no_grad():
        for p in scorer.parameters():
            p.copy_(torch.randn(p.shape, generator=rng) * 0.25)
    h = torch.randn(4, 4, generator=rng)
    bond = torch.randn(len(edges), 4, generator=rng)
    a, b = scorer(1, original, [h, bond])
    new_a, new_b = scorer(1, relabelled, [h[perm.argsort()], bond])
    torch.testing.assert_close(new_a[perm], a)
    torch.testing.assert_close(new_b, b)
    assert (b <= a[original.ends].min(1).values + scorer.gap).all()


@pytest.mark.integration
@pytest.mark.parametrize("readout,jk", [("sum", "cat"), ("mean", "last")])
def test_batched_map_predictions_equal_single_graph_predictions(projective_plane, readout, jk):
    path, _ = simplicial_complex([[0, 1], [1, 2], [8]], dim=2)
    graphs = [path, projective_plane, path]
    batch = MuLefschetzComplex.disjoint_union(graphs)
    torch.manual_seed(205)
    model = EmpoolNet(2, [0, 0, 0], 2, channels=8, pools=2, merge=1.0, readout=readout, jk=jk).eval()
    x = [None] * 3
    with torch.no_grad():
        expected = torch.cat([model(cx, x).prediction for cx in graphs])
        result = model(batch, x, copies=2)
    assert len(result.samples) == 2 and sum(result.sizes[0]) < 2 * sum(batch.num_cells)
    torch.testing.assert_close(result.prediction, expected.repeat(2, 1), rtol=1e-5, atol=1e-5)


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_map_transport_probabilities_and_gradients_match_cpu():
    raw, _ = simplicial_complex([[0, 1, 2], [1, 2, 3]])
    def run(device):
        cx = raw.to(device)
        params = []
        def scores(k, graph):
            a = -(torch.arange(graph.num_nodes, device=device, dtype=torch.double) + 1) * 0.13
            b = (torch.arange(graph.num_links, device=device, dtype=torch.double) + 1) * 0.07 + 0.42
            params.extend([a.requires_grad_(), b.requires_grad_()])
            return a, b

        sample = MatchingSampler()(cx, scores, mode="map")
        sample.matching.validate()
        out = reduce(sample.matching).complex
        out.validate()
        grads = torch.autograd.grad((sample.log_prob + 0.17 * sample.entropy).sum(), params)
        topology = []
        for k in range(1, cx.dim + 1):
            topology.extend([sample.matching.parents[k], out.mu_index[k], out.mu_plus[k],
                             out.mu_minus[k], out.vertex_support(k)])
        return [v.cpu() for v in topology + [sample.log_prob, sample.entropy, *grads]]

    torch.testing.assert_close(run("cuda"), run("cpu"), rtol=1e-8, atol=1e-10)
