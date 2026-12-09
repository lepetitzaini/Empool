"""Check the matrix-forest calculations and the sampler against exhaustive enumeration."""
from itertools import product
from typing import NamedTuple

import pytest
import torch

from Lefschetz.Lifting import graph_complex, simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler
from Lefschetz.PairingGraph import PairingGraph

pytestmark = pytest.mark.unit


class Forests(NamedTuple):
    parents: torch.Tensor
    roots: torch.Tensor
    link_dest: torch.Tensor  # -2 for unused, -1 for ground, else a root node


def enumerate_forests(graph):
    ends = graph.ends.tolist()
    choices = [[-1] + [link for link, pair in enumerate(ends) if node in pair]
               for node in range(graph.num_nodes)]
    forests = []
    for parent in product(*choices):
        roots = []
        for start in range(graph.num_nodes):
            node, seen = start, set()
            while node >= 0 and parent[node] >= 0 and node not in seen:
                seen.add(node)
                u, v = ends[parent[node]]
                node = v if node == u else u
            if node in seen:
                break
            roots.append(node)
        if len(roots) == graph.num_nodes:
            destinations = [-2] * graph.num_links
            for node, link in enumerate(parent):
                if link >= 0:
                    destinations[link] = roots[node]
            forests.append((parent, roots, destinations))
    return Forests(*(torch.tensor(column) for column in zip(*forests)))


@pytest.fixture(params=["primal", "dual"])
def pairing(request):
    if request.param == "primal":
        # Parallel links are distinguishable, vertex 3 is isolated.
        cx, k = graph_complex(4, [(0, 1), (1, 2), (2, 0), (1, 0)]), 1
    else:
        cx, _ = simplicial_complex([[0, 1, 2], [1, 2, 3]])
        k = 2  # one interior link and four distinguishable ground links
    graph = PairingGraph.build(cx, k)
    a = torch.linspace(-0.45, 0.64, graph.num_nodes, dtype=torch.double, requires_grad=True)
    b = torch.linspace(0.32, -0.37, graph.num_links, dtype=torch.double, requires_grad=True)
    return cx, k, graph, a, b, enumerate_forests(graph)


def log_weights(forests, a, b):
    return (forests.parents == -1).to(a) @ a + (forests.link_dest != -2).to(b) @ b


def test_map_likelihood_marginals_and_backward(pairing):
    cx, k, graph, a, b, forests = pairing
    logits = log_weights(forests, a, b)
    logp = logits.log_softmax(0)
    prob = logp.exp()
    level = MatchingSampler(gap=None, span=None).level(cx, graph, a, b, mode="map")
    chosen = (forests.parents == level.parent).all(1).nonzero().item()
    torch.testing.assert_close(logits[chosen], logits.max())
    root_prob = prob @ (forests.parents == -1).to(a)
    link_prob = prob @ (forests.link_dest != -2).to(b)
    node_route = prob @ (forests.roots == forests.roots[chosen]).to(a)
    link_route = prob @ (forests.link_dest == forests.link_dest[chosen]).to(b)
    entropy = -(prob * logp).sum()
    for actual, expected in [
        (level.log_prob.squeeze(0), logp[chosen]), (level.entropy.squeeze(0), entropy),
        (level.root_prob, root_prob), (level.link_prob, link_prob),
        (level.expected_roots.squeeze(0), root_prob.sum()),
        (level.log_q_node.exp(), node_route), (level.log_q_link.exp(), link_route),
    ]:
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    # Include routing and entropy so the inverse-kernel backward is exercised as well as logdet.
    actual = level.log_prob.sum() + level.entropy.sum() + level.log_q_node.sum() + level.log_q_link.sum()
    exact = logp[chosen] + entropy + node_route.log().sum() + link_route.log().sum()
    torch.testing.assert_close(torch.autograd.grad(actual, (a, b)), torch.autograd.grad(exact, (a, b)),
                               rtol=1e-9, atol=1e-11)


@pytest.mark.statistical
@pytest.mark.parametrize("fallback", [None, 0.0], ids=["cycle-popping", "chain-rule-fallback"])
def test_draws_and_every_routing_event_against_enumeration(pairing, fallback):
    cx, k, graph, a, b, forests = pairing
    copies = 4096
    logp = log_weights(forests, a.detach(), b.detach()).log_softmax(0)
    prob = logp.exp()
    batch = cx.repeat(copies)
    sample = MatchingSampler(gap=None, span=None, fallback=fallback).level(
        batch, PairingGraph.build(batch, k), a.detach().repeat(copies), b.detach().repeat(copies),
        mode="sample", generator=torch.Generator().manual_seed(487))
    parent = sample.parent.reshape(copies, graph.num_nodes)
    copy_id = torch.arange(copies)[:, None]
    first_link = copy_id * graph.num_links
    assert ((parent == -1) | ((first_link <= parent) & (parent < first_link + graph.num_links))).all()
    parent = torch.where(parent >= 0, parent % graph.num_links, -1)
    lookup = {tuple(p): i for i, p in enumerate(forests.parents.tolist())}
    ids = torch.tensor([lookup[tuple(p)] for p in parent.tolist()])  # rejects any illegal forest
    roots = forests.roots[ids]
    want_root = torch.where(roots < 0, copies * graph.num_nodes, roots + copy_id * graph.num_nodes)
    torch.testing.assert_close(sample.root.reshape_as(roots), want_root)
    observed = torch.bincount(ids, minlength=len(prob))
    assert (observed > 0).all()
    # Six binomial standard deviations per outcome, plus one draw for discreteness.
    assert ((observed - copies * prob).abs() <= 6 * (copies * prob * (1 - prob)).sqrt() + 1).all()
    torch.testing.assert_close(sample.log_prob, logp[ids])
    for values, actual in [(forests.roots, sample.log_q_node), (forests.link_dest, sample.log_q_link)]:
        equal_event = values[:, None, :] == values[None, :, :]
        expected = (prob[:, None, None] * equal_event).sum(0)
        torch.testing.assert_close(actual.exp().reshape(copies, -1), expected[ids], rtol=1e-10, atol=1e-12)


def test_score_only_conditional_logdet_and_gradient_against_enumeration(pairing):
    cx, k, graph, a, b, forests = pairing
    logits = log_weights(forests, a, b)
    logp = logits.log_softmax(0)
    sampler = MatchingSampler(gap=None, span=None)
    for request in ("rloo", "rloo_entropy"):
        level = sampler.level(cx, graph, a, b, probabilities=request,
                              generator=torch.Generator().manual_seed(19))
        chosen = (forests.parents == level.parent).all(1).nonzero().item()
        torch.testing.assert_close(level.log_prob[0], logp[chosen])
        torch.testing.assert_close(torch.autograd.grad(level.log_prob.sum(), (a, b)),
                                   torch.autograd.grad(logp[chosen], (a, b), retain_graph=True))
        assert level.log_q_node is level.log_q_link is level.root_prob is level.link_prob is None
        if request == "rloo":
            assert level.entropy is None
        else:
            torch.testing.assert_close(level.entropy[0], -(logp.exp() * logp).sum())
            assert not level.entropy.requires_grad
