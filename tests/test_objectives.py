"""Exact score-function and pathwise gradients on small distributions."""
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from Lefschetz.FeaturePooling import FeaturePooling
from Lefschetz.Lifting import graph_complex
from Lefschetz.MatchingSampler import MatchingSample, MatchingSampler
from Lefschetz.RLOO import rloo_loss
from Lefschetz.Reduction import reduce
from Lefschetz.Training import per_graph_loss

pytestmark = pytest.mark.unit


def test_expected_rloo_gradient_equals_derivative_of_exact_risk():
    # Two independent copies of a two-outcome draw. Both its probability and its
    # downstream loss depend on theta, so both score and pathwise terms matter.
    theta = torch.tensor(0.37, dtype=torch.double, requires_grad=True)
    logp = torch.stack([theta, -theta]).log_softmax(0)
    prob = logp.exp()
    losses = torch.stack([(theta - 2).square(), (theta + 1).square()])
    entropy = -(prob * logp).sum()
    mean_surrogate = 0
    for events in product(range(2), repeat=2):
        ids = torch.tensor(events)
        sample = MatchingSample(None, {}, logp[ids], entropy.expand(2), {})
        result = rloo_loss(losses[ids], sample, 2, entropy_weight=0.3)
        mean_surrogate += prob[ids].prod().detach() * result.surrogate
    exact = prob @ losses - 0.3 * entropy
    estimated = torch.autograd.grad(mean_surrogate, theta, retain_graph=True)[0]
    torch.testing.assert_close(estimated, torch.autograd.grad(exact, theta)[0], rtol=1e-11, atol=1e-12)


def test_leave_one_out_baseline_uses_copies_of_the_same_graph():
    loss = torch.tensor([1., 100., 3., 150., 8., 125.], requires_grad=True)
    lp = torch.zeros_like(loss, requires_grad=True)
    sample = MatchingSample(None, {}, lp, torch.zeros_like(lp), {})
    result = rloo_loss(loss, [sample, sample], copies=3)
    expected = torch.tensor([[-4.5, -37.5], [-1.5, 37.5], [6., 0.]])
    torch.testing.assert_close(result.advantage, expected)
    assert not result.advantage.requires_grad and not result.objective.requires_grad
    dloss, dlp = torch.autograd.grad(result.surrogate, (loss, lp))
    torch.testing.assert_close(dloss, torch.full_like(loss, 1 / 6))
    torch.testing.assert_close(dlp, 2 * expected.flatten() / 6)


def test_conditional_level_regularizers_enter_rloo_advantages_and_gradients():
    # History 0 removes the lower level. Histories 1 and 2 keep a node there
    # and choose between a root and a link. Enumerate all nine pairs of draws.
    theta = torch.tensor(0.29, dtype=torch.double, requires_grad=True)
    upper = torch.stack([theta, -theta]).log_softmax(0)
    lower = torch.stack([2 * theta, -theta]).log_softmax(0)
    upper_p, lower_p = upper.exp(), lower.exp()
    logp = torch.stack([upper[0], upper[1] + lower[0], upper[1] + lower[1]])
    prob = logp.exp()
    active = torch.tensor([0, 1, 1])
    entropy = -(upper_p @ upper) - active * (lower_p @ lower)
    # The upper cell is a root on histories 1 and 2.
    ratio = (upper_p[1] - 0.7).square() + active * (lower_p[0] - 0.3).square()
    loss = torch.tensor([0.1, 1.2, 0.6], dtype=torch.double)
    cost = loss - 0.2 * entropy + 0.8 * ratio
    expected_surrogate = 0
    for pair in product(range(3), repeat=2):
        ids = torch.tensor(pair)
        levels = {
            2: SimpleNamespace(num_nodes=torch.ones_like(ids), expected_roots=upper_p[1].expand(2)),
            1: SimpleNamespace(num_nodes=active[ids], expected_roots=active[ids] * lower_p[0]),
        }
        sample = MatchingSample(None, levels, logp[ids], entropy[ids], {})
        result = rloo_loss(loss[ids], sample, 2, entropy_weight=0.2, ratio_weight=0.8,
                           ratio_target={1: 0.3, 2: 0.7})
        torch.testing.assert_close(result.advantage[:, 0], (cost[ids] - cost[ids.flip(0)]).detach())
        expected_surrogate += prob[ids].prod().detach() * result.surrogate
    actual = torch.autograd.grad(expected_surrogate, theta, retain_graph=True)[0]
    exact = torch.autograd.grad(prob @ cost, theta)[0]
    torch.testing.assert_close(actual, exact, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("copies,loss,message", [
    (1, torch.zeros(2), "at least 2"), (2, torch.zeros(3), "loss must be"),
])
def test_invalid_rloo_batches(copies, loss, message):
    with pytest.raises(ValueError, match=message):
        rloo_loss(loss, [], copies)


@pytest.mark.parametrize("gate", ["none", "magic", "value"])
def test_gate_forward_and_backward_for_root_child_and_link(gate):
    cx = graph_complex(2, [(0, 1)])
    sample = MatchingSampler()(cx, {1: (torch.tensor([2., 0.]), torch.tensor([1.]))}, mode="map")
    reduced = reduce(sample.matching)
    assert reduced.complex.num_cells == [1, 0]
    features = [torch.tensor([[2.], [3.]], requires_grad=True), torch.tensor([[5.]], requires_grad=True)]
    log_q = {0: torch.tensor([-0.4, -0.6], requires_grad=True), 1: torch.tensor([-0.8], requires_grad=True)}
    pool = FeaturePooling(1, 1, layers=1, gate=gate)
    with torch.no_grad():
        for layer in pool.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.weight.fill_(1)
                if layer.bias is not None:
                    layer.bias.zero_()
    value = pool(reduced, features, log_q)[0].sum()
    x = torch.tensor([2., 3., 5.])
    eta = torch.cat(list(log_q.values())).exp().detach() if gate == "value" else torch.ones(3)
    torch.testing.assert_close(value, x @ eta)
    value.backward()
    torch.testing.assert_close(torch.cat([f.grad.flatten() for f in features]), eta)
    if gate == "none":
        assert all(q.grad is None for q in log_q.values())
    else:
        torch.testing.assert_close(torch.cat([q.grad for q in log_q.values()]), x * eta)


def test_missing_multilabel_targets_carry_no_loss_or_gradient():
    logits = torch.zeros(2, 2, requires_grad=True)
    loss = per_graph_loss(logits, torch.tensor([[1., float("nan")], [float("nan"), float("nan")]]), "bce")
    torch.testing.assert_close(loss, torch.tensor([2., 1.]).log())
    loss.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.5, 0.], [0., 0.]]))


def test_zero_entropy_weight_keeps_the_diagnostic_out_of_backward():
    logits = torch.tensor([0.4, -0.2], requires_grad=True)
    entropy = torch.tensor([0.8, 0.8], requires_grad=True)
    sample = MatchingSample(None, {}, logits.log_softmax(0), entropy, None)
    result = rloo_loss(torch.tensor([0., 2.]), sample, 2)
    torch.testing.assert_close(result.entropy, entropy.detach().mean())
    assert torch.autograd.grad(result.surrogate, entropy, allow_unused=True)[0] is None
