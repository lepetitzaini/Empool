"""Compare the training shortcut to independent full conditional likelihoods on the same draws."""
from importlib import import_module

import pytest
import torch

from Lefschetz.Datasets import Batch, DatasetInfo
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.Model import EmpoolLayer
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.RLOO import rloo_loss
from Lefschetz.Training import Config, Stats, build_model, per_graph_loss, train_step


@pytest.fixture
def mixed_batch():
    # An open disk (ground and interior links), a closed surface, and a path with no 2-cells.
    inputs = [
        [[0, 1, 2], [1, 2, 3]],
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        [[0, 1], [1, 2]],
    ]
    cx = MuLefschetzComplex.disjoint_union([simplicial_complex(faces, dim=2)[0] for faces in inputs])
    rng = torch.Generator().manual_seed(113)
    h = [torch.randn(n, 4, dtype=torch.double, generator=rng, requires_grad=True) for n in cx.num_cells]
    return Batch(cx, h, torch.tensor([[0.5], [-0.7], [1.2]], dtype=torch.double), torch.arange(3))


def perturb_scores(scorer):
    with torch.no_grad():
        for p in scorer.parameters():
            p.uniform_(-0.24, 0.24)


@pytest.mark.integration
@pytest.mark.parametrize("copies,diagnostic,score_mode,device", [
    (2, False, "coupled", "cpu"),
    (4, True, "independent", "cpu"),
    pytest.param(3, False, "coupled", "cuda", marks=[
        pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
])
def test_train_step_matches_full_unshared_rloo(mixed_batch, copies, diagnostic, score_mode, device, monkeypatch):
    batch = mixed_batch.to(torch.device(device))
    cx = batch.complex
    info = DatasetInfo("toy", 2, [4, 4, 4], 1, "regression", "mse", "mae", False)
    cfg = Config(channels=8, encoder_layers=1, pools=2, copies=copies,
                 score_mode=score_mode, log_t1_entropy=diagnostic)
    torch.manual_seed(37)
    model = build_model(cfg, info).double().to(device).train()
    for pool in model.pools:
        perturb_scores(pool.scorer)
        pool.sampler.fallback = None  # count only likelihood factorisations, independent of stragglers
    params = [*model.parameters(), *batch.x]
    mod = import_module("Lefschetz.MatchingSampler")
    kernel_sizes, logdet_sizes = [], []

    def record(sizes, original):
        def apply(matrix, buckets, num_graphs):
            sizes.append(num_graphs)
            return original(matrix, buckets, num_graphs)
        return apply

    stats, seen = Stats(), []
    with monkeypatch.context() as mp:
        mp.setattr(mod._Kernel, "apply", record(kernel_sizes, mod._Kernel.apply))
        mp.setattr(mod._LogDet, "apply", record(logdet_sizes, mod._LogDet.apply))
        with model.register_forward_hook(lambda module, args, output: seen.append(output)):
            torch.manual_seed(640)
            surrogate = train_step(model, batch, cfg, info, stats)
    actual = seen[0]
    grads = torch.autograd.grad(surrogate, params, allow_unused=True)
    assert actual.samples[0].log_prob is None and actual.samples[0].rloo_copies == copies
    assert actual.samples[0].levels[2].log_prob is None
    assert all(s.log_routing is None for s in actual.samples)
    conditional = [lv for i, sample in enumerate(actual.samples) for k, lv in sample.levels.items()
                   if (i, k) != (0, 2) and lv.node_cell.numel()]
    assert conditional
    if diagnostic:
        assert kernel_sizes == [cx.num_graphs] + [len(batch) * copies] * len(conditional)
        assert not logdet_sizes and all(not s.entropy.requires_grad for s in actual.samples)
    else:
        assert not kernel_sizes and logdet_sizes == [len(batch) * copies] * len(conditional)
        assert all(s.entropy is None for s in actual.samples) and "entropy" not in stats.mean()

    torch.manual_seed(640)
    # Treat every copy as a separate input. Nothing can cancel in the sampler on this path.
    full = model(cx.repeat(copies), [h.repeat(copies, 1) for h in batch.x], require_probabilities=True)
    torch.testing.assert_close(actual.prediction, full.prediction)
    for i, (thin, exact) in enumerate(zip(actual.samples, full.samples)):
        for k, lv in thin.levels.items():
            torch.testing.assert_close(lv.parent, exact.levels[k].parent)
            if (i, k) != (0, 2):
                torch.testing.assert_close(lv.log_prob, exact.levels[k].log_prob)
    loss = per_graph_loss(full.prediction, batch.y.repeat(copies, 1), info.loss).reshape(copies, -1)
    cost = loss.detach()
    advantage = torch.stack([cost[s] - torch.cat((cost[:s], cost[s + 1:])).mean(0) for s in range(copies)])
    logp = sum(s.log_prob for s in full.samples).reshape_as(loss)
    reference = (loss + advantage * logp).mean()
    torch.testing.assert_close(surrogate, reference)
    torch.testing.assert_close(grads, torch.autograd.grad(reference, params, allow_unused=True), rtol=1e-9, atol=1e-10)
    assert stats.mean()["objective"] == pytest.approx(cost.mean().item())
    if diagnostic:
        assert stats.mean()["entropy"] == pytest.approx(sum(s.entropy for s in full.samples).mean().item())
    with pytest.raises(ValueError, match="copies must match"):
        rloo_loss(loss.flatten(), actual.samples, copies=loss.numel())
    with pytest.raises(ValueError, match="full probabilities"):
        rloo_loss(loss.flatten(), actual.samples, copies, ratio_weight=0.2)


@pytest.mark.integration
@pytest.mark.parametrize("gate,mode,rule", [("none", "sample", "kappa"), ("value", "sample", "mu"), ("magic", "map", "mu")])
def test_shared_exact_statistics_and_routing_match_unshared(mixed_batch, gate, mode, rule):
    cx, h = mixed_batch.complex, mixed_batch.x
    copies = 4
    torch.manual_seed(921)
    layer = EmpoolLayer(2, 4, gate=gate, rule=rule).double()
    perturb_scores(layer.scorer)
    calls = []
    with layer.scorer.register_forward_pre_hook(lambda module, args: calls.append((args[0], args[1].num_nodes))):
        _, pooled, shared = layer(cx, h, mode, True, torch.Generator().manual_seed(372), copies=copies)
    assert calls[0] == (cx.dim, cx.num_cells[2])
    assert calls[1] == (1, copies * cx.num_cells[0])
    _, target, exact = layer(cx.repeat(copies), [x.repeat(copies, 1) for x in h],
                             mode, True, torch.Generator().manual_seed(372))
    torch.testing.assert_close(pooled, target)
    torch.testing.assert_close(shared.log_routing, exact.log_routing)
    torch.testing.assert_close(shared.log_prob, exact.log_prob)
    torch.testing.assert_close(shared.entropy, exact.entropy)
    if mode == "sample":
        assert shared.levels[2].parent.reshape(copies, -1).lt(0).unique(dim=0).size(0) > 1
    for k, lv in shared.levels.items():
        other = exact.levels[k]
        for field in ("links", "ends", "entry", "node_mask"):
            torch.testing.assert_close(getattr(lv.graph, field), getattr(other.graph, field))
        for field in ("parent", "root", "expected_roots", "root_prob", "link_prob", "log_q_node", "log_q_link"):
            torch.testing.assert_close(getattr(lv, field), getattr(other, field))

    def objective(sample, h_out):
        # Unequal upstream gradients across copies exercise all uses of the shared inverse.
        values = [sample.log_prob, sample.entropy, *sample.log_routing.values(),
                  *(lv.expected_roots for lv in sample.levels.values()), *h_out.values()]
        return sum((v.flatten() * torch.linspace(0.1, 0.9, v.numel(), dtype=v.dtype)).sum() for v in values)

    params = [*layer.parameters(), *h]
    torch.testing.assert_close(torch.autograd.grad(objective(shared, pooled), params, allow_unused=True),
                               torch.autograd.grad(objective(exact, target), params, allow_unused=True),
                               rtol=1e-9, atol=1e-10)


@pytest.mark.integration
def test_empty_shared_rank_and_no_links():
    cx, _ = simplicial_complex([[0], [1]], dim=3)
    features = [torch.zeros(n, 4) for n in cx.num_cells]
    layer = EmpoolLayer(3, 4)
    for request in ("rloo", "rloo_entropy", True):
        _, _, sample = layer(cx, features, "sample", request, copies=3)
        expected = torch.zeros(3)
        if request is True:
            torch.testing.assert_close(sample.log_prob, expected)
        else:
            torch.testing.assert_close(sample.rloo_score, expected)
            assert sample.log_prob is None
        if request != "rloo":
            torch.testing.assert_close(sample.entropy, expected)


@pytest.mark.integration
@pytest.mark.parametrize("entropy,ratio", [(0.2, 0.0), (0.0, 0.7)])
def test_regularized_t1_requests_full_statistics(mixed_batch, entropy, ratio):
    info = DatasetInfo("toy", 2, [4, 4, 4], 1, "regression", "mse", "mae", False)
    cfg = Config(channels=8, pools=1, copies=2, entropy_weight=entropy, ratio_weight=ratio)
    assert cfg.run_name() == cfg.replace(log_t1_entropy=True).run_name()
    torch.manual_seed(47)
    model = build_model(cfg, info).double()
    outputs, stats = [], Stats()
    with model.register_forward_hook(lambda module, args, output: outputs.append(output)):
        train_step(model, mixed_batch, cfg, info, stats).backward()
    sample, = outputs[0].samples
    assert sample.rloo_score is None and sample.log_prob is not None
    assert sample.entropy.requires_grad and sample.levels[2].expected_roots.requires_grad
    assert stats.mean()["entropy"] == pytest.approx(sample.entropy.detach().mean().item())
