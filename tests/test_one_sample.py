"""The auxiliary forest is local to a single main sampling history."""
from types import SimpleNamespace

import pytest
import torch

from Lefschetz import MatchingSampler, one_sample_loss, simplicial_complex
from Lefschetz.MatchingSampler import _follow
from Lefschetz.OneSample import score_difference
from Lefschetz.Training import Config


@pytest.mark.statistical
def test_paired_draw_joint_law():
    # A single edge with unit weights has three equiprobable rooted forests.
    count = 8192
    nodes = torch.arange(2 * count)
    host = torch.full((count,), 2)
    target = torch.cat([nodes, nodes ^ 1])
    main, aux, _ = MatchingSampler()._paired_draw(
        nodes.repeat(2), torch.zeros(4 * count), target,
        nodes // 2, host, 2, torch.Generator().manual_seed(123))

    root, _, aux_root = _follow(target[main], 2, auxiliary=target[aux])

    def state(choice, roots):
        use_link = choice >= nodes.numel()
        assert torch.equal(roots, torch.where(use_link, nodes ^ 1, nodes))
        assert torch.equal(choice % nodes.numel(), nodes)
        return use_link[::2].long() + 2 * use_link[1::2].long()

    joint = torch.bincount(3 * state(main, root) + state(aux, aux_root), minlength=9) / count
    torch.testing.assert_close(joint, torch.full((9,), 1 / 9), atol=0.02, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("method", ["rb", "mc"])
def test_only_main_controls_next_graph(method, monkeypatch):
    cx, _ = simplicial_complex([[0, 1, 2]])
    sampler = MatchingSampler()
    seen = []
    draw = sampler._paired_draw

    def paired(node, logw, target, node_graph, host, n_max, generator):
        if node_graph.numel() == 1:
            # Main uses the first ground link, auxiliary keeps the face critical.
            return torch.tensor([1]), torch.tensor([0]), 1
        assert logw.numel() == 3 + 2 * 2
        return draw(node, logw, target, node_graph, host, n_max, generator)

    def scores(k, graph):
        seen.append((k, graph.links.tolist()))
        return torch.zeros(graph.num_nodes), torch.zeros(graph.num_links)

    monkeypatch.setattr(MatchingSampler, "_paired_draw", staticmethod(paired))
    sample = sampler(cx, scores, probabilities=method)
    assert seen == [(2, [0, 1, 2]), (1, [1, 2])]
    assert sample.log_prob is None and sample.entropy is None
    torch.testing.assert_close(sample.score_delta, sum(l.score_delta for l in sample.levels.values()))


@pytest.mark.unit
@pytest.mark.parametrize("size", [1, 3])
def test_surrogate_detaches_advantage_and_accumulates_blocks(size):
    loss = torch.arange(1, size + 1, dtype=torch.float32, requires_grad=True)
    deltas = [torch.randn(size, requires_grad=True) for _ in range(2)]
    samples = [SimpleNamespace(score_delta=d) for d in deltas]
    value = one_sample_loss(loss, samples)
    value.backward()
    torch.testing.assert_close(loss.grad, torch.ones_like(loss) / size)
    baseline = (loss.sum() - loss) / (size - 1) if size > 1 else 0
    for d in deltas:
        torch.testing.assert_close(d.grad, (loss - baseline) / size)


@pytest.mark.unit
def test_invalid_one_sample_configs():
    for option in ("entropy_weight", "ratio_weight", "log_t1_entropy"):
        with pytest.raises(ValueError, match="entropy"):
            Config(estimator="rb", **{option: 1})


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_root_marginalization():
    def run(device):
        w = torch.tensor([1100., 1099., -1200., 1., 2.], device=device, requires_grad=True)
        # First tree joins two nodes. Third node goes to the fixed outside.
        delta = score_difference(w, torch.arange(3, device=device), torch.tensor([0, 3, 4], device=device),
                                 torch.tensor([0, 0, 3], device=device), torch.zeros(3, dtype=torch.long, device=device), 1)
        delta.sum().backward()
        return delta.cpu(), w.grad.cpu()

    torch.testing.assert_close(run("cuda"), run("cpu"))
