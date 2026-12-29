"""Check analytical Fisher blocks against explicit augmented spanning trees."""
from itertools import combinations

import pytest
import torch

from Lefschetz.Fisher import FisherMetric
from Lefschetz.MatchingSampler import _Blocks


pytestmark = pytest.mark.unit

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.cuda,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
]


def _layout(counts, ends, device, split):
    count = torch.tensor(counts, dtype=torch.long, device=device)
    node_graph = torch.repeat_interleave(
        torch.arange(len(counts), device=device), count, output_size=sum(counts))
    e0, e1 = torch.tensor(ends, dtype=torch.long, device=device).reshape(-1, 2).unbind(1)
    inter = e1 >= 0
    e1s = torch.where(inter, e1, e0)
    blocks = _Blocks.for_links(count, count.cpu(), node_graph, e0, e1s, split)
    return blocks, e0, e1s, inter


def _exact(counts, ends, a, b):
    """Independent explicit enumeration; repeated endpoints are distinct options."""
    score = torch.cat((a.detach(), b.detach()))
    mean = torch.zeros_like(score)
    cov = score.new_zeros((score.numel(), score.numel()))
    offset = 0
    for n in counts:
        if n == 0:
            continue
        ids = list(range(offset, offset + n))
        endpoints = [(i, n) for i in range(n)]
        for j, (u, v) in enumerate(ends):
            if offset <= u < offset + n:
                ids.append(a.numel() + j)
                endpoints.append((u - offset, v - offset if v >= 0 else n))
        index = torch.tensor(ids, device=score.device, dtype=torch.long)
        local_score = score[index]
        eligible = [i for i, ok in enumerate(torch.isfinite(local_score).tolist()) if ok]
        trees = []
        for pick in combinations(eligible, n):
            parent = list(range(n + 1))

            def find(i):
                while parent[i] != i:
                    i = parent[i]
                return i

            for i in pick:
                u, v = endpoints[i]
                x, y = find(u), find(v)
                if x == y:
                    break
                parent[x] = y
            else:
                trees.append(pick)
        choices = torch.tensor(trees, dtype=torch.long, device=score.device)
        features = score.new_zeros((len(trees), len(ids))).scatter_(1, choices, 1)
        p = local_score[choices].sum(1).softmax(0)
        marginal = p @ features
        centered = features - marginal
        mean[index] = marginal
        cov[index[:, None], index[None, :]] = (centered.T * p) @ centered
        offset += n
    return mean, cov


# Graph 0 has interleaved disconnected components. Graph 1 is empty; graph 2
# has 3 nodes; graph 3 is a singleton with parallel ground links; graph 4 has
# 2 nodes. Link order interleaves graphs/components deliberately.
COUNTS = [4, 0, 3, 1, 2]
ENDS = [(0, 2), (4, 5), (7, -1), (1, 3), (0, 2), (4, 6),
        (0, -1), (7, -1), (5, -1), (8, 9), (8, -1), (3, -1)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("factorization", ["cholesky", "qr"])
@pytest.mark.parametrize("mode", ["full", "diagonal"])
def test_fisher_enumeration(device, split, factorization, mode):
    blocks, e0, e1s, inter = _layout(COUNTS, ENDS, device, split)
    a = torch.linspace(-2, 1, sum(COUNTS), dtype=torch.float64, device=device)
    b = torch.linspace(1, -3, len(ENDS), dtype=torch.float64, device=device)
    b[4] = -float("inf")
    a.requires_grad_()
    b.requires_grad_()
    metric = FisherMetric.from_blocks(blocks, a, b, e0, e1s, inter,
                                      mode=mode, factorization=factorization)
    expected_mean, expected_cov = _exact(COUNTS, ENDS, a, b)
    torch.testing.assert_close(metric.marginals, expected_mean, atol=1e-10, rtol=1e-9)
    torch.testing.assert_close(metric.diagonal, expected_cov.diag(), atol=1e-10, rtol=1e-9)
    assert metric.fallback_count == 0
    assert not metric.marginals.requires_grad
    assert not metric.diagonal.requires_grad

    z = torch.linspace(-1.1, 2.7, metric.size, dtype=a.dtype, device=device)
    expected = expected_cov @ z if mode == "full" else expected_cov.diag() * z
    torch.testing.assert_close(metric.matvec(z), expected, atol=1e-10, rtol=1e-9)
    if mode == "full":
        # Check every column, not just one random direction.
        eye = torch.eye(metric.size, dtype=a.dtype, device=device)
        actual = torch.stack([metric.matvec(col) for col in eye], dim=1)
        torch.testing.assert_close(actual, expected_cov, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(metric.matvec(torch.ones_like(z)), torch.zeros_like(z),
                                   atol=1e-10, rtol=0)
        assert bool((z @ metric.matvec(z)) >= -1e-10)
    else:
        assert all(bucket.coupling is None for bucket in metric.buckets)

    projected = metric.project(z)
    torch.testing.assert_close(metric.project(projected), projected, atol=1e-12, rtol=0)
    group = torch.cat((blocks.group, blocks.group[e0]))
    sums = projected.new_zeros(blocks.count.numel()).index_add_(0, group, projected)
    torch.testing.assert_close(sums, torch.zeros_like(sums), atol=1e-12, rtol=0)
    if mode == "full":
        torch.testing.assert_close(metric.matvec(projected), metric.matvec(z), atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_fisher_near_singular_fallback(device):
    # The ungrounded triangle Laplacian loses its tiny grounding in FP64.
    # The tree-coordinate reference stays well conditioned.
    ends = [(0, 1), (1, 2), (2, 0)]
    blocks, e0, e1s, inter = _layout([3], ends, device, False)
    a = torch.full((3,), -80.0, dtype=torch.float64, device=device)
    b = torch.zeros(3, dtype=a.dtype, device=device)
    mean, cov = _exact([3], ends, a, b)
    z = torch.arange(6, dtype=a.dtype, device=device)
    for global_shift in (0, 1000):
        metric = FisherMetric.from_blocks(blocks, a + global_shift, b + global_shift,
                                          e0, e1s, inter)
        assert metric.fallback_count == 1
        torch.testing.assert_close(metric.marginals, mean, atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(metric.matvec(z), cov @ z, atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_fisher_empty_and_singletons(device):
    blocks, e0, e1s, inter = _layout([0, 0], [], device, False)
    a = torch.empty(0, dtype=torch.float64, device=device)
    metric = FisherMetric.from_blocks(blocks, a, a, e0, e1s, inter)
    assert metric.size == 0
    assert metric.marginals.numel() == 0
    assert metric.diagonal.numel() == 0
    assert metric.matvec(a).numel() == 0
    assert metric.project(a).numel() == 0

    blocks, e0, e1s, inter = _layout([1, 1], [], device, False)
    a = torch.tensor([2.0, -5.0], dtype=torch.float64, device=device)
    metric = FisherMetric.from_blocks(blocks, a, a[:0], e0, e1s, inter)
    torch.testing.assert_close(metric.marginals, torch.ones_like(a))
    torch.testing.assert_close(metric.diagonal, torch.zeros_like(a))
    torch.testing.assert_close(metric.matvec(a), torch.zeros_like(a))
    torch.testing.assert_close(metric.project(a), torch.zeros_like(a))


@pytest.mark.parametrize("device", DEVICES)
def test_fisher_float32_and_vector_dtype(device):
    blocks, e0, e1s, inter = _layout(COUNTS, ENDS, device, True)
    a = torch.linspace(-1, 1, sum(COUNTS), device=device)
    b = torch.linspace(1, -1, len(ENDS), device=device)
    metric = FisherMetric.from_blocks(blocks, a, b, e0, e1s, inter, dtype=torch.float32)
    mean, cov = _exact(COUNTS, ENDS, a.double(), b.double())
    z = torch.linspace(-1, 1, metric.size, device=device)
    assert metric.matvec(z).dtype == z.dtype
    assert metric.diagonal.dtype == torch.float32
    torch.testing.assert_close(metric.marginals.double(), mean, atol=2e-5, rtol=5e-5)
    torch.testing.assert_close(metric.matvec(z).double(), cov @ z.double(), atol=2e-5, rtol=5e-5)
