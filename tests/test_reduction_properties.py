"""Compare stacked sparse reductions with elementary cancellations on dense integer matrices."""
import numpy as np
import pytest
import torch

from Lefschetz.Homology import betti_numbers, boundary, homology_z
from Lefschetz.Lifting import graph_complex, simplicial_complex
from Lefschetz.MatchingSampler import MatchingSampler
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.Reduction import reduce

pytestmark = pytest.mark.integration


def counts(cx, k):
    block = np.zeros((2, cx.num_cells[k], cx.num_cells[k - 1]), dtype=np.int64)
    rows, cols = cx.mu_index[k].numpy()
    block[0, rows, cols] = cx.mu_plus[k].numpy()
    block[1, rows, cols] = cx.mu_minus[k].numpy()
    return block


def check_cancellations(matching, reduced, track_counts):
    """Eliminate pairs one at a time, with no use of forest roots or transport signs."""
    original = matching.complex
    blocks = {k: counts(original, k) if track_counts else boundary(original, k)
              for k in range(1, original.dim + 1)}
    for k in range(original.dim, 0, -1):
        block = blocks[k]
        for low, high in matching.pairs(k).T.tolist():
            if track_counts:
                p, m = block
                # Multiply the two signed path counts through the pivot in N[t]/(t²-1).
                assert p[high, low] + m[high, low] == 1
                same = np.outer(p[:, low], p[high]) + np.outer(m[:, low], m[high])
                opposite = np.outer(p[:, low], m[high]) + np.outer(m[:, low], p[high])
                dp, dm = (opposite, same) if p[high, low] else (same, opposite)
                p += dp
                m += dm
            else:
                pivot = block[high, low]
                assert abs(pivot) == 1
                block -= pivot * np.outer(block[:, low], block[high])
            block[..., high, :] = 0
            block[..., :, low] = 0
            if k > 1:
                blocks[k - 1][..., low, :] = 0
            if k < original.dim:
                blocks[k + 1][..., :, high] = 0
    for k, block in blocks.items():
        want = block[..., matching.critical(k).numpy(), :][..., matching.critical(k - 1).numpy()]
        got = counts(reduced, k) if track_counts else boundary(reduced, k)
        np.testing.assert_array_equal(got, want, err_msg=f"rank {k}")


def signed_input(cx, generator, mixed):
    signs = [torch.randint(2, (n,), generator=generator).bool() for n in cx.num_cells]
    plus, minus = {}, {}
    for k, (row, col) in cx.mu_index.items():
        flip = signs[k][row] ^ signs[k - 1][col]
        p, m = cx.mu_plus[k], cx.mu_minus[k]
        extra = torch.randint(2, p.shape, generator=generator) if mixed else 0
        plus[k] = torch.where(flip, m, p) + extra
        minus[k] = torch.where(flip, p, m) + extra
    return MuLefschetzComplex(cx.num_cells, cx.mu_index, plus, minus)


def uniform_scores(k, graph):
    return torch.zeros(graph.num_nodes), torch.zeros(graph.num_links)


@pytest.mark.parametrize("dim", [0, 3])
@pytest.mark.parametrize("mode", ["sample", "map"])
def test_points_and_empty_padded_ranks_are_an_identity(dim, mode):
    cx, _ = simplicial_complex([[7], [9]], dim=dim)
    draw = MatchingSampler()(cx, uniform_scores, mode=mode, generator=torch.Generator().manual_seed(31))
    draw.matching.validate()
    result = reduce(draw.matching)
    result.complex.validate()
    assert result.complex.num_cells == [2] + [0] * dim
    assert draw.log_prob.item() == draw.entropy.item() == 0
    src, dst, weight = result.routing(0)
    assert src.tolist() == dst.tolist() == [0, 1]
    torch.testing.assert_close(weight, torch.ones(2))


@pytest.mark.parametrize("shape", ["multigraph", "projective", "tetrahedra"])
@pytest.mark.parametrize("rule", ["mu", "kappa"])
@pytest.mark.parametrize("seed", [17, 41, 89])
def test_three_reductions_against_elementary_cancellation(shape, rule, seed, projective_plane):
    if shape == "multigraph":
        raw = graph_complex(5, [(0, 1), (0, 1), (1, 1), (1, 2), (2, 3)])
    elif shape == "projective":
        raw = projective_plane
        assert homology_z(raw) == ([1, 0, 0], [[], [2], []])
    else:
        raw, _ = simplicial_complex([[0, 1, 2, 3], [0, 1, 2, 4]])
    rng = torch.Generator().manual_seed(seed)
    cx = signed_input(raw, rng, mixed=rule == "kappa")
    cx.validate()
    for _ in range(3):
        sample = MatchingSampler(rule=rule)(cx, uniform_scores, probabilities=False, generator=rng)
        sample.matching.validate(rule)
        result = reduce(sample.matching)
        out = result.complex
        out.validate()
        check_cancellations(sample.matching, out, track_counts=rule == "mu")
        assert homology_z(out) == homology_z(raw)
        assert betti_numbers(out, 2) == betti_numbers(raw, 2)
        for k, n in enumerate(cx.num_cells):
            src, dst, weight = result.routing(k)
            assert ((dst >= 0) & (dst < result.dump)).all()
            assert (weight > 0).all()
            torch.testing.assert_close(torch.zeros(n).index_add_(0, src, weight), torch.ones(n))
        cx = out
