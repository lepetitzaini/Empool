"""Analytical Fisher information of the conditional rooted-forest law.

The score coordinates are [root scores, unique eligible link scores], NOT the
directed successor options used by Wilson sampling. A ground link is its own
coordinate, even when parallel to a root or another ground link.

For an augmented incidence matrix A and weights W, let X = L^-1 A sqrt(W),
where LL^T = AWA^T. The transfer-current kernel K = X^T X is a projection.
The indicator covariance (Fisher) is diag(diag(K)) - K**2, with elementwise
squaring. In full mode we store the off-diagonal squared entries and their
row sums; this evaluates the same covariance in graph Laplacian form, without
subtracting nearly equal numbers when building its diagonal.

No gradients are recorded here: this is a frozen score-space metric for an
outer projected natural-gradient solve, not a replacement sampling law.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .MatchingSampler import _Blocks


@dataclass
class FisherBucket:
    """One size class, using a sentinel index for missing score coordinates."""

    score_index: Tensor
    valid: Tensor
    marginals: Tensor
    diagonal: Tensor
    coupling: Tensor | None

    def matvec(self, z: Tensor) -> Tensor:
        out = self.diagonal * z
        if self.coupling is not None:
            out = out - torch.bmm(self.coupling, z.unsqueeze(-1)).squeeze(-1)
        return out.masked_fill(~self.valid, 0)

    def project(self, z: Tensor) -> Tensor:
        z = z.masked_fill(~self.valid, 0)
        mean = z.sum(-1, keepdim=True) / self.valid.sum(-1, keepdim=True).clamp_min(1)
        return (z - mean).masked_fill(~self.valid, 0)


def _tree_basis_qr(logw: Tensor, u: Tensor, v: Tensor, valid: Tensor,
                   active: int, width: int) -> Tensor:
    """Stable whitening in maximum-weight spanning-tree coordinates.

    Ground is the vertex 'width'. Kruskal and tree paths are small host-side
    operations, reserved for the reference/fallback path. In a maximum-weight
    tree, every non-tree edge is no heavier than any tree edge on its path.
    Thus every entry of the weighted coordinate matrix is in [-1, 1], and
    includes the identity tree columns, even if absolute weights underflow.
    """
    logs = logw.detach().cpu().tolist()
    us, vs = u.cpu().tolist(), v.cpu().tolist()
    present = valid.cpu().tolist()
    parent = list(range(width + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    options = [i for i, ok in enumerate(present) if ok and logs[i] != float("-inf")]
    adjacency: list[list[tuple[int, int, int]]] = [[] for _ in parent]
    tree = []
    for i in sorted(options, key=lambda i: logs[i], reverse=True):
        a, b = find(us[i]), find(vs[i])
        if a == b:
            continue
        parent[a] = b
        row = len(tree)
        tree.append(i)
        adjacency[us[i]].append((vs[i], row, 1))
        adjacency[vs[i]].append((us[i], row, -1))
        if len(tree) == active:
            break
    if len(tree) != active:
        raise RuntimeError("Forest Fisher: augmented incidence is rank deficient")

    rows, cols, signs = [], [], []
    for i in options:
        start, goal = us[i], vs[i]
        stack = [(start, -1, [])]
        while stack:
            node, prev, path = stack.pop()
            if node == goal:
                for row, sign in path:
                    rows.append(row)
                    cols.append(i)
                    signs.append(sign)
                break
            for nxt, row, sign in adjacency[node]:
                if nxt != prev:
                    stack.append((nxt, node, path + [(row, sign)]))
    device = logw.device
    r = torch.tensor(rows, device=device, dtype=torch.long)
    c = torch.tensor(cols, device=device, dtype=torch.long)
    t = torch.tensor(tree, device=device, dtype=torch.long)
    sign = torch.tensor(signs, device=device, dtype=logw.dtype)
    coords = logw.new_zeros((active, logw.numel()))
    coords[r, c] = sign * torch.exp(0.5 * (logw[c] - logw[t[r]]).clamp_max(0))
    q, _ = torch.linalg.qr(coords.T.contiguous(), mode="reduced")
    out = logw.new_zeros((width, logw.numel()))
    out[:active] = q.T
    return out.masked_fill(~valid.unsqueeze(0), 0)


def _whiten(matrix: Tensor, weight: Tensor, u: Tensor, v: Tensor,
            valid: Tensor, counts: Tensor, check: bool) -> tuple[Tensor, Tensor]:
    """Batched Jacobi-scaled Cholesky and endpoint gathers, no dense incidence."""
    n, s, _ = matrix.shape
    active = torch.arange(s, device=matrix.device)[None, :] < counts[:, None]
    diag = matrix.diagonal(dim1=-2, dim2=-1)
    safe = torch.isfinite(diag) & (diag > 0)
    failed = ~safe.all(-1)
    if s == 1:
        denom = torch.where(safe, diag, 1)
        x = (weight / denom).sqrt().masked_fill(u == v, 0).unsqueeze(1)
    else:
        d = torch.where(safe, diag, 1).rsqrt()
        scaled = (d.unsqueeze(-1) * matrix) * d.unsqueeze(-2)
        eye = torch.eye(s, device=matrix.device, dtype=matrix.dtype)
        finite = torch.isfinite(scaled).all(dim=(-1, -2))
        failed = failed | ~finite
        scaled = torch.where(failed[:, None, None], eye, scaled)
        chol, info = torch.linalg.cholesky_ex(scaled, check_errors=False)
        failed = failed | (info != 0)
        chol = torch.where(failed[:, None, None], eye, chol)
        basis = torch.linalg.solve_triangular(chol, torch.diag_embed(d), upper=False)
        # Index s denotes ground: its augmented incidence column is zero.
        basis = torch.cat((basis, basis.new_zeros((n, s, 1))), dim=-1)
        gather_u = u[:, None, :].expand(-1, s, -1)
        gather_v = v[:, None, :].expand(-1, s, -1)
        x = (basis.gather(-1, gather_u) - basis.gather(-1, gather_v)) * weight.sqrt()[:, None, :]
    x = x.masked_fill(~active[:, :, None] | ~valid[:, None, :], 0)
    failed = failed | ~torch.isfinite(x).all(dim=(-1, -2))
    if check:
        err = (torch.bmm(x, x.transpose(1, 2)) - torch.diag_embed(active.to(x.dtype))).abs()
        tol = 5e-9 if x.dtype == torch.float64 else 2e-3
        failed = failed | (err.amax(dim=(-1, -2)) > tol)
    return x, failed


@dataclass
class _PendingBucket:
    index: Tensor
    valid: Tensor
    logw: Tensor
    u: Tensor
    v: Tensor
    counts: Tensor
    x: Tensor
    failed: Tensor


class FisherMetric:
    """Frozen block-diagonal score covariance.

    Reuse the sampler's _Blocks and compact node/link indices from the SAME
    conditional law. e1s must equal e0 for ground links; inter identifies
    interior links. Scores must already have undergone sampler conditioning
    (including bounds, if enabled). Roots are finite; -inf links are allowed.

    full: exact Fisher; diagonal: exact marginal variances, no quadratic
    score-space storage. FP64 is the default for reliable extreme regimes.
    gauge projection is per supplied sampler block (not per entire batch).
    """

    def __init__(self, buckets: list[FisherBucket], size: int, prototype: Tensor,
                 mode: str, fallback_count: int) -> None:
        self.buckets = buckets
        self.size = size
        self.prototype = prototype
        self.mode = mode
        self.fallback_count = fallback_count

    @classmethod
    @torch.no_grad()
    def from_blocks(cls, blocks: _Blocks, root_score: Tensor, link_score: Tensor,
                    e0: Tensor, e1s: Tensor, inter: Tensor, *,
                    mode: str = "full", factorization: str = "cholesky",
                    dtype: torch.dtype = torch.float64,
                    check_orthogonality: bool = True) -> FisherMetric:
        if mode not in ("full", "diagonal"):
            raise ValueError("mode must be full or diagonal")
        if factorization not in ("cholesky", "qr"):
            raise ValueError("factorization must be cholesky or qr")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Fisher calculation requires float32 or float64")
        if root_score.ndim != 1 or link_score.ndim != 1:
            raise ValueError("expected flat root and unique link scores")
        n, m = root_score.numel(), link_score.numel()
        if n != blocks.group.numel() or any(t.shape != (m,) for t in (e0, e1s, inter)):
            raise ValueError("scores and endpoints do not match sampler layout")
        device = root_score.device
        if any(t.device != device for t in (link_score, e0, e1s, inter, blocks.group)):
            raise ValueError("all scores, topology and blocks must share a device")
        score = torch.cat((root_score, link_score)).to(dtype=dtype)
        finite_roots = torch.isfinite(score[:n]).all()
        valid_links = (~torch.isnan(score[n:]) & (score[n:] != float("inf"))).all()
        if not bool(finite_roots & valid_links):
            raise ValueError("roots must be finite; links must be finite or -inf")
        # Disable autocast even when invoked inside a mixed-precision model.
        with torch.autocast(device_type=device.type, enabled=False):
            return cls._build(blocks, score, n, e0, e1s, inter, mode, factorization,
                              check_orthogonality)

    @classmethod
    def _build(cls, blocks: _Blocks, score: Tensor, n: int, e0: Tensor,
               e1s: Tensor, inter: Tensor, mode: str, factorization: str,
               check: bool) -> FisherMetric:
        total = score.numel()
        device = score.device
        prototype = score.new_empty(0)
        if total == 0:
            return cls([], 0, prototype, mode, 0)
        group = torch.cat((blocks.group, blocks.group[e0]))
        groups = blocks.count.numel()
        # Uniform shifts do not change the law (every augmented tree has
        # exactly count selected options). Remove the largest score per block.
        shift = score.new_full((groups,), -float("inf"))
        shift.scatter_reduce_(0, group, score, reduce="amax", include_self=True)
        logw = score - shift[group]
        weight = logw.exp()
        matrix = (blocks.matrix(weight[:n], weight[n:], e0, e1s, inter)
                  if factorization == "cholesky" else None)
        order = group.argsort(stable=True)
        score_count = torch.bincount(group, minlength=groups)
        starts = score_count.cumsum(0) - score_count
        # Root endpoints: node/ground. Ground links likewise node/ground.
        us = torch.cat((blocks.local, blocks.local[e0], blocks.local.new_zeros(1)))
        vs = torch.cat((torch.full_like(blocks.local, -1),
                        torch.where(inter, blocks.local[e1s], -1), blocks.local.new_full((1,), -1)))
        padded_order = torch.cat((order, order.new_tensor([total])))
        padded_logw = torch.cat((logw, logw.new_full((1,), -float("inf"))))
        pending: list[_PendingBucket] = []
        # One host read for all padded score widths, rather than per bucket.
        host_counts = score_count.cpu()
        for s, k, m0, _, members, counts in blocks.buckets:
            q = int(host_counts[members.cpu()].max())
            slot = torch.arange(q, device=device)[None, :]
            valid = slot < score_count[members, None]
            positions = torch.where(valid, starts[members, None] + slot, total)
            index = padded_order[positions]
            u = us[index]
            v = vs[index]
            v = torch.where(v >= 0, v, s)
            logs = padded_logw[index]
            if factorization == "cholesky":
                block = matrix[m0:m0 + k * s * s].view(k, s, s)
                x, failed = _whiten(block, logs.exp(), u, v, valid, counts, check)
            else:
                x = score.new_zeros((k, s, q))
                failed = torch.ones(k, dtype=torch.bool, device=device)
            pending.append(_PendingBucket(index, valid, logs, u, v, counts, x, failed))

        # Aggregate failure flags in one host transfer. Only ill-conditioned
        # blocks (or explicit QR reference mode) take the host traversal path.
        flags = torch.cat([p.failed for p in pending]).cpu().tolist()
        buckets = []
        offset = fallback_count = 0
        for p in pending:
            k, s, _ = p.x.shape
            for i, failed in enumerate(flags[offset:offset + k]):
                if failed:
                    p.x[i] = _tree_basis_qr(p.logw[i], p.u[i], p.v[i],
                                           p.valid[i], int(p.counts[i]), s)
                    if factorization == "cholesky":
                        fallback_count += 1
            offset += k
            marginal = p.x.square().sum(1).clamp(0, 1).masked_fill(~p.valid, 0)
            if mode == "full":
                coupling = torch.bmm(p.x.transpose(1, 2), p.x).square()
                coupling.diagonal(dim1=-2, dim2=-1).zero_()
                coupling.masked_fill_(~(p.valid[:, :, None] & p.valid[:, None, :]), 0)
                diagonal = coupling.sum(-1)
            else:
                coupling = None
                diagonal = marginal * (1 - marginal)
            buckets.append(FisherBucket(p.index, p.valid, marginal, diagonal, coupling))
        return cls(buckets, total, prototype, mode, fallback_count)

    def _flat(self, name: str) -> Tensor:
        out = self.prototype.new_zeros(self.size + 1)
        for bucket in self.buckets:
            out.index_add_(0, bucket.score_index.flatten(), getattr(bucket, name).flatten())
        return out[:-1]

    @property
    def marginals(self) -> Tensor:
        return self._flat("marginals")

    @property
    def diagonal(self) -> Tensor:
        return self._flat("diagonal")

    def _apply(self, vector: Tensor, *, project: bool) -> Tensor:
        if vector.shape != (self.size,) or vector.device != self.prototype.device:
            raise ValueError("expected a flat score vector on the metric device")
        if not vector.is_floating_point():
            raise ValueError("score vector must be floating point")
        with torch.autocast(device_type=vector.device.type, enabled=False):
            padded = torch.cat((vector.to(self.prototype.dtype), self.prototype.new_zeros(1)))
            out = padded.new_zeros(self.size + 1)
            for bucket in self.buckets:
                z = padded[bucket.score_index]
                result = bucket.project(z) if project else bucket.matvec(z)
                out.index_add_(0, bucket.score_index.flatten(), result.flatten())
            return out[:-1].to(vector.dtype)

    def matvec(self, vector: Tensor) -> Tensor:
        return self._apply(vector, project=False)

    def project(self, vector: Tensor) -> Tensor:
        return self._apply(vector, project=True)
