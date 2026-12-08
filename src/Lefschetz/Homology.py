"""Homology of (L, mu) over Q, Z_p and Z, for checks and tests (notes, Section 1). Not used by the model.

The boundary over Z is eps = mu+ - mu-, and over Z_2 it is kappa = |mu| mod 2 = eps mod 2.
For a complex with boundary maps d_k (k-cells to (k-1)-cells):

    beta_k(F)  = n_k - rank_F d_k - rank_F d_(k+1)
    torsion of H_(k-1)(Z): the elementary divisors > 1 of d_k

Ranks over Q are computed modulo the prime 2^31 - 1, which is exact unless that prime divides an
elementary divisor (it cannot, for the complexes here). The number of torsion summands of
H_(k-1)(Z) divisible by p is rank_Q d_k - rank_(Z_p) d_k, which is how Z_2 and Z_3 torsion are
checked on whole datasets; homology_z gives the exact torsion coefficients (Smith normal form,
small complexes only).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from .MuLefschetzComplex import MuLefschetzComplex

RATIONAL = 2_147_483_647  # 2^31 - 1: products of two residues fit in int64


def unbatch(cx: MuLefschetzComplex) -> list[MuLefschetzComplex]:
    """The single complexes of a batch, on CPU, in graph order. Synchronises; for checks only."""
    cx = cx.to("cpu")
    ptr = {k: cx.ptr(k).tolist() for k in range(cx.dim + 1)}
    out = []
    for g in range(cx.num_graphs):
        num_cells = [ptr[k][g + 1] - ptr[k][g] for k in range(cx.dim + 1)]

        def local(block: Tensor, k: int, lower: int) -> tuple[Tensor, slice]:
            lo, hi = torch.searchsorted(block[0], torch.tensor(ptr[k][g:g + 2])).tolist()
            shift = block.new_tensor([[ptr[k][g]], [ptr[lower][g]]])
            return block[:, lo:hi] - shift, slice(lo, hi)

        index, plus, minus = {}, {}, {}
        for k in range(1, cx.dim + 1):
            index[k], entries = local(cx.mu_index[k], k, k - 1)
            plus[k], minus[k] = cx.mu_plus[k][entries], cx.mu_minus[k][entries]
        vertex_index = {k: local(block, k, 0)[0] for k, block in cx.vertex_index.items()}
        out.append(MuLefschetzComplex(num_cells, index, plus, minus, vertex_index=vertex_index))
    return out


def boundary(cx: MuLefschetzComplex, k: int) -> np.ndarray:
    """eps_k as a dense (n_k, n_(k-1)) int64 array (rows: k-cells)."""
    out = np.zeros((cx.num_cells[k], cx.num_cells[k - 1]), dtype=np.int64)
    rows, cols = cx.mu_index[k].cpu().numpy()
    np.add.at(out, (rows, cols), cx.eps(k).cpu().numpy())
    return out


def rank_mod(a: np.ndarray, p: int) -> int:
    """Rank of an integer matrix over Z_p (p prime), by Gaussian elimination."""
    a = np.mod(np.asarray(a, dtype=np.int64), p)
    if a.size == 0:
        return 0
    if p == 2:  # rows as bitsets
        pivots: dict[int, int] = {}
        rank = 0
        for row in a:
            bits = int("".join("1" if v else "0" for v in row), 2)
            while bits:
                top = bits.bit_length() - 1
                if top not in pivots:
                    pivots[top] = bits
                    rank += 1
                    break
                bits ^= pivots[top]
        return rank
    rank, (m, n) = 0, a.shape
    for c in range(n):
        if rank == m:
            break
        nonzero = np.flatnonzero(a[rank:, c])
        if nonzero.size == 0:
            continue
        r = rank + nonzero[0]
        a[[rank, r]] = a[[r, rank]]
        a[rank] = a[rank] * pow(int(a[rank, c]), p - 2, p) % p
        below = rank + 1 + np.flatnonzero(a[rank + 1:, c])
        if below.size:
            a[below] = (a[below] - a[below, c:c + 1] * a[rank]) % p
        rank += 1
    return rank


def betti_numbers(cx: MuLefschetzComplex, p: int = 0) -> list[int]:
    """Betti numbers of a single complex over Q (p = 0) or Z_p (p prime)."""
    _single(cx)
    q = RATIONAL if p == 0 else p
    ranks = [0] + [rank_mod(boundary(cx, k), q) for k in range(1, cx.dim + 1)] + [0]
    return [cx.num_cells[k] - ranks[k] - ranks[k + 1] for k in range(cx.dim + 1)]


def torsion_counts(cx: MuLefschetzComplex, p: int) -> list[int]:
    """Number of torsion summands of H_k(Z) whose order is divisible by p, for k = 0..d."""
    _single(cx)
    out = []
    for k in range(cx.dim + 1):
        if k == cx.dim:
            out.append(0)  # H_d of a complex of dimension d is free
            continue
        d = boundary(cx, k + 1)
        out.append(rank_mod(d, RATIONAL) - rank_mod(d, p))
    return out


def homology_z(cx: MuLefschetzComplex) -> tuple[list[int], list[list[int]]]:
    """Exact integral homology of a single (small) complex: Betti numbers and torsion coefficients."""
    _single(cx)
    divisors = [[]] + [elementary_divisors(boundary(cx, k)) for k in range(1, cx.dim + 1)] + [[]]
    betti = [cx.num_cells[k] - len(divisors[k]) - len(divisors[k + 1]) for k in range(cx.dim + 1)]
    torsion = [[t for t in divisors[k + 1] if t > 1] for k in range(cx.dim + 1)]
    return betti, torsion


def elementary_divisors(a: np.ndarray) -> list[int]:
    """Nonzero diagonal of the Smith normal form of an integer matrix, each dividing the next."""
    M = [[int(v) for v in row] for row in np.asarray(a)]
    m = len(M)
    n = len(M[0]) if m else 0
    divisors: list[int] = []
    t = 0
    while t < m and t < n:
        best = None
        for i in range(t, m):
            for j in range(t, n):
                if M[i][j] and (best is None or abs(M[i][j]) < best[0]):
                    best = (abs(M[i][j]), i, j)
        if best is None:
            break
        _, i, j = best
        M[t], M[i] = M[i], M[t]
        if j != t:
            for row in M:
                row[t], row[j] = row[j], row[t]
        while True:
            p, changed = M[t][t], False
            for i in range(t + 1, m):  # clear column t below the pivot
                if M[i][t]:
                    q = M[i][t] // p
                    for jj in range(t, n):
                        M[i][jj] -= q * M[t][jj]
                    if M[i][t]:  # a smaller remainder becomes the pivot
                        M[t], M[i] = M[i], M[t]
                        changed = True
                        break
            if changed:
                continue
            for j in range(t + 1, n):  # clear row t right of the pivot
                if M[t][j]:
                    q = M[t][j] // p
                    for row in M[t:]:
                        row[j] -= q * row[t]
                    if M[t][j]:
                        for row in M:
                            row[t], row[j] = row[j], row[t]
                        changed = True
                        break
            if changed:
                continue
            bad = next((i for i in range(t + 1, m) for j in range(t + 1, n) if M[i][j] % p), None)
            if bad is None:
                break
            for jj in range(t, n):  # the pivot must divide the rest: fold the offending row in
                M[t][jj] += M[bad][jj]
        divisors.append(abs(M[t][t]))
        t += 1
    return sorted(divisors)


def _single(cx: MuLefschetzComplex) -> None:
    if cx.num_graphs != 1:
        raise ValueError("expected a single complex; split batches with unbatch()")
