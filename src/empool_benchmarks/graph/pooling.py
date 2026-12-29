"""Shared graph pooling contract for sparse and dense adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from Lefschetz import MuLefschetzComplex


def graph_edges(cx: MuLefschetzComplex, *, validate: bool = True) -> Tensor:
    """Return directed PyG COO. Keep each loop once and each parallel edge separately."""
    if cx.dim != 1:
        raise ValueError("graph benchmarks require lifting='graph' (dimension 1)")
    rows, vertices = cx.mu_index[1]
    # Incidences are sorted by cell. A loop has one entry of multiplicity two.
    m = cx.num_cells[1]
    mu = cx.mu(1).long()
    if validate:
        degree = rows.new_zeros(m).index_add_(0, rows, mu)
        if not (degree == 2).all():
            raise ValueError("each graph edge needs two endpoints counting multiplicity")
    if vertices.numel() == 2 * m:
        ends = vertices.reshape(m, 2).t()
        return torch.cat((ends, ends.flip(0)), dim=1)
    ends = vertices.repeat_interleave(mu, output_size=2 * m).reshape(m, 2).t()
    return torch.cat((ends, ends.flip(0)[:, ends[0] != ends[1]]), dim=1)


@dataclass
class PoolingResult:
    """One pooled disjoint union, with the original graph IDs in batch.

    edge_weight is a scalar per directed COO entry, or None for unit weights.
    state is forwarded to the next operator (e.g. the reduced complex).
    sample is retained for the training objective, separate from scalar losses.
    """
    x: Tensor
    edge_index: Tensor
    batch: Tensor
    edge_weight: Tensor | None = None
    aux_losses: dict[str, Tensor] = field(default_factory=dict)
    state: object | None = None
    sample: object | None = None

    @classmethod
    def from_dense(cls, x: Tensor, adj: Tensor, **kwargs) -> PoolingResult:
        """Convert [B,K,C] and [B,K,K] for K real clusters per graph.

        Rows are sources. Keep isolated clusters and all nonzero weights,
        including the diagonal. Adapters must remove padding before use.
        """
        if x.ndim != 3 or adj.shape != (x.size(0), x.size(1), x.size(1)):
            raise ValueError("expected x [B,K,C] and adj [B,K,K]")
        b, k, _ = x.shape
        # Keep local indices intact for autograd when offsetting batched edges.
        graph, src, dst = adj.nonzero(as_tuple=True)
        weight = adj[graph, src, dst]
        offset = graph * k
        edge_index = torch.stack((src + offset, dst + offset))
        batch = torch.arange(b, device=x.device).repeat_interleave(k)
        return cls(x.flatten(0, 1), edge_index, batch, weight, **kwargs)

    def validate(self, num_graphs: int, channels: int) -> None:
        """Check an adapter's output before using it for messages and readout."""
        x, edges, batch, w = self.x, self.edge_index, self.batch, self.edge_weight
        if x.ndim != 2 or x.size(1) != channels or not x.is_floating_point():
            raise ValueError(f"expected floating node features [N,{channels}]")
        if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2:
            raise ValueError("edge_index must be long [2,E]")
        if batch.dtype != torch.long or batch.shape != (x.size(0),):
            raise ValueError("batch must be long [N]")
        if edges.device != x.device or batch.device != x.device:
            raise ValueError("features, edges and batch must share a device")
        if w is not None:
            if w.shape != (edges.size(1),) or not w.is_floating_point() or w.device != x.device:
                raise ValueError("edge_weight must be floating [E] on the feature device")
            if not (torch.isfinite(w) & (w >= 0)).all():
                raise ValueError("GCN edge weights must be finite and nonnegative")
        if not torch.equal(batch.unique(), torch.arange(num_graphs, device=x.device)):
            raise ValueError("each graph must retain at least one node and its original batch ID")
        if ((edges < 0) | (edges >= x.size(0))).any():
            raise ValueError("edge_index contains an invalid endpoint")
        if not torch.equal(batch[edges[0]], batch[edges[1]]):
            raise ValueError("cross-graph edge in pooled graph")
        for name, loss in self.aux_losses.items():
            if not isinstance(name, str) or not name or not isinstance(loss, Tensor) or loss.ndim:
                raise ValueError("aux_losses must map nonempty names to scalar tensors")
            if not loss.is_floating_point() or loss.device != x.device:
                raise ValueError("auxiliary losses must be floating on the feature device")


class PoolingOperator(nn.Module, ABC):
    """Preserve feature width and graph identity. Return the new topology and weights.

    batch maps nodes to positions in the input batch. graph_ids maps those
    positions to dataset IDs (possibly on CPU). The initial state is the
    native graph complex. Replace or discard it whenever the topology changes.
    """
    @abstractmethod
    def forward(
        self, x: Tensor, edge_index: Tensor, batch: Tensor, edge_weight: Tensor | None = None,
        *, state: object | None = None, graph_ids: Tensor | None = None,
    ) -> PoolingResult:
        raise NotImplementedError


class IdentityPool(PoolingOperator):
    """No-pooling control with the same GCN depth and readouts."""
    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        return PoolingResult(x, edge_index, batch, edge_weight, state=state)
