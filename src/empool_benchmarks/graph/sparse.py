"""Sparse PyG pooling stages for the common graph backbone."""
from __future__ import annotations

from torch_geometric.nn import EdgePooling, SAGPooling, TopKPooling
from torch_geometric.utils import coalesce

from .asap import ASAPPool
from .pooling import IdentityPool, PoolingOperator, PoolingResult


class _SelectionPool(PoolingOperator):
    """Pass scalar weights through PyG's induced-subgraph filter."""

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        x, edges, weights, batch, _, _ = self.pool(
            x, edge_index, edge_attr=edge_weight, batch=batch,
        )
        return PoolingResult(x, edges, batch, weights)


def _fraction(ratio: float) -> float:
    # PyG interprets ratio >= 1 as an absolute node count, including 1.0.
    if not 0 < ratio < 1:
        raise ValueError("ratio must be a fraction strictly between 0 and 1")
    return float(ratio)


class TopKPool(_SelectionPool):
    """Learn a projection and keep ceil(ratio * N) nodes per graph."""

    def __init__(self, channels: int, ratio: float = 0.5):
        super().__init__()
        self.pool = TopKPooling(channels, ratio=_fraction(ratio))


class SAGPool(_SelectionPool):
    """Use PyG's default GraphConv scorer on the unweighted topology."""

    def __init__(self, channels: int, ratio: float = 0.5):
        super().__init__()
        self.pool = SAGPooling(channels, ratio=_fraction(ratio))


class EdgePool(PoolingOperator):
    """Native greedy EdgePooling with adaptive retention.

    PyG scores edges from node features. Unit adjacency uses PyG's coalesced
    topology directly, including loops. For explicit weights, sum the weights
    mapped to each ordered cluster pair, preserving the gradient to each arc.
    """

    def __init__(self, channels: int, *, dropout: float = 0.0, add_to_edge_score: float = 0.5):
        super().__init__()
        self.pool = EdgePooling(channels, dropout=dropout, add_to_edge_score=add_to_edge_score)

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        x, edges, batch, info = self.pool(x, edge_index, batch)
        if edge_weight is not None:
            edges, edge_weight = coalesce(
                info.cluster[edge_index], edge_weight, num_nodes=x.size(0), reduce="sum",
            )
        return PoolingResult(x, edges, batch, edge_weight)


def make_sparse_pools(method: str, channels: int, stages: int = 2, **options) -> list[PoolingOperator]:
    """Build independent stages. Pass only options supported by this method."""
    operators = {"identity": IdentityPool, "topk": TopKPool, "sag": SAGPool,
                 "edge": EdgePool, "asap": ASAPPool}
    if method not in operators:
        raise ValueError(f"unknown sparse pooling method {method!r}, expected one of {tuple(operators)}")
    if stages < 1 or channels < 1:
        raise ValueError("stages and channels must be positive")
    operator = operators[method]
    args = () if operator is IdentityPool else (channels,)
    return [operator(*args, **options) for _ in range(stages)]
