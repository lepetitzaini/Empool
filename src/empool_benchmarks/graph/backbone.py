"""Common GCN for graph-level prediction with interchangeable pooling stages."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv, global_add_pool, global_mean_pool
from torch_geometric.utils import add_self_loops

from Lefschetz import CellEmbedding
from Lefschetz.data import Batch

from .pooling import IdentityPool, PoolingOperator, PoolingResult, graph_edges


class GraphOutput(NamedTuple):
    prediction: Tensor                 # raw [num_graphs, out_channels]
    aux_losses: dict[str, Tensor]      # unweighted, keyed by pool index and name
    samples: list[object | None]       # aligned with the pooling stages
    sizes: list[tuple[int, int]]       # (nodes, directed COO entries), including input


class GCNBlock(nn.Module):
    """GCN layers on one topology. Only messages see the additional identity."""
    def __init__(self, channels: int, layers: int, dropout: float):
        super().__init__()
        self.convs = nn.ModuleList(
            GCNConv(channels, channels, cached=False, add_self_loops=False)
            for _ in range(layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph: PoolingResult) -> Tensor:
        # Explicit A + I keeps genuine loops and their weights, even repeated loops.
        x = graph.x
        edges, weight = add_self_loops(graph.edge_index, graph.edge_weight,
                                       fill_value=1., num_nodes=x.size(0))
        if weight is not None:
            weight = weight.to(x.dtype)
        for conv in self.convs:
            x = self.dropout(torch.relu(conv(x, edges, edge_weight=weight)))
        return x


class GCNBackbone(nn.Module):
    """Vertex embedding -> encoder -> (pool -> GCN block)* -> readout -> head.

    Pass data.info.in_channels[0] as in_channels. Each operator owns its
    parameters. With pools=None the control uses two identity stages.
    An empty sequence gives the encoder alone. Validation synchronises on
    CUDA and can be disabled after checking a new adapter.
    """
    def __init__(
        self,
        in_channels: int | Sequence[int],
        out_channels: int,
        pools: Sequence[PoolingOperator] | None = None,
        *,
        channels: int = 64,
        encoder_layers: int = 2,
        block_layers: int = 1,
        jk: Literal["cat", "last"] = "cat",
        readout: Literal["sum", "mean"] = "sum",
        head_layers: int = 2,
        dropout: float = 0.0,
        validate: bool = True,
    ):
        super().__init__()
        if min(channels, out_channels, encoder_layers, block_layers, head_layers) < 1:
            raise ValueError("widths and layer counts must be positive")
        if jk not in ("cat", "last") or readout not in ("sum", "mean"):
            raise ValueError("expected jk='cat' or 'last' and readout='sum' or 'mean'")
        if pools is None:
            pools = [IdentityPool(), IdentityPool()]
        if not all(isinstance(p, PoolingOperator) for p in pools):
            raise TypeError("each pool must implement PoolingOperator")
        self.channels, self.jk, self.validate = channels, jk, validate
        self.readout = global_add_pool if readout == "sum" else global_mean_pool
        self.embed = CellEmbedding(0, [in_channels], channels)
        self.encoder = GCNBlock(channels, encoder_layers, dropout)
        self.pools = nn.ModuleList(pools)
        self.blocks = nn.ModuleList(GCNBlock(channels, block_layers, dropout) for _ in pools)

        width = channels * (1 + len(pools)) if jk == "cat" else channels
        head = []
        for _ in range(head_layers - 1):
            head.extend([nn.Linear(width, channels), nn.ReLU(), nn.Dropout(dropout)])
            width = channels
        self.head = nn.Sequential(*head, nn.Linear(width, out_channels))

    def forward(self, batch: Batch, edge_weight: Tensor | None = None) -> GraphOutput:
        """Optional weights follow graph_edges(batch.complex) in directed COO order.

        Only vertex inputs enter the shared encoder. In particular, categorical
        bond IDs are never interpreted as scalar adjacency weights.
        """
        cx = batch.complex
        edges = graph_edges(cx, validate=self.validate)
        x, = self.embed(cx, batch.x)
        graph = PoolingResult(x, edges, cx.graph[0], edge_weight, state=cx)
        if self.validate:
            graph.validate(len(batch), self.channels)
        x = self.encoder(graph)
        sizes = [(x.size(0), edges.size(1))]
        losses, samples, features = {}, [], []
        for i, (pool, block) in enumerate(zip(self.pools, self.blocks)):
            if self.jk == "cat":
                features.append(self.readout(x, graph.batch, size=len(batch)))
            graph = pool(x, graph.edge_index, graph.batch, edge_weight=graph.edge_weight,
                         state=graph.state, graph_ids=batch.ids)
            if self.validate:
                graph.validate(len(batch), self.channels)
            losses.update({f"pool{i}.{k}": v for k, v in graph.aux_losses.items()})
            samples.append(graph.sample)
            sizes.append((graph.x.size(0), graph.edge_index.size(1)))
            x = block(graph)
        features.append(self.readout(x, graph.batch, size=len(batch)))
        prediction = self.head(torch.cat(features, dim=-1))
        return GraphOutput(prediction, losses, samples, sizes)
