"""Graph-only Empool for the paired GCN benchmark."""
from __future__ import annotations

import math

from Lefschetz import MatchingSampler, MuLefschetzComplex, Scorer, reduce
from .pooling import PoolingOperator, PoolingResult, graph_edges


def _contract(x, sample):
    """Sum vertices and transport only unselected edges to their new endpoints."""
    reduction = reduce(sample.matching)
    cx = reduction.complex
    sink = reduction.new_id[0][sample.matching.root(1)]
    pooled = x.new_zeros((cx.num_cells[0], x.size(1))).index_add_(0, sink, x)
    # COO has parallel arcs and one entry per real loop. A loop contributes
    # twice to degree. GCNBlock separately adds I for messages only.
    edges = graph_edges(cx, validate=False)
    weight = 1 + (edges[0] == edges[1]).to(x.dtype)
    return PoolingResult(pooled, edges, cx.graph[0], weight, state=cx, sample=sample)


class GraphEmpool(PoolingOperator):
    """Use the 1-complex as the authoritative multigraph across both stages."""

    def __init__(self, channels: int, *, score_mode="absolute_linear", layers=2,
                 gap=4.0, span=30.0, root_bias=0.0):
        super().__init__()
        if not math.isfinite(root_bias) or root_bias < 0:
            raise ValueError("root_bias must be finite and nonnegative")
        self.root_bias = float(root_bias)
        # Zero-width edge features remove the bond input and its parameters.
        self.scorer = Scorer(1, [channels, 0], layers=layers, gap=gap, score_mode=score_mode)
        self.sampler = MatchingSampler(gap=gap, span=span, rule="mu")

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        if not isinstance(state, MuLefschetzComplex) or state.dim != 1 or state.num_cells[0] != len(x):
            raise ValueError("graph Empool needs the matching 1-complex at every stage")
        # The GCN's directed weights encode incidence multiplicity, never
        # extra link features. A loop survives reduction but cannot be sampled.
        base = self.scorer.bind((x, x.new_empty((state.num_cells[1], 0))))

        def scores(k, graph):
            # Compute compatibility from the original criticality. The main
            # and auxiliary draws both see the same tilted distribution.
            a, b = base(k, graph)
            return (a + self.root_bias if self.root_bias else a), b

        sample = self.sampler(state, scores, probabilities="rb" if self.training else False)
        return _contract(x, sample)
