"""Graph pooling benchmarks. Install the project's data extra for PyG."""
from .backbone import GCNBackbone, GraphOutput
from .pooling import IdentityPool, PoolingOperator, PoolingResult, graph_edges
from .sparse import EdgePool, SAGPool, TopKPool, make_sparse_pools

__all__ = [
    "EdgePool", "SAGPool", "TopKPool", "make_sparse_pools",
    "GCNBackbone", "GraphOutput", "IdentityPool", "PoolingOperator", "PoolingResult", "graph_edges",
]
