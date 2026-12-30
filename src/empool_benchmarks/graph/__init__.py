"""Graph pooling benchmarks. Install the project's data extra for PyG."""
from .backbone import GCNBackbone, GraphOutput
from .dense import DiffPool, MinCutPool, make_dense_pools
from .pooling import IdentityPool, PoolingOperator, PoolingResult, graph_edges
from .sparse import EdgePool, SAGPool, TopKPool, make_sparse_pools

__all__ = [
    "DiffPool", "MinCutPool", "make_dense_pools",
    "EdgePool", "SAGPool", "TopKPool", "make_sparse_pools",
    "GCNBackbone", "GraphOutput", "IdentityPool", "PoolingOperator", "PoolingResult", "graph_edges",
]
