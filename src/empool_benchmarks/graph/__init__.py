"""Graph pooling benchmarks. Install the project's data extra for PyG."""
from .backbone import GCNBackbone, GraphOutput
from .pooling import IdentityPool, PoolingOperator, PoolingResult, graph_edges

__all__ = [
    "GCNBackbone", "GraphOutput", "IdentityPool", "PoolingOperator", "PoolingResult", "graph_edges",
]
