"""Graph pooling benchmarks. Install the project's data extra for PyG."""
from .asap import ASAPPool
from .backbone import GCNBackbone, GraphOutput
from .dense import DiffPool, MinCutPool, make_dense_pools
from .empool import GraphEmpool
from .pooling import IdentityPool, PoolingOperator, PoolingResult, graph_edges
from .sparse import EdgePool, SAGPool, TopKPool, make_sparse_pools
from .spread import SpreadEdgePool, prepare_spread

__all__ = [
    "SpreadEdgePool", "prepare_spread",
    "DiffPool", "MinCutPool", "make_dense_pools",
    "ASAPPool", "EdgePool", "SAGPool", "TopKPool", "make_sparse_pools",
    "GraphEmpool", "GCNBackbone", "GraphOutput", "IdentityPool", "PoolingOperator", "PoolingResult", "graph_edges",
]
