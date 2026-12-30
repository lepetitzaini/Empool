Exact SpreadEdgePool preprocessing
===================================

The CPU function empool_benchmarks.graph.spread.prepare_spread accepts
backend="auto" (default), "incremental", "sparse" or "dense". Auto keeps the
original dense implementation through 64 vertices and uses incremental CSR above that
threshold, including all subsequent rounds and stages of the same graph.
Forced dense scoring is limited to 64 vertices. The separate max_nodes bound
still applies to the entire store. The ZINC configuration and REDDIT-BINARY
sparse baseline array are unchanged.

Example for an already loaded graph dataset, using a few training IDs::

    from empool_benchmarks.graph.spread import prepare_spread

    tables = prepare_spread(
        data.store, seed=0, stages=2, ratio=0.5,
        max_nodes=int(data.store.num_cells[:, 0].max()),
        backend="incremental", block_rows=128, ids=data.splits["train"][:3],
    )

For full runs, omit ids. Explicit backend and block size options in the
spread specification are already part of the training cache key. The
output remains a list of CPU assignment tables indexed by original graph
ID and stage-local vertex ID. Unselected rows contain only -1.

The B-10a reference (backend="sparse") processes each component separately and each possible
edge contraction in turn. It constructs a Boolean CSR quotient and computes
the symmetric normalized Laplacian L in float64. For a row block B it
computes L[B, :] @ L and uses squared row norms to recover all pairwise
distances in that block. Zero Gram entries still contribute to the kernel.
The diagonal similarities are fixed to one. This computes full spread
scores, with no minimum-distance approximation or edge sampling.

With n vertices, m edges and b rows per block, a component needs
O(n + m + b*n) temporary space, excluding the dataset and assignment tables.
Sparse Gram products can fill in on hubs, so the row slice precedes the
product. The full reference computes all similarity rows for each candidate.

Incremental scoring (B-10b)
---------------------------

Compute the normalized Laplacian and kernel row sums once per component
per matching round. For each candidate (u,v), keep u and remove v. Only
the endpoints and common neighbors can change degree. The changed row
set H includes all their neighbors and u, excluding v. After aligning the
indices, pairs of surviving rows outside H have the same distance.

For each unaffected i, remove the contribution of column v, then add
the sum of new minus old similarities to H. Kernel symmetry allows these
column corrections to be computed from row blocks. For each i in H,
use the entire new row sum directly. The deleted row and changed rows
are streamed in blocks. This avoids storing an n by n kernel. If the
number of old and new rows needed is at least the reduced graph size,
use a full blocked pass on the quotient instead. Leaf edges with the same
parent give isomorphic quotients, so one calculation suffices for all of
them. Every candidate remains eligible for the same seeded matching.

The incremental backend still rebuilds sparse quotient topology and its
Laplacian per distinct candidate. Similarity work after the shared pass is
proportional to n times the number of affected rows plus the deleted row,
with additional sparse product costs. Hub-heavy graphs may require many
full passes or matching rounds. This is exact scoring, not SpreadEdgePool*.
The scratch space bound above still applies. Production budgets and REDDIT
submission are separate from this scoring change.

All implementations use the same greedy matching and seeded tie rules.
Compare scores by edge with numerical tolerance. Floating-point reduction
order may permute near-tied edges within a tie group, so identical assignment
tables across backends are not guaranteed. Fix the backend, dependency
versions, block size and seed for reproducible experiments.

Auditing the existing ZINC results
----------------------------------

With the original data cache and spread-s0 through spread-s3 directories,
run on CPU from the repository root::

    .venv/bin/python scripts/verify_zinc_spread.py --root runs/zinc-graph-spread-v1

The command checks stored digests, preprocessing, split and topology, then
recomputes all assignments for the original seeds without writing any run
files or evaluating predictions. A match across both stages and all four
seeds verifies identical pooling inputs to the unchanged forward layer.
It does not establish identical preprocessing speed. Keep historical timing
attributed to its original code revision.

The optional --backend incremental forces the new implementation even on
small molecules. This is a separate diagnostic and can take considerably
longer. The default auto replay is sufficient for the frozen ZINC protocol.
A mismatch exits with status 1. Investigate the data, environment and
changed IDs before drawing conclusions or combining results.
