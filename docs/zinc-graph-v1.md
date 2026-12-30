# Q1.1 · ZINC-12k graph pooling protocol v1

Frozen for the controlled comparison of pooling operators. The
[machine-readable specification](../configs/benchmarks/zinc-graph-v1.json)
records the shared settings and the first four methods. It is a benchmark
specification for the graph trainer. The existing `scripts/train.py` expects
a flat Lefschetz training config and cannot consume this file directly.

## Data and model

- Use ZINC-12k (`zinc`), the official 10,000 / 1,000 / 1,000 train,
  validation and test split, and `lifting="graph"`. Record the split and
  preprocessing hashes. Use identical example IDs across methods.
- All graph methods, including graph Empool, receive the atom type and
  undirected connectivity only. Exclude bond labels, rings and positional
  encodings. Keep the ring-lifted cellular suite and NG pilots separate.
- Use the common 128-channel GCN. Two encoder layers precede two independent
  pooling stages, each followed by one GCN layer. Retain the backbone's
  ReLU, unit diagonal for message passing and zero dropout. Sum node
  embeddings separately after the encoder and each block, concatenate the
  three graph vectors, then apply a two-layer MLP (384 → 128 → 1).
- Fix backbone width and depth across methods. Report total trainable
  parameters including the pool. The identity control retains all four GCN
  layers and all three readouts.

| Method key | Pooling at both stages | Trainable parameters |
| --- | --- | ---: |
| `identity` | Identity | 119,041 |
| `topk` | TopKPooling, ratio 0.5, tanh | 119,297 |
| `sag` | SAGPooling, GraphConv scorer, ratio 0.5, tanh | 119,557 |
| `edge` | EdgePooling, incoming softmax, score offset 0.5, dropout 0 | 119,555 |

Counts use a 28-category atom embedding and PyG 2.8.1. TopK and SAG retain
ceil(0.5 × current node count) **per graph**. EdgePool selects disjoint
edges greedily and has no target ratio. Preserve PyG's coalesced topology,
including self-loops. Use the native unweighted path (`edge_weight=None`).
Do not inject the GCN's extra diagonal into the pool.

## Training and selection

1. Train with seeds 0, 1, 2 and 3 on the same split. Pair seeds and training
   example order across methods. Use batch size 128, Adam, initial learning
   rate 0.001, zero weight decay and L1 task loss. These four methods have
   no auxiliary losses.
2. Evaluate validation MAE every epoch. Use ReduceLROnPlateau in min mode
   with factor 0.5 and patience 10. Stop when the learning rate falls below
   0.00001 or after 1,000 epochs, whichever comes first. The threshold is a
   stopping criterion, not a scheduler floor.
3. Select the earliest checkpoint with the lowest validation MAE per seed.
   Evaluate the test split only at that checkpoint. Report per-seed test
   MAE and the mean and sample standard deviation across all four seeds.
   Keep failed runs visible and retry the same configuration and seed.
4. Record commit, resolved config, software versions, seed, parameter count,
   loss curves, best epoch and validation MAE. Record per-stage node and
   directed COO counts. Compute retention as the ratio of totals across
   graphs, relative to both the preceding stage and the original input.
   Profile runtime and peak memory on an isolated device. Concurrent runs
   are suitable for predictive metrics.

Use these settings unchanged for the primary comparison. Any additional
method-specific tuning belongs to a separately labelled comparison with
the same predeclared validation budget per method. Record deviations under
a new protocol version. Keep the Empool + natural-gradient ablation separate
from the common Adam comparison.

The schedule and split follow the ZINC conventions of
[Dwivedi et al., Appendix C.1](https://jmlr.org/papers/v24/22-0567.html).
The common GCN, vertex-only inputs, pooling stages and checkpoint rule are
choices for this study.
