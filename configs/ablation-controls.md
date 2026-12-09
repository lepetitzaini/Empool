# Empool ablation controls

The examples share the MANTRA orientability config. Each command also accepts the usual dataset and training overrides.

```bash
# Pooling vs. a depth-matched backbone on the unchanged complex
python scripts/train.py configs/mantra2-orientability.yaml seed=0
python scripts/train.py configs/mantra2-orientability.yaml seed=0 pooling=false

# Learned vs. frozen forests, averaging predictions over eight draws in each arm
python scripts/train.py --compare-forests configs/mantra2-orientability.yaml seed=0 eval_copies=8

# Independent affine root and symmetric bilinear link heads (notes §2.3)
python scripts/train.py configs/mantra2-orientability.yaml seed=0 score_mode=independent
```

`pooling=false` keeps every post-encoder block and the same head width. `pools=0` selects the shallower encoder-only model. The summary reports message-passing depth, the number of readout stages, trainable parameters and total parameters.

The paired command sets `learn_scores` to true and false in turn and selects sampled prediction for both, including validation during model selection. `eval_copies` controls the draw count for both. Each evaluation starts its forest sampler from the run seed. Ordinary training retains MAP evaluation by default. To compare MAP separately, run the ordinary command with `eval_mode=map` for each setting of `learn_scores`. Frozen MAP with tied scores can keep every cell.

In `metrics.jsonl`, `val_step_kept2_1` is the fraction of rank-one cells entering stage two that survive it. `val_kept2_1` measures survival relative to the input. Both are ratios of total cell counts across the split and all draws. A ratio with zero denominator throughout the split is omitted. Training and test logs use the same convention. The summary includes validation and test retention at the best validation epoch.

Default run names include a digest of the experiment settings. Repeating a command resumes its checkpoint. You may change the epoch limit, wall time, device, worker count or trainability-check window. Extending a cosine run changes its future schedule horizon. With a custom name, incompatible settings raise an error before any training results are overwritten. To resume a run created before the digest was added, pass its old directory name with `name=...` and keep its original `config.json` alongside `last.pt`.

For learned, ungated T1 with both regularizer weights zero, training omits the common normalizer at the highest rank of the first pool. It retains the conditional normalizers at all lower ranks and in later pools. The shortcut applies to the leave-one-out gradient. Code that needs a normalized likelihood can call the model with `require_probabilities=True`. To record `train_entropy` on the same forests, set `log_t1_entropy=true`. This diagnostic adds work and can be toggled on resume.

The sampler accepts `block_layout=auto` (default), `component`, or `graph`. Automatic mode checks connectivity at intermediate ranks ($1<k<d$), and at other ranks when the largest active graph in the batch has at least 64 nodes. This cutoff is a heuristic for the cost of finding components. Use `block_layout=component` to check every rank and `block_layout=graph` for the per-input-graph reference.

Each interior-link component gets a matrix block. A ground link contributes weight to one diagonal entry. A singleton therefore has a scalar normalizer equal to its root weight plus all its ground-link weights. Block log determinants add to give each input graph's log normalizer. Both the likelihood calculation and the chain-rule fallback use this layout.
