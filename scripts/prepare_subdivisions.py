"""Build and validate the held-out subdivision shards used by evaluate_subdivisions.py."""
from time import perf_counter

import torch

from _dataset_cli import run
from Lefschetz.data.audit import cell_stats
from Lefschetz.data.subdivisions import default_variants, select_parents, subdivision_shards


def prepare(data, cfg, args):
    if not cfg.balanced or cfg.subdivide_test:
        raise ValueError("use balanced MANTRA with subdivide_test=false")
    variants = args.variants or default_variants(data.info.dim)
    if len(set(variants)) != len(variants) or args.subdivision_seed < 0:
        raise ValueError("require distinct variants and a nonnegative seed")
    parents = {v: select_parents(data, v, args.bary_per_type) for v in variants}
    results = {}
    for variant in variants:
        start = perf_counter()
        seen, counts = [], []
        for ids, store in subdivision_shards(data, cfg.root, variant, seed=args.subdivision_seed,
                                             bary_per_type=args.bary_per_type):
            if len(store) != len(ids):
                raise ValueError("subdivision shard length mismatch")
            size = 1 if variant == "barycentric" else 16
            for i in range(0, len(ids), size):
                store.batch(range(i, min(i + size, len(ids)))).complex.validate()
            seen.extend(ids)
            counts.append(store.num_cells)
        if seen != parents[variant]:
            raise ValueError("subdivision parent order mismatch")
        results[variant] = dict(parents=seen, cells=cell_stats(torch.cat(counts)), shards=len(counts),
                                seconds=perf_counter() - start)
    return dict(variants=results, subdivision_seed=args.subdivision_seed, bary_per_type=args.bary_per_type)


if __name__ == "__main__":
    run(__doc__, prepare, subdivisions=True)
