"""Check all partitions, targets, features, incidences and integer boundary identities."""
from time import perf_counter

from _dataset_cli import run
from Lefschetz.data.audit import verify_data


def verify(data, cfg, args):
    start = perf_counter()
    result = verify_data(data, cfg.batch_size)
    elapsed = perf_counter() - start
    return dict(verification=dict(**result, seconds=elapsed, examples_per_second=len(data.store) / elapsed))


if __name__ == "__main__":
    run(__doc__, verify)
