"""Train one run from a YAML config, with key=value overrides.

    python scripts/train.py configs/zinc.yaml
    python scripts/train.py configs/zinc.yaml seed=1 pools=1 device=cuda:0
    python scripts/train.py configs/mantra2-orientability.yaml pooling=false
    python scripts/train.py --compare-forests configs/mantra2-orientability.yaml eval_copies=8

Re-running the same command resumes the run from runs/<name>/last.pt (requeued SLURM jobs).
Prepare the datasets first on a machine with internet:  python scripts/prepare_data.py configs/*.yaml
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from Lefschetz.Training import Config, fit  # noqa: E402


def main(argv: list[str]) -> None:
    compare = argv[:1] == ["--compare-forests"]
    if compare:
        argv = argv[1:]
    path = argv[0] if argv and "=" not in argv[0] else None
    cfg = Config.from_file(path, argv[1:] if path else argv)
    runs = [cfg]
    if compare:
        if not cfg.pooling or cfg.pools < 1:
            raise ValueError("--compare-forests needs at least one active pooling stage")
        runs = [cfg.replace(eval_mode="sample", learn_scores=learn,
                            scorer_optimizer=cfg.scorer_optimizer if learn else "adam",
                            name=f"{cfg.name}-{label}" if cfg.name else None)
                for learn, label in ((True, "learned"), (False, "frozen"))]
    started = time.monotonic()
    for i, run in enumerate(runs):
        if i and cfg.time_limit:
            remaining = cfg.time_limit - (time.monotonic() - started) / 3600
            if remaining <= 0:
                print("Time limit reached. Repeat the command to continue the forest comparison.")
                break
            run = run.replace(time_limit=remaining)
        summary = fit(run)
        if not summary.get("done"):
            break
        print({k: v for k, v in summary.items() if k != "config"})


if __name__ == "__main__":
    main(sys.argv[1:])
