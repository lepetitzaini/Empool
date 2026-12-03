"""Train one run from a YAML config, with key=value overrides.

    python scripts/train.py configs/zinc.yaml
    python scripts/train.py configs/zinc.yaml seed=1 pools=1 device=cuda:0
    python scripts/train.py configs/mantra2-orientability.yaml copies=8 name=mantra2-or-s8

Re-running the same command resumes the run from runs/<name>/last.pt (requeued SLURM jobs).
Prepare the datasets first on a machine with internet:  python scripts/prepare_data.py configs/*.yaml
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from Lefschetz.Training import Config, fit  # noqa: E402


def main(argv: list[str]) -> None:
    path = argv[0] if argv and "=" not in argv[0] else None
    cfg = Config.from_file(path, argv[1:] if path else argv)
    summary = fit(cfg)
    if summary.get("done"):
        print({k: v for k, v in summary.items() if k != "config"})


if __name__ == "__main__":
    main(sys.argv[1:])
