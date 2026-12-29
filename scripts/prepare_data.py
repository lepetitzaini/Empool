"""Download and convert datasets once, optionally recording cold preparation time.

    python scripts/prepare_data.py configs/zinc.yaml workers=4 --output runs/preparation.json
"""
from _dataset_cli import run


def main(argv=None):
    run(__doc__, prepare=True, argv=argv)


if __name__ == "__main__":
    main()
