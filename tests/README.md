# Testing Empool

From the repository root, run the locked CPU suite with [uv](https://docs.astral.sh/uv/).

```sh
uv run --locked --extra cpu --extra test python -m pytest -ra
```

For GPU tests, replace `--extra cpu` with `--extra cuda` on a machine with a
compatible NVIDIA driver. If you already synced a profile including the test
extra, use `uv run --no-sync python -m pytest -ra` to keep that environment.

The tests generate small complexes and a local MANTRA-format fixture. Training, caching and checkpoint tests use temporary directories. No benchmark datasets are downloaded.

| Pytest selection | What it checks |
| --- | --- |
| `-m unit` | Integer incidence, multiplicity and input validation, integer and finite-field homology, forest probabilities, pooling gates, and estimator gradients. |
| `-m integration` | Stacked Morse reductions against elementary cancellations, sparse vertex support, cell routing, batching, data conversion, and optimizer steps. |
| `-m e2e` | The training CLI stops after an epoch and resumes in a fresh process. The final model, optimizer and scheduler states must match an uninterrupted CPU run exactly. |
| `-m statistical` | On each of two small pairing graphs, compares 4,096 seeded draws per sampler configuration with the enumerated distribution. Covers cycle popping and the chain-rule fallback. |
| `-m cuda` | On a CUDA device, compares MAP pairings, signed incidences, vertex support, probabilities and gradients with the CPU results. |

The sampler tests also compare analytic gradients with differentiation of the enumerated law. The reduction tests use a dense reference that eliminates one pair at a time, including both multiplicity counts for pivots with unit multiplicity.

### Continuous integration

GitHub Actions builds and installs the wheel on Python 3.10 and 3.12 using CPU PyTorch 2.9.1. Pushes, pull requests and manual runs execute the suite. Each matrix job uploads JUnit results and a coverage XML report with branch measurements. The successful Python 3.12 job also makes its wheel available as a workflow artifact.

After syncing the test extra, collect coverage with `uv run --no-sync python -m pytest --cov=Lefschetz --cov-branch --cov-report=term-missing`.
