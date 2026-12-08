# Testing Empool

From the repository root, install the test extra in an environment with the PyTorch build for your device.

```bash
python -m pip install -e '.[test]'
python -m pytest -ra
```

The tests generate small complexes and a local MANTRA-format fixture. Training, caching and checkpoint tests use temporary directories. No benchmark datasets are downloaded.

| Pytest selection | What it checks |
| --- | --- |
| `-m unit` | Signed incidence and input validation, integer and finite-field homology, forest probabilities, pooling gates, and estimator gradients. |
| `-m integration` | Stacked Morse reductions against elementary cancellations, sparse vertex support, cell routing, batching, data conversion, and optimizer steps. |
| `-m e2e` | The training CLI stops after an epoch and resumes in a fresh process. The final model, optimizer and scheduler states must match an uninterrupted CPU run exactly. |
| `-m statistical` | On each of two small pairing graphs, compares 4,096 seeded draws per sampler configuration with the enumerated distribution. Covers cycle popping and the chain-rule fallback. |
| `-m cuda` | On a CUDA device, compares MAP pairings, signed incidences, vertex support, probabilities and gradients with the CPU results. |

The sampler tests also compare analytic gradients with differentiation of the enumerated law. The reduction tests use a dense reference that eliminates one pair at a time, including both multiplicity counts for geometric unit pivots.

### Known failures

Three strict expected failures in `test_training_pipeline.py` track open implementation issues.

- Value-gated T3 training omits the score-function contribution to the scorer gradient.
- The frozen-score ratio penalty requests expected root counts that the sampler did not compute.
- Changing the estimator while reusing a seed can resume an incompatible checkpoint.

Run `python -m pytest -m xfail --runxfail -q` to see these failures directly. A repaired test becomes an unexpected pass and fails CI until its marker is removed.

### Continuous integration

GitHub Actions builds and installs the wheel on Python 3.10 and 3.12 using CPU PyTorch 2.9.1. Pushes, pull requests and manual runs execute the suite. Each matrix job uploads JUnit results and a coverage XML report with branch measurements. The successful Python 3.12 job also makes its wheel available as a workflow artifact.

To collect coverage locally, run `python -m pytest --cov=Lefschetz --cov-branch --cov-report=term-missing`.
