"""Small, offline regression tests for the paired ZINC trainer and run ledger."""
import csv
import json
import random
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("torch_geometric")
from Lefschetz import graph_complex
from Lefschetz.data import ComplexStore, Data, DatasetInfo
from empool_benchmarks.graph import training as tr

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]
CLI = runpy.run_path(str(ROOT / "scripts/graph_benchmark.py"))


@pytest.fixture
def data():
    graphs = [graph_complex(n, [(i, i + 1) for i in range(n - 1)])
              for n in (2, 5, 3, 4, 6, 7, 1, 3, 5, 6)]
    x = [[torch.arange(g.num_cells[0]).view(-1, 1) % 4, None] for g in graphs]
    store = ComplexStore.build(graphs, x, torch.arange(10).float().view(-1, 1) / 7)
    info = DatasetInfo("zinc", 1, [[28], 0], 1, "regression", "l1", "mae", False)
    return Data(store, dict(train=torch.arange(6), val=torch.arange(6, 8),
                            test=torch.arange(8, 10)), info, "fixture-split")


@pytest.fixture
def spec():
    value = CLI["read"](CLI["SPEC"])
    value["backbone"]["channels"] = 8
    value["training"].update(epochs=3, batch_size=4)
    return value


@pytest.fixture(autouse=True)
def restore_settings(monkeypatch):
    mode = torch.get_deterministic_debug_mode()
    threads = torch.get_num_threads()
    cudnn = torch.backends.cudnn
    old = (cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    yield
    torch.set_deterministic_debug_mode(mode)
    torch.set_num_threads(threads)
    cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])


def test_paired_initialization_and_orders(data, spec):
    tr.deterministic_device("cpu")
    digests = []
    for seed in spec["seeds"]:
        models = [tr.build_model(data.info, spec, method, seed) for method in CLI["METHODS"]]
        shared = {tr.state_digest(m, shared=True) for m in models}
        assert len(shared) == 1
        digests.append(shared.pop())
    assert len(set(digests)) == 4
    ids = torch.arange(101)
    order = tr.epoch_order(ids, 0, 1)
    torch.rand(99)
    assert torch.equal(order, tr.epoch_order(ids, 0, 1))
    assert not torch.equal(order, tr.epoch_order(ids, 0, 2))
    assert not torch.equal(order, tr.epoch_order(ids, 1, 1))


@pytest.mark.parametrize("method", CLI["METHODS"])
def test_resume_matches_uninterrupted_and_test_once(tmp_path, data, spec, method, monkeypatch):
    device = tr.deterministic_device("cpu")
    args = (data, spec, method, 1, device)
    ref, resumed = tmp_path / "ref", tmp_path / "resumed"
    baseline = tr.fit(*args, ref, "ref")
    original = data.store.batch
    seen_test = []

    def spy(ids):
        if int(ids.min()) >= 8:
            seen_test.append(ids.tolist())
        return original(ids)

    monkeypatch.setattr(data.store, "batch", spy)
    assert tr.fit(*args, resumed, "ref", pause_after=1) is None
    assert not seen_test
    folder = resumed / f"{method}-s1"
    (folder / "metrics.jsonl").write_text("incomplete")
    torch.rand(55)
    assert tr.fit(*args, resumed, "ref") == baseline
    assert tr.fit(*args, resumed, "ref") == baseline
    assert seen_test == [[8, 9]]
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    other = [json.loads(line) for line in (ref / folder.name / "metrics.jsonl").read_text().splitlines()]
    for row in rows + other:
        row.pop("train_seconds")
        assert "test" not in row
    assert rows == other and len(rows) == 3
    assert rows[0]["train"]["graphs"] == 6
    assert rows[0]["train"]["nodes"][0] == 27
    best = min(rows, key=lambda row: row["val"]["mae"])
    assert baseline["best_epoch"] == best["epoch"]
    assert (folder / "best.pt").exists()
    assert (folder / "smoke.json").exists()
    last = torch.load(folder / "last.pt", weights_only=True)
    for key, value in torch.load(ref / folder.name / "last.pt", weights_only=True)["model"].items():
        assert torch.equal(last["model"][key], value)


def test_plan_order_and_complete_groups_only(tmp_path, spec):
    plan = CLI["plan_for"](spec, "rev")
    assert len(plan["cases"]) == 16
    assert [(c["method"], c["seed"]) for c in plan["cases"]] == [
        (m, s) for s in range(4) for m in ("identity", "topk", "sag", "edge")]
    for seed in range(4):
        tr._json(tmp_path / f"identity-s{seed}" / "summary.json",
                 dict(epochs=9, best_epoch=8, best_val_mae=1., test_mae=seed, parameters=119041))
    rows = CLI["collect"](tmp_path, plan)
    assert len(rows) == 16
    with (tmp_path / "aggregate.csv").open() as f:
        groups = list(csv.DictReader(f))
    assert float(groups[0]["mean_test_mae"]) == 1.5
    assert float(groups[0]["sample_std"]) == pytest.approx((5 / 3) ** .5)
    assert groups[1]["mean_test_mae"] == ""


def test_reject_mixed_results(tmp_path, data, spec):
    device = tr.deterministic_device("cpu")
    tr.fit(data, spec, "identity", 0, device, tmp_path, "revision", pause_after=1)
    data.split_sha256 = "other"
    with pytest.raises(ValueError, match="environment.json"):
        tr.fit(data, spec, "sag", 0, device, tmp_path, "revision")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_repeated_steps(data, spec):
    device = tr.deterministic_device("cuda")
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    for method in CLI["METHODS"]:
        tr.smoke(data, spec, method, 0, device)
