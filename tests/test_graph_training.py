"""Offline tests for paired ZINC regression and TU classification runs."""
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
ALL_METHODS = CLI["METHODS"] + CLI["DENSE_METHODS"] + ("asap", "spread", "empool")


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
    value["dense_methods"] = CLI["read"](CLI["DENSE_SPEC"])
    value["sparse_methods"].update(CLI["read"](CLI["ASAP_SPEC"]))
    value.update(CLI["read"](CLI["SPREAD_SPEC"]))
    value["empool"] = CLI["read"](CLI["EMPOOL_SPEC"])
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
        tables = tr.prepare_spread(data.store, seed, spec["stages"], **spec["spread"])
        models = [tr.build_model(data.info, spec, method, seed, assignments=tables)
                  for method in ALL_METHODS]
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


@pytest.mark.parametrize("method", ALL_METHODS)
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
    if method in ("asap", "spread"):
        for row in rows:
            assert row["train"]["nodes"] == [27, 15, 9]
            assert "aux_losses" not in row["train"]
    if method in CLI["DENSE_METHODS"]:
        weights = spec["dense_methods"][method]["weights"]
        for row in rows:
            train = row["train"]
            assert train["nodes"] == [27, 15, 9]
            assert "objective" not in row["val"]
            assert len(train["aux_losses"]) == 4
            penalty = sum(weights[k.split(".")[1]] * v for k, v in train["aux_losses"].items())
            assert train["objective"] == pytest.approx(train["mae"] + penalty)
    best = min(rows, key=lambda row: row["val"]["mae"])
    assert baseline["best_epoch"] == best["epoch"]
    assert (folder / "best.pt").exists()
    assert (folder / "smoke.json").exists()
    last = torch.load(folder / "last.pt", weights_only=True)
    for key, value in torch.load(ref / folder.name / "last.pt", weights_only=True)["model"].items():
        assert torch.equal(last["model"][key], value)


def test_plan_order_and_complete_groups_only(tmp_path):
    spec = CLI["read"](CLI["SPEC"])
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
    for method in ALL_METHODS:
        tr.smoke(data, spec, method, 0, device)


def test_separate_dense_plan_and_aggregate(tmp_path):
    spec = CLI["read"](CLI["SPEC"])
    dense = CLI["read"](CLI["DENSE_SPEC"])
    sparse = CLI["plan_for"](spec, "rev")
    plan = CLI["plan_for"](spec, "rev", dense)
    assert "dense_methods" not in sparse["spec"]
    assert plan["spec"] == {**spec, "dense_methods": dense}
    assert plan["cases"] == [dict(method=m, seed=s) for s in range(4)
                             for m in ("diffpool", "mincut")]
    assert len(CLI["collect"](tmp_path, plan)) == 8
    with (tmp_path / "aggregate.csv").open() as f:
        assert [r["method"] for r in csv.DictReader(f)] == ["diffpool", "mincut"]


@pytest.mark.parametrize("method", CLI["DENSE_METHODS"])
def test_dense_penalties_change_pool_update_only_during_training(data, spec, method):
    device = tr.deterministic_device("cpu")
    model = tr.build_model(data.info, spec, method, 0)
    plain = tr.build_model(data.info, spec, method, 0)
    plain.aux_weights = dict.fromkeys(model.aux_weights, 0.)
    args = data.store, data.splits["train"], 6, device
    assert tr._epoch(model, *args) == tr._epoch(plain, *args)
    for net in (model, plain):
        tr._epoch(net, *args, torch.optim.SGD(net.parameters(), lr=0.1))
    assert any(not torch.equal(a, b) for a, b in zip(model.pools.parameters(), plain.pools.parameters()))


def test_asap_plan_and_paired_backbone(tmp_path, data):
    base = CLI["read"](CLI["SPEC"])
    asap = CLI["read"](CLI["ASAP_SPEC"])
    assert asap == {"asap": {"ratio": 0.5, "max_nodes": 64}}
    plan = CLI["plan_for"](base, "rev", asap=asap)
    assert base == CLI["read"](CLI["SPEC"])
    assert plan["cases"] == [dict(method="asap", seed=s) for s in range(4)]
    assert [r["status"] for r in CLI["collect"](tmp_path, plan)] == ["pending"] * 4
    with pytest.raises(ValueError, match="separate"):
        CLI["plan_for"](base, "rev", CLI["read"](CLI["DENSE_SPEC"]), asap=asap)
    model = tr.build_model(data.info, plan["spec"], "asap", 0)
    identity = tr.build_model(data.info, base, "identity", 0)
    assert tr.state_digest(model, shared=True) == tr.state_digest(identity, shared=True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 153353


def test_spread_plan_and_subset_replay(tmp_path, data):
    base = CLI["read"](CLI["SPEC"])
    extension = CLI["read"](CLI["SPREAD_SPEC"])
    plan = CLI["plan_for"](base, "rev", spread=extension)
    assert base == CLI["read"](CLI["SPEC"])
    assert plan["cases"] == [dict(method="spread", seed=s) for s in range(4)]
    assert len(CLI["collect"](tmp_path, plan)) == 4
    with pytest.raises(ValueError, match="separate"):
        CLI["plan_for"](base, "rev", asap=CLI["read"](CLI["ASAP_SPEC"]), spread=extension)
    spec = plan["spec"]
    options = spec["spread"]
    assert options == {"ratio": 0.5, "max_nodes": 64}
    rng = random.getstate()
    full = tr.prepare_spread(data.store, 0, 2, **options)
    ids = torch.tensor([6, 5, 1, 1])
    partial = tr.prepare_spread(data.store, 0, 2, ids=ids, **options)
    assert random.getstate() == rng
    for a, b in zip(full, partial):
        assert torch.equal(a[ids], b[ids]) and (b[0] == -1).all()
    model = tr.build_model(data.info, spec, "spread", 0, assignments=full)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 119041
    assert not list(model.pools.parameters())


def test_spread_cache_binding(tmp_path, data, spec, monkeypatch):
    args = (tmp_path, data.store, spec, 2, "revision")
    tables, digest = tr._spread_cache(*args)
    assert json.loads((tmp_path / "spread.json").read_text())["sha256"] == digest
    monkeypatch.setattr(tr, "prepare_spread", lambda *a, **kw: pytest.fail("unexpected recompute"))
    again, same = tr._spread_cache(*args)
    assert same == digest and all(torch.equal(a, b) for a, b in zip(tables, again))
    with pytest.raises(ValueError, match="cache mismatch"):
        tr._spread_cache(tmp_path, data.store, spec, 3, "revision")
    saved = torch.load(tmp_path / "spread.pt", weights_only=True)
    saved["tables"][0][0, 0] += 1
    torch.save(saved, tmp_path / "spread.pt")
    with pytest.raises(ValueError, match="cache mismatch"):
        tr._spread_cache(*args)


@pytest.fixture
def tu_spec():
    value = CLI["read"](CLI["SPEC"])
    value.update(protocol="tu-fixture", selection="max_val_accuracy", seeds=list(range(10)),
                 data=dict(dataset="reddit-binary", lifting="graph", features="constant",
                           split_protocol="published", num_folds=10))
    value["backbone"]["channels"] = 8
    value["training"].update(loss="ce", epochs=3, batch_size=4)
    return value


@pytest.fixture
def tu_data(data):
    data.store.x[0] = torch.ones_like(data.store.x[0], dtype=torch.float32)
    data.store.y = (torch.arange(10) % 2).view(-1, 1)
    data.info = DatasetInfo("reddit-binary", 1, [1, 0], 2, "multiclass", "ce", "accuracy", True,
                            options=dict(fold=0, features="constant", split_protocol="published"))
    return data


def test_tu_graph_weighted_metrics_and_singleton_tail(tu_data):
    from empool_benchmarks.graph import GraphOutput

    logits = torch.tensor([[3., 0.], [0., 3.], [1., 0.], [0., 1.], [0., 4.]])

    class Fixed(torch.nn.Module):
        pools = ()

        def forward(self, batch):
            return GraphOutput(logits[batch.ids], {}, [], [(len(batch), 0)])

    result = tr._epoch(Fixed(), tu_data.store, torch.arange(5), 4, "cpu", task=tr.CLASSIFICATION)
    assert result["graphs"] == 5 and result["accuracy"] == .8 and "mae" not in result
    expected = torch.nn.functional.cross_entropy(logits, tu_data.store.y[:5, 0])
    assert result["ce"] == pytest.approx(expected.item())


def test_tu_plan_and_complete_folds(tmp_path, tu_spec):
    # Reusing a seed across folds must not collide or create a Cartesian product.
    tu_spec["seeds"] = [7] * 10
    plan = CLI["plan_for"](tu_spec, "rev")
    assert plan["cases"] == [dict(method=m, seed=7, fold=f)
                             for f in range(10) for m in CLI["METHODS"]]
    for f in range(10):
        split = f"split-{f}"
        tr._json(tmp_path / f"fold-{f}.json", dict(fold=f, split_sha256=split))
        tr._json(tmp_path / f"identity-f{f}-s7" / "summary.json",
                 dict(method="identity", seed=7, fold=f, split_sha256=split, epochs=3,
                      best_epoch=1, best_val_accuracy=.7, test_accuracy=f / 10, parameters=50))
    rows = CLI["collect"](tmp_path, plan)
    assert rows[4]["split_sha256"] == "split-1" and "test_mae" not in rows[4]
    with (tmp_path / "aggregate.csv").open() as f:
        groups = list(csv.DictReader(f))
    assert float(groups[0]["mean_test_accuracy"]) == pytest.approx(.45)
    assert float(groups[0]["sample_std"]) == pytest.approx(np.std(np.arange(10) / 10, ddof=1))
    assert groups[1]["mean_test_accuracy"] == ""
    tr._json(tmp_path / "fold-1.json", dict(fold=1, split_sha256="wrong"))
    with pytest.raises(ValueError, match="summary"):
        CLI["collect"](tmp_path, plan)
    tu_spec["seeds"].pop()
    with pytest.raises(ValueError, match="seed per fold"):
        CLI["plan_for"](tu_spec, "rev")


def test_tu_load_case_passes_fold_and_keeps_split_seed_fixed(tu_spec, monkeypatch):
    from types import SimpleNamespace

    def fake_load(name, **kwargs):
        assert name == "reddit-binary"
        assert kwargs == dict(root="tmp", lifting="graph", features="constant",
                              split_protocol="published", fold=2, num_folds=10)
        return SimpleNamespace(split_sha256="two", info=SimpleNamespace(options={"fold": 2}, out_channels=2),
                               splits=dict(train=range(1620), val=range(1620, 1800), test=range(1800, 2000)))

    monkeypatch.setattr("Lefschetz.data.load", fake_load)
    tu_spec["seeds"][2] = 42
    case = CLI["plan_for"](tu_spec, "rev")["cases"][8]
    assert CLI["load_case"](tu_spec, case, "tmp").split_sha256 == "two"
    assert "fold" not in tu_spec["data"]


def test_tu_resume_selection_and_scheduler(tmp_path, tu_data, tu_spec, monkeypatch):
    device = tr.deterministic_device("cpu")
    args = (tu_data, tu_spec, "identity", 0, device)
    original = tr._epoch
    tests = []

    def epoch(model, store, ids, *args, **kwargs):
        result = original(model, store, ids, *args, **kwargs)
        if ids is tu_data.splits["val"]:
            ce, acc = next(validation)
            result.update(ce=ce, accuracy=acc)
        if ids is tu_data.splits["test"]:
            tests.append(tr.state_digest(model))
        return result

    monkeypatch.setattr(tr, "_epoch", epoch)
    # Best CE at epoch 3, best accuracy at 2 and 3. A tie must keep epoch 2.
    trajectory = [(.7, .5), (.8, 1.), (.4, 1.)]
    validation = iter(trajectory)
    ref = tr.fit(*args, tmp_path / "ref", "revision", fold=0, verify=False)
    assert tests == [ref["best_sha256"]]
    tests.clear()
    validation = iter(trajectory)
    assert tr.fit(*args, tmp_path, "revision", fold=0, verify=False, pause_after=1) is None
    assert not tests
    for _ in range(2):
        assert tr.fit(*args, tmp_path, "revision", fold=0, verify=False) == ref
    assert tests == [ref["best_sha256"]]
    assert ref["best_epoch"] == 2 and ref["best_val_accuracy"] == 1.
    assert ref["test_accuracy"] == ref["test"]["accuracy"] and "test_mae" not in ref
    last = torch.load(tmp_path / "identity-f0-s0" / "last.pt", weights_only=True)
    assert last["scheduler"]["best"] == .4 and last["config"]["fold"] == 0
    assert all("ce" in r["train"] and "test" not in r for r in last["history"])


def test_tu_folds_share_environment_but_bind_splits(tmp_path, tu_spec, tu_data):
    device = tr.deterministic_device("cpu")
    tu_spec["seeds"] = [0] * 10

    def run(method, fold):
        return tr.fit(tu_data, tu_spec, method, 0, device, tmp_path, "rev", fold=fold, pause_after=1)

    run("identity", 0)
    run("topk", 0)
    with pytest.raises(ValueError, match="fold"):
        run("identity", 1)
    tu_data.info.options["fold"] = 1
    tu_data.split_sha256 = "fold-one"
    tu_data.splits["val"], tu_data.splits["test"] = tu_data.splits["test"], tu_data.splits["val"]
    run("identity", 1)
    assert (tmp_path / "identity-f1-s0" / "last.pt").exists()
    tu_data.split_sha256 = "different"
    with pytest.raises(ValueError, match="fold-1.json"):
        run("sag", 1)


def test_tu_reject_incompatible_objective_or_labels(tu_data, tu_spec):
    tu_spec["selection"] = "min_val_mae"
    with pytest.raises(ValueError, match="selection"):
        CLI["plan_for"](tu_spec, "rev")
    tu_spec["selection"] = "max_val_accuracy"
    tu_data.store.y[0] = 2
    with pytest.raises(ValueError, match="integer class"):
        tr.smoke(tu_data, tu_spec, "identity", 0, "cpu")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tu_cuda_repeated_steps(tu_data, tu_spec):
    device = tr.deterministic_device("cuda")
    checks = [tr.smoke(tu_data, tu_spec, method, 0, device) for method in CLI["METHODS"]]
    assert len({r["initial_shared"] for r in checks}) == 1
    assert all("ce" in r["train"] and "accuracy" in r["val"] for r in checks)


def test_reddit_protocol_and_cli_plan(tmp_path, monkeypatch):
    import sys

    spec = CLI["read"](CLI["REDDIT_SPEC"])
    assert spec["protocol"] == "reddit-graph-v1"
    assert spec["data"] == dict(dataset="reddit-binary", lifting="graph", features="constant",
                                split_protocol="published", num_folds=10)
    assert spec["backbone"] == dict(channels=64, encoder_layers=2, block_layers=1, jk="cat",
                                    readout="sum", head_layers=2, dropout=0.)
    assert spec["training"] == dict(batch_size=8, epochs=200, loss="ce", optimizer="adam", lr=.001,
                                    weight_decay=0., scheduler="plateau", factor=.5, patience=15,
                                    min_lr=1e-5, eval_every=1)
    assert spec["selection"] == "max_val_accuracy" and spec["stages"] == 2
    assert spec["sparse_methods"] == CLI["read"](CLI["SPEC"])["sparse_methods"]
    monkeypatch.setenv("EMPOOL_GRAPH_SNAPSHOT", "fixture")
    monkeypatch.setattr(sys, "argv", ["graph_benchmark.py", "plan", "--reddit", "--root", str(tmp_path)])
    CLI["main"]()
    plan = CLI["read"](tmp_path / "plan.json")
    assert plan["spec"] == spec
    assert plan["cases"] == [dict(method=m, seed=f, fold=f)
                             for f in range(10) for m in ("identity", "topk", "sag", "edge")]
    spec["training"]["epochs"] = 201
    with pytest.raises(ValueError, match="protocol name"):
        CLI["plan_for"](spec, "rev")


def test_reddit_preflight_and_short_pilot(tmp_path, tu_data, monkeypatch):
    from empool_benchmarks.graph.preflight import largest_training_batch, reddit_preflight

    device = tr.deterministic_device("cpu")
    spec = CLI["read"](CLI["REDDIT_SPEC"])
    plan = CLI["plan_for"](spec, "fixture")
    assert largest_training_batch(tu_data, 3).tolist() == [5, 4, 1]
    original = tu_data.store.batch

    def train_or_validation_only(ids):
        assert set(ids.tolist()).isdisjoint(tu_data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(tu_data.store, "batch", train_or_validation_only)
    folder = reddit_preflight(tu_data, plan, 0, device, root=tmp_path, pilot_epochs=1)
    report = CLI["read"](folder / "smoke.json")
    assert report["largest_train_vertices"] == [7, 6, 5, 4, 3, 2]
    assert set(report["methods"]) == set(CLI["METHODS"])
    for method, checks in report["methods"].items():
        assert checks["regular"]["initial_shared"] == checks["largest"]["initial_shared"]
        assert checks["largest"]["peak_allocated_bytes"] is None
        case = folder / "pilot" / f"{method}-f0-s0"
        assert (case / "last.pt").exists() and not (case / "summary.json").exists()
        assert len((case / "metrics.jsonl").read_text().splitlines()) == 1
    assert "test" in tu_data.splits


def test_reddit_spread_resume_and_paired_smoke(tmp_path, tu_data):
    from empool_benchmarks.graph.preflight import spread_preflight
    from empool_benchmarks.graph.spread_jobs import prepare_parts

    device = tr.deterministic_device("cpu")
    base = CLI["read"](CLI["REDDIT_SPEC"])
    plan = CLI["plan_for"](base, "rev", spread=CLI["read"](CLI["REDDIT_SPREAD_SPEC"]))
    spec = plan["spec"]
    assert plan["cases"] == [dict(method="spread", fold=f, seed=f) for f in range(10)]
    assert all(spec[k] == v for k, v in base.items())
    assert spec["budget"] == dict(seconds=86400, workers=4)
    store = tu_data.store
    inputs = dict(seed=0, stages=2, options=spec["spread"], revision="rev")
    folder = tmp_path / "resume"
    prepare_parts(folder, store, inputs, 1, ids=[5, 1])
    existing = folder / "parts/5.json"
    stamp = existing.stat().st_mtime_ns
    actual = prepare_parts(folder, store, inputs, 2)
    assert existing.stat().st_mtime_ns == stamp
    reference = tr.prepare_spread(store, 0, 2, **spec["spread"])
    assert all(torch.equal(a, b) for a, b in zip(actual, reference))
    with pytest.raises(ValueError, match="cache mismatch"):
        prepare_parts(folder, store, dict(inputs, seed=1), 1)
    saved = CLI["read"](existing)
    saved["record"]["rows"][0][0] += 1
    existing.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="cache mismatch"):
        prepare_parts(folder, store, inputs, 1)

    spec["budget"]["workers"] = 1
    smoke = spread_preflight(tu_data, plan, plan["cases"][0], device, root=tmp_path)
    report = CLI["read"](smoke / "smoke.json")
    assert set(report["ids"]).isdisjoint(tu_data.splits["test"].tolist())
    assert report["check"]["initial_shared"] == tr.state_digest(
        tr.build_model(tu_data.info, spec, "identity", 0), shared=True)
    assert not (smoke / "summary.json").exists()


def test_reddit_asap_plan_and_pilot(tmp_path, tu_data, monkeypatch):
    import sys
    from empool_benchmarks.graph.preflight import reddit_preflight

    base = CLI["read"](CLI["REDDIT_SPEC"])
    extension = CLI["read"](CLI["REDDIT_ASAP_SPEC"])
    monkeypatch.setenv("EMPOOL_GRAPH_SNAPSHOT", "fixture")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["graph_benchmark.py", "plan", "--reddit-asap"])
    CLI["main"]()
    root = tmp_path / "runs/reddit-graph-asap-v1"
    plan = CLI["read"](root / "plan.json")
    assert plan["cases"] == [dict(method="asap", fold=f, seed=f) for f in range(10)]
    assert plan["spec"] == {**base, "budget": {"seconds": 86400}, "sparse_methods": {
        **base["sparse_methods"], "asap": {"ratio": .5, "max_nodes": 8192, "packed": True}}}
    assert len(CLI["plan_for"](base, "fixture")["cases"]) == 40
    assert CLI["read"](CLI["ASAP_SPEC"])["asap"]["max_nodes"] == 64
    with pytest.raises(ValueError, match="ASAP"):
        CLI["plan_for"](base, "fixture", asap=extension, spread=CLI["read"](CLI["REDDIT_SPREAD_SPEC"]))
    with pytest.raises(ValueError, match="ASAP"):
        CLI["plan_for"](base, "fixture", asap=CLI["read"](CLI["ASAP_SPEC"]))

    original = tu_data.store.batch

    def check_batch(ids):
        assert set(ids.tolist()).isdisjoint(tu_data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(tu_data.store, "batch", check_batch)
    preflight = reddit_preflight(tu_data, plan, 0, tr.deterministic_device("cpu"),
                                 root=tmp_path / "preflight", pilot_epochs=1)
    report = CLI["read"](preflight / "smoke.json")
    assert set(report["methods"]) == {"asap"}
    for kind in ("regular", "largest"):
        assert report["methods"]["asap"][kind]["initial_shared"] == report["identity_initial_shared"]
    pilot = preflight / "pilot/asap-f0-s0"
    assert (pilot / "last.pt").exists() and not (pilot / "summary.json").exists()
    assert not (root / "asap-f0-s0").exists()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reddit_asap_deterministic_cuda(tu_data):
    spec = CLI["plan_for"](CLI["read"](CLI["REDDIT_SPEC"]), "fixture",
                           asap=CLI["read"](CLI["REDDIT_ASAP_SPEC"]))["spec"]
    replay = tr.smoke(tu_data, spec, "asap", 0, tr.deterministic_device("cuda"))
    identity = tr.build_model(tu_data.info, spec, "identity", 0)
    assert replay["initial_shared"] == tr.state_digest(identity, shared=True)


def test_reddit_dense_plan_and_pilot(tmp_path, tu_data, monkeypatch):
    import sys
    from empool_benchmarks.graph.preflight import reddit_preflight

    base = CLI["read"](CLI["REDDIT_SPEC"])
    extension = CLI["read"](CLI["REDDIT_DENSE_SPEC"])
    zinc = CLI["read"](CLI["DENSE_SPEC"])
    methods = ("diffpool", "mincut")
    monkeypatch.setenv("EMPOOL_GRAPH_SNAPSHOT", "fixture")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["graph_benchmark.py", "plan", "--reddit-dense"])
    CLI["main"]()
    root = tmp_path / "runs/reddit-graph-dense-v1"
    plan = CLI["read"](root / "plan.json")
    assert plan["cases"] == [dict(method=m, fold=f, seed=f) for f in range(10) for m in methods]
    assert plan["spec"] == {**base, "budget": {"seconds": 86400}, "dense_methods": {
        m: {**zinc[m], "max_nodes": 8192, "packed": True} for m in methods}}
    assert "dense_methods" not in CLI["plan_for"](base, "fixture")["spec"]
    with pytest.raises(ValueError, match="dense"):
        CLI["plan_for"](base, "fixture", dense=zinc)
    with pytest.raises(ValueError, match="dense"):
        CLI["plan_for"](base, "fixture", dense={**extension, "budget": {"seconds": 1}})
    for option in ("asap", "spread"):
        extra = CLI["read"](CLI[f"REDDIT_{option.upper()}_SPEC"])
        with pytest.raises(ValueError):
            CLI["plan_for"](base, "fixture", dense=extension, **{option: extra})

    original = tu_data.store.batch

    def check_batch(ids):
        assert set(ids.tolist()).isdisjoint(tu_data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(tu_data.store, "batch", check_batch)
    folder = reddit_preflight(tu_data, plan, 0, tr.deterministic_device("cpu"),
                              root=tmp_path / "preflight", pilot_epochs=1)
    report = CLI["read"](folder / "smoke.json")
    assert set(report["methods"]) == set(methods)
    for method in methods:
        for kind in ("regular", "largest"):
            check = report["methods"][method][kind]
            assert check["initial_shared"] == report["identity_initial_shared"]
            assert set(check["train"]["aux_losses"]) == {
                f"pool{i}.{key}" for i in range(2) for key in zinc[method]["weights"]}
        pilot = folder / "pilot" / f"{method}-f0-s0"
        assert (pilot / "last.pt").exists() and not (pilot / "summary.json").exists()
        assert not (root / pilot.name).exists()


@pytest.mark.cuda
@pytest.mark.parametrize("method", ["diffpool", "mincut"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reddit_dense_deterministic_cuda(tu_data, method):
    spec = CLI["plan_for"](CLI["read"](CLI["REDDIT_SPEC"]), "fixture",
                           dense=CLI["read"](CLI["REDDIT_DENSE_SPEC"]))["spec"]
    replay = tr.smoke(tu_data, spec, method, 0, tr.deterministic_device("cuda"))
    identity = tr.build_model(tu_data.info, spec, "identity", 0)
    assert replay["initial_shared"] == tr.state_digest(identity, shared=True)


@pytest.fixture(params=["proteins", "nci1"])
def native_tu(request, tu_data):
    name = request.param
    # Exercise multichannel floats through the shared embedding, including
    # a continuous first column on PROTEINS. Use tiny offline graphs.
    x = tu_data.store.x[0]
    labels = torch.arange(len(x)) % 3
    x = torch.nn.functional.one_hot(labels, 3).float()
    if name == "proteins":
        x = torch.cat((torch.linspace(0, 1, len(x))[:, None], x), dim=1)
    tu_data.store.x[0] = x
    tu_data.info.name = name
    tu_data.info.in_channels = [x.size(1), 0]
    tu_data.info.options["features"] = "native"
    spec = CLI["read"](CLI["TU_SPECS"][name])
    return tu_data, CLI["plan_for"](spec, "fixture")


def test_native_tu_preflight_and_pilot(native_tu, tmp_path, monkeypatch):
    from empool_benchmarks.graph.preflight import tu_preflight

    data, plan = native_tu
    plan["spec"]["budget"]["workers"] = 1
    original = data.store.batch

    def checked(ids):
        assert set(ids.tolist()).isdisjoint(data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(data.store, "batch", checked)
    folder = tu_preflight(data, plan, 0, tr.deterministic_device("cpu"), root=tmp_path, pilot_epochs=1)
    report = CLI["read"](folder / "smoke.json")
    assert tuple(report["methods"]) == CLI["TU_METHODS"]
    digest = report["methods"]["identity"]["regular"]["initial_shared"]
    orders = set()
    for method, checks in report["methods"].items():
        for label in ("regular", "largest"):
            assert checks[label]["initial_shared"] == digest
        case = folder / "pilot" / f"{method}-f0-s0"
        assert not (case / "summary.json").exists()
        assert CLI["read"](case / "config.json")["initial_shared"] == digest
        orders.add(CLI["read"](case / "metrics.jsonl")["order_sha256"])
    assert len(orders) == 1
    spread = folder / "pilot/spread-f0-s0"
    parts = {int(p.stem) for p in (spread / "parts").glob("*.json")}
    assert parts == set(torch.cat([data.splits[k] for k in ("train", "val")]).tolist())
    with pytest.raises(ValueError, match="cache mismatch"):
        tr._spread_cache(spread, data.store, plan["spec"], 0, "fixture")


def test_native_tu_subset_and_validation(native_tu, tmp_path):
    from empool_benchmarks.graph.preflight import tu_preflight, validate_tu_inputs

    data, plan = native_tu
    spec = plan["spec"]
    folder = tu_preflight(data, plan, 0, tr.deterministic_device("cpu"),
                          root=tmp_path, methods=["diffpool", "sag"])
    report = CLI["read"](folder / "smoke.json")
    assert set(report["methods"]) == {"diffpool", "sag"}
    assert report["identity_initial_shared"] == report["methods"]["sag"]["regular"]["initial_shared"]
    with pytest.raises(ValueError, match="fold"):
        validate_tu_inputs(data, spec, 1)
    data.info.options["features"] = "constant"
    with pytest.raises(ValueError, match="features"):
        validate_tu_inputs(data, spec, 0)
    data.info.options["features"] = "native"
    data.store.num_cells[0, 0] = spec["spread"]["max_nodes"] + 1
    with pytest.raises(ValueError, match="configured range"):
        validate_tu_inputs(data, spec, 0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_tu_paired_cuda(native_tu, tmp_path):
    from empool_benchmarks.graph.preflight import tu_preflight

    data, plan = native_tu
    plan["spec"]["budget"]["workers"] = 1
    folder = tu_preflight(data, plan, 0, tr.deterministic_device("cuda"), root=tmp_path)
    report = CLI["read"](folder / "smoke.json")
    assert all(check["largest"]["peak_allocated_bytes"] > 0 for check in report["methods"].values())


@pytest.fixture
def molhiv(data):
    data.store.x[0] = data.store.x[0].repeat(1, 9)
    data.store.y = (torch.arange(10) % 2).float().view(-1, 1)
    data.info = DatasetInfo("molhiv", 1, [[4] * 9, 0], 1, "binary", "bce", "rocauc", True,
                            options={"lifting": "graph"})
    spec = CLI["read"](CLI["MOLHIV_SPEC"])
    plan = CLI["plan_for"](spec, "fixture")
    spec["budget"].update(workers=1, graphs_per_part=3)
    spec["training"].update(epochs=3, batch_size=4)
    return data, plan


def test_molhiv_epoch_with_single_class_batches_and_tail(molhiv):
    from empool_benchmarks.graph import GraphOutput

    data, plan = molhiv
    logits = torch.tensor([0., 1., 1., 3., 2.]).view(-1, 1)
    y = torch.tensor([0., 0., 1., 1., 0.]).view(-1, 1)
    data.store.y[:5] = y

    class Fixed(torch.nn.Module):
        pools = ()

        def forward(self, batch):
            return GraphOutput(logits[batch.ids], {}, [], [(len(batch), 0)])

    task = tr._task(data, plan["spec"])
    for n in (1, 2, 4, 5):
        result = tr._epoch(Fixed(), data.store, torch.arange(5), n, "cpu", task=task)
        assert result["rocauc"] == pytest.approx(.75)
        assert result["bce"] == pytest.approx(torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item())
    data.store.y[1] = float("nan")
    with pytest.raises(ValueError, match="binary target"):
        tr._task(data, plan["spec"])


def test_molhiv_ogb_parity():
    evaluator = pytest.importorskip("ogb.graphproppred").Evaluator(name="ogbg-molhiv")
    y = np.array([0, 0, 1, 1, 0])[:, None]
    scores = np.array([100., 101., 101., 103., 102.])[:, None]
    expected = evaluator.eval(dict(y_true=y, y_pred=scores))["rocauc"]
    assert tr.binary_rocauc(y, scores) == pytest.approx(expected)


def test_molhiv_preflight_and_cache(molhiv, tmp_path, monkeypatch):
    from empool_benchmarks.graph.preflight import molhiv_preflight, validate_molhiv_inputs

    data, plan = molhiv
    spec = plan["spec"]
    original = data.store.batch

    def checked(ids):
        assert set(ids.tolist()).isdisjoint(data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(data.store, "batch", checked)
    folder = molhiv_preflight(data, plan, 3, tr.deterministic_device("cpu"), root=tmp_path, pilot_epochs=1)
    report = CLI["read"](folder / "smoke.json")
    assert report["seed"] == 3 and report["fold"] is None
    assert tuple(report["methods"]) == CLI["TU_METHODS"]
    initial, orders = set(), set()
    for method, checks in report["methods"].items():
        for check in checks.values():
            initial.add(check["initial_shared"])
            assert "bce" in check["train"] and "rocauc" in check["val"]
        case = folder / "pilot" / f"{method}-s3"
        assert not (case / "summary.json").exists()
        orders.add(CLI["read"](case / "metrics.jsonl")["order_sha256"])
    assert len(initial) == len(orders) == 1
    spread = folder / "pilot/spread-s3"
    assert len(list((spread / "parts").glob("group-*.json"))) == 3
    ids = torch.cat([data.splits["train"], data.splits["val"]])
    expected = tr.prepare_spread(data.store, 3, 2, ids=ids, **spec["spread"])
    (spread / "spread.pt").unlink()
    (spread / "parts/group-3.json").unlink()
    actual, _ = tr._spread_cache(spread, data.store, spec, 3, "fixture", ids=ids)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    data.info.options["lifting"] = "ring"
    with pytest.raises(ValueError, match="graph-only"):
        validate_molhiv_inputs(data, spec)


def test_molhiv_selection_resume_and_test_once(molhiv, tmp_path, monkeypatch):
    data, plan = molhiv
    device = tr.deterministic_device("cpu")
    original = tr._epoch
    scores = iter([.7, .8, .8])
    tests = []

    def record(model, store, ids, *args, **kwargs):
        result = original(model, store, ids, *args, **kwargs)
        if ids is data.splits["val"]:
            result["rocauc"] = next(scores)
        if ids is data.splits["test"]:
            tests.append(tr.state_digest(model))
        return result

    monkeypatch.setattr(tr, "_epoch", record)
    args = (data, plan["spec"], "identity", 1, device, tmp_path, "fixture")
    assert tr.fit(*args, pause_after=1, verify=False) is None
    assert not tests
    result = tr.fit(*args, verify=False)
    assert result["best_epoch"] == 2 and result["best_val_rocauc"] == .8
    assert result["split_sha256"] == data.split_sha256
    assert 0 <= result["test_rocauc"] <= 1
    assert tr.fit(*args, verify=False) == result
    assert tests == [result["best_sha256"]]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_molhiv_paired_cuda(molhiv, tmp_path):
    from empool_benchmarks.graph.preflight import molhiv_preflight

    data, plan = molhiv
    folder = molhiv_preflight(data, plan, 0, tr.deterministic_device("cuda"), root=tmp_path)
    report = CLI["read"](folder / "smoke.json")
    assert all(check["largest"]["peak_allocated_bytes"] > 0 for check in report["methods"].values())


@pytest.fixture
def peptides(data):
    data.store.x[0] = data.store.x[0].repeat(1, 9)
    data.store.y = ((torch.arange(10)[:, None] + torch.arange(10)) % 2).float()
    data.info = DatasetInfo("peptides-func", 1, [[4] * 9, 0], 10, "multilabel", "bce", "ap", True,
                            options={"lifting": "graph"})
    spec = CLI["read"](CLI["PEPTIDES_SPEC"])
    plan = CLI["plan_for"](spec, "fixture")
    spec["budget"].update(workers=1, graphs_per_part=3)
    spec["training"].update(epochs=3, batch_size=4)
    return data, plan


def test_peptides_loss_and_ap_across_uneven_batches(peptides):
    from empool_benchmarks.graph import GraphOutput
    from sklearn.metrics import average_precision_score

    data, plan = peptides
    y = data.store.y[:5]
    logits = torch.arange(50).reshape(5, 10).float().sin()
    task = tr._task(data, plan["spec"])

    class Fixed(torch.nn.Module):
        pools = ()

        def forward(self, batch):
            return GraphOutput(logits[batch.ids], {}, [], [(len(batch), 0)])

    for n in (1, 2, 4, 5):
        result = tr._epoch(Fixed(), data.store, torch.tensor([2, 4, 0, 3, 1]), n, "cpu", task=task)
        assert result["bce"] == pytest.approx(torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item())
        assert result["ap"] == pytest.approx(average_precision_score(y.numpy(), logits.numpy(), average="macro"))
        assert result["ap_per_label"] == pytest.approx(average_precision_score(y.numpy(), logits.numpy(), average=None))
    data.store.y[0, 9] = float("nan")
    with pytest.raises(ValueError, match="ten finite binary"):
        tr._task(data, plan["spec"])


def test_peptides_paired_pilot_excludes_test(peptides, tmp_path, monkeypatch):
    from empool_benchmarks.graph.preflight import peptides_preflight, validate_peptides_inputs

    data, plan = peptides
    original = data.store.batch

    def checked(ids):
        assert set(ids.tolist()).isdisjoint(data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(data.store, "batch", checked)
    folder = peptides_preflight(data, plan, 4, tr.deterministic_device("cpu"), root=tmp_path, pilot_epochs=1)
    report = CLI["read"](folder / "smoke.json")
    assert report["seed"] == 4 and report["fold"] is None
    assert tuple(report["methods"]) == CLI["TU_METHODS"]
    initial, orders = set(), set()
    for method, checks in report["methods"].items():
        for check in checks.values():
            initial.add(check["initial_shared"])
            assert len(check["val"]["ap_per_label"]) == 10
        case = folder / "pilot" / f"{method}-s4"
        assert not (case / "summary.json").exists()
        orders.add(CLI["read"](case / "metrics.jsonl")["order_sha256"])
    assert len(initial) == len(orders) == 1
    data.info.options["lifting"] = "ring"
    with pytest.raises(ValueError, match="graph-only"):
        validate_peptides_inputs(data, plan["spec"])


def test_peptides_resume_earliest_maximum_and_test_once(peptides, tmp_path, monkeypatch):
    data, plan = peptides
    original = tr._epoch
    scores = iter([.42, .56, .56])
    tests = []

    def record(model, store, ids, *args, **kwargs):
        result = original(model, store, ids, *args, **kwargs)
        if ids is data.splits["val"]:
            result["ap"] = next(scores)
        if ids is data.splits["test"]:
            tests.append(tr.state_digest(model))
        return result

    monkeypatch.setattr(tr, "_epoch", record)
    args = (data, plan["spec"], "identity", 2, tr.deterministic_device("cpu"), tmp_path, "fixture")
    assert tr.fit(*args, pause_after=1, verify=False) is None
    assert not tests
    result = tr.fit(*args, verify=False)
    assert result["best_epoch"] == 2 and result["best_val_ap"] == .56
    assert result["split_sha256"] == data.split_sha256
    assert 0 <= result["test_ap"] <= 1
    assert tr.fit(*args, verify=False) == result
    assert tests == [result["best_sha256"]]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_peptides_paired_cuda(peptides, tmp_path):
    from empool_benchmarks.graph.preflight import peptides_preflight

    data, plan = peptides
    folder = peptides_preflight(data, plan, 0, tr.deterministic_device("cuda"), root=tmp_path)
    report = CLI["read"](folder / "smoke.json")
    assert all(check["largest"]["peak_allocated_bytes"] > 0 for check in report["methods"].values())


@pytest.mark.parametrize("path", [CLI["SPEC"], CLI["REDDIT_SPEC"], *CLI["TU_SPECS"].values(),
                                  *CLI["MOLECULAR_SPECS"].values()])
def test_empool_pairing_and_local_scope(path):
    reference = CLI["plan_for"](CLI["read"](path), "rev")
    production = CLI["empool_plan"](path, "rev")
    local = CLI["empool_plan"](path, "rev", local=True)
    expected = [dict(c, method="empool") for c in reference["cases"] if c["method"] == "identity"]
    assert production["cases"] == local["cases"] == expected
    assert len(expected) == (4 if path == CLI["SPEC"] else 10)
    for key, value in reference["spec"].items():
        assert production["spec"][key] == value
        if key != "budget":
            assert local["spec"][key] == value
    assert local["spec"]["local_cpu"] and "budget" not in local["spec"]
    if path != CLI["SPEC"]:
        assert production["spec"]["budget"]["seconds"] == 86400


def test_empool_multigraph_quotient():
    from types import SimpleNamespace
    from Lefschetz import MorseMatching, MuLefschetzComplex, PairingGraph
    from empool_benchmarks.graph.empool import _contract

    def contract(cx, x, parents):
        graph = PairingGraph.build(cx, 1)
        m = MorseMatching(cx, {1: graph}, {1: torch.tensor(parents)})
        result = _contract(x, SimpleNamespace(matching=m))
        result.validate(2, 1)
        n, e = cx.num_cells
        r, f = result.state.num_cells
        assert e - n == f - r
        adj = torch.sparse_coo_tensor(result.edge_index, result.edge_weight, (r, r)).to_dense()
        return result, adj

    cx = MuLefschetzComplex.disjoint_union([
        graph_complex(3, [(0, 1), (0, 1), (0, 2), (1, 2)]), graph_complex(1, [])
    ])
    x = torch.tensor([[1.], [2.], [4.], [8.]], requires_grad=True)
    first, a = contract(cx, x, [-1, 0, -1, -1])
    assert a.tolist() == [[2, 2, 0], [2, 0, 0], [0, 0, 0]]
    assert first.x.tolist() == [[3], [4], [8]]
    # The retained loop cannot be contracted at the next stage.
    assert PairingGraph.build(first.state, 1).links.tolist() == [1, 2]
    second, a = contract(first.state, first.x, [-1, 0, -1])
    assert a.tolist() == [[4, 0], [0, 0]]
    assert second.x.tolist() == [[7], [8]]
    second.x.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_empool_score_update_and_single_draw(data, spec, monkeypatch):
    device = tr.deterministic_device("cpu")
    model = tr.build_model(data.info, spec, "empool", 0)
    seen = []
    original = tr.one_sample_loss

    def checked(loss, samples):
        assert loss.ndim == 1 and len(samples) == 2
        assert all(s.score_delta.shape == loss.shape for s in samples)
        objective = original(loss, samples)
        assert objective.item() == loss.mean().item()
        seen.append(len(loss))
        return objective

    monkeypatch.setattr(tr, "one_sample_loss", checked)
    opt = tr._optimizer(model, spec["training"])
    tr._epoch(model, data.store, torch.arange(10), 3, device, opt)
    assert seen == [3, 3, 3, 1]
    for pool in model.pools:
        for name, bound in pool.scorer.readout_bounds.items():
            assert 0 < pool.scorer.get_parameter(name).norm() <= bound
    model.eval()
    out = model(data.store.batch(torch.arange(3)))
    assert all(s.score_delta is None for s in out.samples)
    assert not out.aux_losses


@pytest.mark.parametrize("fixture", ["data", "tu_data", "molhiv", "peptides"])
def test_empool_cpu_tasks(fixture, request):
    item = request.getfixturevalue(fixture)
    data = item[0] if isinstance(item, tuple) else item
    _empool_replay(data)


def test_empool_native_tu(native_tu):
    _empool_replay(native_tu[0])


def _empool_replay(data):
    path = {"zinc": CLI["SPEC"], "reddit-binary": CLI["REDDIT_SPEC"],
            **CLI["TU_SPECS"], **CLI["MOLECULAR_SPECS"]}[data.info.name]
    plan = CLI["empool_plan"](path, "rev", local=True)
    spec = plan["spec"]
    device = tr.deterministic_device("cpu")
    replay = tr.smoke(data, spec, "empool", 0, device)
    identity = tr.build_model(data.info, spec, "identity", 0)
    assert replay["initial_shared"] == tr.state_digest(identity, shared=True)


def test_empool_local_cli(tmp_path, data, monkeypatch):
    import sys

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EMPOOL_GRAPH_SNAPSHOT", "fixture")
    monkeypatch.setitem(CLI["main"].__globals__, "load_case", lambda *args: data)
    original = data.store.batch

    def checked(ids):
        assert not set(ids.tolist()).intersection(data.splits["test"].tolist())
        return original(ids)

    monkeypatch.setattr(data.store, "batch", checked)
    for action in ("plan", "status", "smoke"):
        args = ["graph_benchmark.py", action, "--empool", "--local"]
        if action == "smoke":
            args.extend(["--pilot-epochs", "1"])
        monkeypatch.setattr(sys, "argv", args)
        CLI["main"]()
    plan = CLI["read"](tmp_path / "runs/zinc-graph-empool-v1-cpu/plan.json")
    assert plan == CLI["empool_plan"](CLI["SPEC"], "fixture", local=True)
    assert not (tmp_path / "runs/zinc-graph-empool-v1").exists()
    path, = (tmp_path / "runs/zinc-empool-preflight").glob("*/pilot/empool-s0/config.json")
    assert CLI["read"](path)["runtime"]["device"] == "cpu"
    assert not path.with_name("summary.json").exists()


def test_root_bias_sweep(data, spec, tmp_path, monkeypatch):
    device = tr.deterministic_device("cpu")
    original = tr.build_model(data.info, spec, "empool", 0)
    spec["empool"].update(root_bias=[0., 0.], validation_only=True)
    assert tr.smoke(data, spec, "empool", 0, device) == tr.smoke(
        data, {**spec, "empool": {k: v for k, v in spec["empool"].items() if k != "root_bias"}},
        "empool", 0, device)
    spec["empool"]["root_bias"] = [0., 0.5]
    model = tr.build_model(data.info, spec, "empool", 0)
    assert tr.state_digest(original) == tr.state_digest(model)
    assert [p.root_bias for p in model.pools] == [0., 0.5]
    sampler = type(model.pools[1].sampler)
    real = sampler.__call__
    seen = set()

    def check(self, cx, scores, **kwargs):
        def inspect(k, graph):
            a, b = scores(k, graph)
            assert torch.allclose(a, recorded[-1][0] + self_bias[self])
            assert torch.equal(b, recorded[-1][1])
            seen.add((self_bias[self], kwargs["probabilities"]))
            return a, b
        return real(self, cx, inspect, **kwargs)

    recorded = []
    self_bias = {p.sampler: p.root_bias for p in model.pools}
    for pool in model.pools:
        pool.scorer.register_forward_hook(lambda mod, args, out: recorded.append(out))
    with monkeypatch.context() as mp:
        mp.setattr(sampler, "__call__", check)
        tr._epoch(model, data.store, data.splits["train"], 4, device, tr._optimizer(model, spec["training"]))
        tr._epoch(model, data.store, data.splits["val"], 4, device)
    assert seen == {(b, mode) for b in (0., 0.5) for mode in ("rb", False)}
    data.splits.pop("test")
    result = tr.fit(data, spec, "empool", 0, device, tmp_path, "fixture")
    assert "test" not in result and result["val"]["mae"] == result["best_val_mae"]
    assert result == tr.fit(data, spec, "empool", 0, device, tmp_path, "fixture")


def test_zinc_bias_cli(tmp_path, data, monkeypatch):
    import sys
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import zinc_root_bias as sweep

    plan = sweep.empool_plan(sweep.SPEC, "fixture", local=True)
    plan["spec"]["training"].update(epochs=2, batch_size=4)
    plan["spec"]["backbone"]["channels"] = 8
    monkeypatch.setattr(sweep, "empool_plan", lambda *a, **kw: plan)
    monkeypatch.setattr(sweep, "load_case", lambda *a: data)
    monkeypatch.setattr(sweep.subprocess, "run", lambda *a, **kw: type("Clean", (), {"returncode": 0})())
    monkeypatch.setattr(sweep.subprocess, "check_output", lambda *a, **kw: "fixture")
    source = tmp_path / "source"
    tr.fit(data, plan["spec"], "empool", 0, tr.deterministic_device("cpu"), source, "fixture")
    for mode in ("screen", "train"):
        monkeypatch.setattr(sys, "argv", ["sweep", mode, "--source", str(source),
                                         "--seed", "0", "--repeats", "2"])
        sweep.main()
        label = "screen-2" if mode == "screen" else "train"
        path = tmp_path / "runs/zinc-root-bias-v1-cpu" / label / "results.csv"
        rows = list(csv.DictReader(path.read_text().splitlines()))
        assert len(rows) == 5 and float(rows[0]["delta"]) == 0.
