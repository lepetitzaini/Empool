"""Offline checks for shared data, split integrity, old caches and concurrent preparation."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from Lefschetz import Datasets
from Lefschetz.Training import Config, _check_experiment
from Lefschetz.data import REGISTRY, DatasetSpec, load, load_spec, manifest_path
from Lefschetz.data.cache import cache_path
from Lefschetz.data.splits import validate_splits

pytestmark = pytest.mark.integration


def test_legacy_defaults_and_resume(tmp_path):
    cfg = Config()
    assert cfg.run_name() == "zinc-s0-9fdabb32c6629eea"
    old = asdict(cfg)
    for key in ("lifting", "split_protocol", "fold", "num_folds", "eval_seed", "min_class", "version"):
        del old[key]
    _check_experiment(cfg, old)
    with pytest.raises(ValueError, match="lifting"):
        _check_experiment(cfg.replace(lifting="graph"), old)
    assert cache_path(tmp_path, cfg.dataset_spec()).name == "zinc-max_ring=18-v1.pt"
    assert DatasetSpec("ZINC", lifting="ring", max_ring=18) == cfg.dataset_spec()
    for path in Path(__file__).resolve().parents[1].joinpath("configs").glob("*.yaml"):
        assert Config.from_file(path).dataset_spec().name in REGISTRY


@pytest.mark.parametrize("name,kwargs", [
    ("unknown", {}), ("zinc", dict(lifting="simplicial")), ("zinc", dict(max_ring=2)),
    ("zinc", dict(lifting="graph", max_ring=6)), ("molhiv", dict(split_protocol="stratified")),
    ("mantra-2", dict(task="betti", version="../latest")), ("mantra-3", dict(task="name", fold=1)),
    ("mantra-2", dict(task="name", split_protocol="stratified_kfold", fold=3, num_folds=3)),
])
def test_invalid_protocols_fail_before_download(tmp_path, name, kwargs):
    with pytest.raises(ValueError):
        load(name, tmp_path, **kwargs)
    assert not list(tmp_path.iterdir())


def test_graph_has_only_vertex_inputs_and_shares_official_partition(tmp_path):
    arcs = torch.tensor([[2, 1, 0, 2, 1, 0, 1], [0, 0, 1, 1, 2, 2, 1]])
    inputs = (4, arcs, torch.arange(4), torch.arange(7), 4)
    ring, xr = Datasets.molecule(*inputs)
    graph, xg = Datasets.molecule(*inputs, lifting="graph")
    assert graph.num_cells == [4, 3]
    assert torch.equal(graph.mu_index[1], ring.mu_index[1])
    assert torch.equal(xg[0], xr[0]) and xg[1:] == [None]
    a = DatasetSpec("zinc")
    b = DatasetSpec("zinc", lifting="graph", split_seed=99)
    assert cache_path(tmp_path, a) != cache_path(tmp_path, b)
    assert manifest_path(tmp_path, a) == manifest_path(tmp_path, b)


def test_v1_cache_backfills_manifest_without_rewriting_or_downloading(tmp_path):
    cx, x = Datasets.molecule(2, torch.tensor([[0, 1], [1, 0]]), torch.arange(2), torch.ones(2), 18)
    store = Datasets.ComplexStore.build([cx] * 3, [x] * 3, torch.arange(3).float()[:, None])
    info = Datasets.DatasetInfo("zinc", 2, [[28], [4], [16]], 1, "regression", "l1", "mae", False,
                                options={"max_ring": 18})
    path = tmp_path / "processed" / "zinc-max_ring=18-v1.pt"
    path.parent.mkdir()
    splits = dict(train=torch.tensor([2]), val=torch.tensor([0]), test=torch.tensor([1]))
    torch.save(dict(store=store.state(), info=asdict(info), splits=splits), path)
    before = path.read_bytes()
    data = Datasets.load("zinc", tmp_path)
    assert path.read_bytes() == before and data.info == info
    manifest = json.loads(manifest_path(tmp_path, DatasetSpec("zinc")).read_text())
    assert manifest["splits"] == {"train": [2], "val": [0], "test": [1]}


def test_split_seed_independent_of_training_and_representation(mantra_root):
    cfg = Config.from_file(overrides=["dataset=mantra-2", "task=orientability", "split_seed=17"])
    spec = cfg.dataset_spec()
    data = load_spec(spec, mantra_root)
    assert spec == cfg.replace(seed=98, eval_seed=321).dataset_spec()
    other = replace(spec, features="degree", subdivide_test=True)
    paired = load_spec(other, mantra_root)
    assert manifest_path(mantra_root, spec) == manifest_path(mantra_root, other)
    for key, ids in data.splits.items():
        assert torch.equal(ids, paired.splits[key])
    assert len(paired.splits["test_sd"]) == len(data.splits["test"])
    (mantra_root / "mantra/latest/2_manifolds.json.gz").unlink()
    alternate = load_spec(replace(spec, split_seed=13), mantra_root)
    assert not torch.equal(data.splits["train"], alternate.splits["train"])
    assert torch.equal(data.store.y, alternate.store.y)


def test_kfold_covers_once_and_reuses_store(mantra_root):
    tests = []
    for fold in range(5):
        spec = DatasetSpec("mantra-2", task="betti", split_protocol="stratified_kfold",
                           num_folds=5, fold=fold, split_seed=4)
        data = load_spec(spec, mantra_root)
        validate_splits(data.splits, 10)
        test = data.splits["test"]
        assert torch.equal(test, load_spec(spec, mantra_root).splits["test"])
        assert sorted(data.store.y[test, 2].tolist()) == [0, 1]
        tests.extend(test.tolist())
    assert sorted(tests) == list(range(10))
    assert len(list((mantra_root / "processed").glob("*.pt"))) == 1
    with pytest.raises(ValueError, match="stratum"):
        load_spec(replace(spec, num_folds=6), mantra_root)


@pytest.mark.parametrize("ids", [[0, 0], [0], [-1, 1], [0, 4], [0.5, 1.0]])
def test_invalid_split_indices(ids):
    with pytest.raises(ValueError):
        validate_splits(dict(train=torch.tensor(ids), val=torch.tensor([2]), test=torch.tensor([3])), 4)


def test_manifest_mismatch_is_never_silently_replaced(mantra_root):
    spec = DatasetSpec("mantra-2", task="orientability")
    load_spec(spec, mantra_root)
    path = manifest_path(mantra_root, spec)
    record = json.loads(path.read_text())
    record["splits"]["train"][0] = record["splits"]["test"][0]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="manifest"):
        load_spec(spec, mantra_root, force=True)
    assert json.loads(path.read_text()) == record


def test_concurrent_conversion_once_and_failed_rebuild(mantra_root, monkeypatch):
    spec = DatasetSpec("mantra-2", task="betti")
    adapter = REGISTRY[spec.name]
    calls = []

    def slow(*args):
        calls.append(1)
        time.sleep(0.08)
        return adapter.convert(*args)

    monkeypatch.setitem(REGISTRY, spec.name, replace(adapter, convert=slow))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(load_spec, spec, mantra_root) for _ in range(4)]
        results = [job.result(timeout=15) for job in futures]
    assert len(calls) == 1
    assert all(torch.equal(d.splits["train"], results[0].splits["train"]) for d in results)
    path = cache_path(mantra_root, spec)
    before = path.read_bytes()

    def interrupt(obj, tmp):
        Path(tmp).write_bytes(b"incomplete")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        load_spec(spec, mantra_root, force=True)
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))


def test_predefined_partition_preserves_order_and_rejects_leakage(mantra_root):
    spec = DatasetSpec("mantra-2", task="betti", split_protocol="predefined")
    path = mantra_root / "predefined/mantra-2.json"
    path.parent.mkdir()
    ids = {"train": [9, 8, 3, 2], "val": [0, 5], "test": [4, 1, 6, 7]}
    path.write_text(json.dumps(ids))
    for sd in (False, True):
        data = load_spec(replace(spec, subdivide_test=sd), mantra_root)
        assert {k: data.splits[k].tolist() for k in ids} == ids
    ids["train"][0] = 5
    path.write_text(json.dumps(ids))
    with pytest.raises(ValueError, match="overlap"):
        load_spec(spec, mantra_root)
