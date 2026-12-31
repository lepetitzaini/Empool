"""Offline TU archives with unordered edges, isolates, loops and ignored attributes."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from Lefschetz.data import DatasetSpec, load, load_spec, manifest_path
from Lefschetz.data.adapters import tu
from Lefschetz.data.cache import cache_path
from Lefschetz.Training import Config, Stats, build_model, metrics, scores, train_step

pytestmark = pytest.mark.integration


def _folds():
    rows = []
    for k in range(10):
        ids = [(i + 2 * k) % 20 for i in range(20)]
        rows.append({"test": ids[:2], "model_selection": [
            {"train": ids[4:][::-1], "validation": ids[2:4]}]})
    return rows


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    def offline(*args):
        pytest.fail("fixture must not download anything")

    monkeypatch.setattr("urllib.request.urlretrieve", offline)

    def make(name, extra_edge=""):
        prefix = name.upper()
        path = tmp_path / "tu" / f"{prefix}.zip"
        path.parent.mkdir(exist_ok=True)
        with ZipFile(path, "w") as archive:
            def write(key, text):
                archive.writestr(f"{prefix}/{prefix}_{key}.txt", text)

            write("graph_labels", "-1\n1\n" * 10)
            write("graph_indicator", "".join(f"{i}\n" * 3 for i in range(1, 21)))
            write("A", "".join(f"{i},{i+1}\n{i+1},{i}\n{i},{i+1}\n{i},{i}\n"
                               for i in reversed(range(1, 61, 3))) + extra_edge)
            write("edge_attributes", "9999\n" * 80)
            if name != "reddit-binary":
                write("node_labels", "1\n2\n1\n" * 20)
            if name == "proteins":
                write("node_attributes", "2.5\n3.5\n4.5\n" * 20)
        index = tmp_path / "splits/sources" / f"{name}-{tu.SPLIT_REVISION}.json"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(json.dumps(_folds()))
        monkeypatch.setitem(tu.SOURCES, name, replace(
            tu.SOURCES[name], graphs=20, archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            split_sha256=hashlib.sha256(index.read_bytes()).hexdigest()))
        return path, index
    return make


@pytest.mark.parametrize("name,width", [("proteins", 3), ("nci1", 2), ("reddit-binary", 1)])
def test_tu_real_pipeline_on_local_archive(name, width, prepare, tmp_path):
    prepare(name)
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    cfg = Config.from_file(path, ["channels=8", "device=cpu"])
    data = load_spec(cfg.dataset_spec(), tmp_path)
    assert data.info.in_channels == [width, 0]
    assert data.info.out_channels == 2 and data.info.metric == "accuracy"
    assert data.splits["train"].tolist() == list(range(19, 3, -1))
    assert data.splits["val"].tolist() == [2, 3]
    assert data.splits["test"].tolist() == [0, 1]
    batch = data.store.batch([0, 1])
    assert batch.complex.num_cells == [6, 2]
    assert batch.x[1] is None and batch.y.tolist() == [[0], [1]]
    assert torch.equal(batch.complex.mu_index[1][1], torch.tensor([0, 1, 3, 4]))
    if name == "reddit-binary":
        assert batch.x[0].eq(1).all()
    else:
        assert batch.x[0][:3, -2:].tolist() == [[1., 0.], [0., 1.], [1., 0.]]
        if name == "proteins":
            assert batch.x[0][:3, 0].tolist() == [2.5, 3.5, 4.5]
    model = build_model(cfg, data.info)
    loss = train_step(model, batch, cfg, data.info, Stats())
    assert torch.isfinite(loss)
    loss.backward()
    perfect = scores(torch.eye(2), data.info.task).numpy()
    assert metrics(perfect, batch.y.numpy(), data.info)["metric"] == 1.0


def test_features_and_folds_have_independent_cache_keys(prepare, tmp_path):
    raw, _ = prepare("reddit-binary")
    base = DatasetSpec("REDDIT-BINARY")
    alt = replace(base, features="degree")
    a = load_spec(base, tmp_path)
    b = load_spec(alt, tmp_path)
    assert cache_path(tmp_path, base) != cache_path(tmp_path, alt)
    assert manifest_path(tmp_path, base) == manifest_path(tmp_path, alt)
    torch.testing.assert_close(b.store.x[0][:3, 0], torch.log1p(torch.tensor([1., 1., 0.])))
    raw.unlink()
    ids = []
    for k in range(10):
        spec = replace(base, fold=k)
        assert cache_path(tmp_path, base) == cache_path(tmp_path, spec)
        ids.extend(load_spec(spec, tmp_path).splits["test"].tolist())
    assert ids == list(range(20))
    assert len(list((tmp_path / "splits").glob("*.json"))) == 10
    generated = replace(base, split_protocol="stratified_kfold", split_seed=7)
    assert manifest_path(tmp_path, generated) != manifest_path(tmp_path, base)
    assert load_spec(generated, tmp_path).store.y.equal(a.store.y)
    custom = tmp_path / "predefined/reddit-binary.json"
    custom.parent.mkdir()
    custom.write_text(json.dumps({"test": [4], "val": [1], "train": [i for i in range(20) if i not in (1, 4)]}))
    assert load("reddit-binary", tmp_path, split_protocol="predefined").splits["test"].tolist() == [4]


def test_invalid_tu_source_is_rejected(prepare, tmp_path):
    prepare("nci1", "1,4\n")
    with pytest.raises(ValueError, match="crosses"):
        load("nci1", tmp_path)
    assert not list((tmp_path / "processed").glob("*.pt"))


def test_no_silent_fallback_to_random_folds(prepare, tmp_path):
    _, source = prepare("proteins")
    source.write_text("[]")
    with pytest.raises(ValueError, match="checksum"):
        load("proteins", tmp_path)
    data = load("proteins", tmp_path, features="labels", split_protocol="stratified")
    assert data.info.in_channels == [2, 0]
    assert [len(data.splits[k]) for k in ("train", "val", "test")] == [12, 4, 4]
    folds = _folds()
    folds[1] = folds[0]
    with pytest.raises(ValueError, match="exactly once"):
        tu._published_folds(folds, 20)


@pytest.mark.parametrize("kwargs", [
    dict(features="native"), dict(lifting="ring"), dict(split_seed=1), dict(fold=10),
    dict(num_folds=3), dict(task="name"), dict(split_protocol="official")])
def test_tu_rejects_unsupported_choices(kwargs):
    with pytest.raises(ValueError):
        DatasetSpec("reddit-binary", **kwargs)


@pytest.mark.parametrize("name,width", [("proteins", 3), ("nci1", 2)])
def test_benchmark_loads_native_archive_and_published_folds(name, width, prepare, tmp_path):
    import runpy

    pytest.importorskip("torch_geometric")
    prepare(name)
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/graph_benchmark.py"))
    spec = cli["read"](cli["TU_SPECS"][name])
    plan = cli["plan_for"](spec, "fixture")
    splits = set()
    for f, row in enumerate(_folds()):
        case = plan["cases"][8 * f]
        data = cli["load_case"](spec, case, tmp_path)
        assert data.info.in_channels == [width, 0]
        assert data.splits["test"].tolist() == row["test"]
        assert data.splits["train"].tolist() == row["model_selection"][0]["train"]
        assert data.splits["val"].tolist() == row["model_selection"][0]["validation"]
        splits.add(data.split_sha256)
    assert len(splits) == 10
