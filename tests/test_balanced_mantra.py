"""Balanced cohorts, original-source provenance and paired MANTRA labels without downloads."""
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from Lefschetz.data import DatasetSpec, load_spec, manifest_path
from Lefschetz.data.adapters import balanced
from Lefschetz.data.cache import cache_path
from Lefschetz.Training import Config, _check_experiment, metrics

pytestmark = pytest.mark.integration


@pytest.fixture
def cohort(tmp_path, monkeypatch, mantra_root):
    from Lefschetz.data.adapters.mantra import mantra_raw

    def generate(spec, root, dim):
        # Make distinct triangulations of both fixture surfaces by splitting triangles.
        rows = []
        for i, row in enumerate(mantra_raw(2, mantra_root)):
            triangles = row["triangulation"]
            for _ in range(i % 5):
                v = max(map(max, triangles)) + 1
                a, b, c = triangles.pop()
                triangles.extend([[a, b, v], [a, c, v], [b, c, v]])
            rows.append(dict(row, source_id=row["name"] + "-original"))
        return ["S2", "RP2"], rows

    monkeypatch.setattr(balanced, "_generate", generate)
    return DatasetSpec("mantra-2", task="homeomorphism", balanced=True, target_count=5)


def test_shared_balanced_tasks_and_manifest(cohort, tmp_path, monkeypatch):
    spec = cohort
    data = load_spec(spec, tmp_path, verify=-1)
    assert data.info.classes == ["S2", "RP2"] and data.info.metric == "balanced_accuracy"
    assert data.store.y.flatten().bincount().tolist() == [5, 5]
    assert data.info.in_channels == [0, 0, 0]
    path = manifest_path(tmp_path, spec)
    record = json.loads(path.read_text())
    assert record["shared_source_counts"] == {"train_val": 2, "train_test": 2, "val_test": 2}
    assert record["type_ids"] == data.store.y.flatten().tolist()
    assert len(set(record["cohort"]["ids"])) == 10
    other = replace(spec, task="orientability")
    assert path == manifest_path(tmp_path, other)
    assert cache_path(tmp_path, spec) == cache_path(tmp_path, other)
    monkeypatch.setattr(balanced, "_generate", lambda *args: pytest.fail("regenerated cohort"))
    b = load_spec(other, tmp_path)
    assert b.info.out_channels == 1 and b.info.loss == "bce" and b.info.task == "binary"
    assert torch.equal(b.store.y, 1.0 - data.store.y.float())
    for key in ("train", "val", "test"):
        assert data.splits[key].tolist() == b.splits[key].tolist() == record["splits"][key]
    assert torch.equal(load_spec(spec, tmp_path).store.y, data.store.y)
    paired = load_spec(replace(other, subdivide_test=True), tmp_path)
    assert torch.equal(paired.store.y[paired.splits["test_sd"]], b.store.y[b.splits["test"]])
    assert torch.equal(paired.splits["test"], b.splits["test"])


def test_cohort_identity_and_seed_independence(cohort, tmp_path):
    a = load_spec(cohort, tmp_path)
    reseeded = replace(cohort, split_seed=17)
    b = load_spec(reseeded, tmp_path)
    assert a.info.options["cohort"] == b.info.options["cohort"]
    assert not torch.equal(a.splits["train"], b.splits["train"])
    assert cache_path(tmp_path, cohort) == cache_path(tmp_path, reseeded)
    assert manifest_path(tmp_path, cohort) != manifest_path(tmp_path, reseeded)
    degree = replace(cohort, features="degree")
    assert manifest_path(tmp_path, cohort) == manifest_path(tmp_path, degree)
    assert cache_path(tmp_path, cohort) != cache_path(tmp_path, degree)
    for key, value in (("balance_seed", 7), ("n_moves", 11), ("target_count", 50)):
        alt = replace(cohort, **{key: value})
        assert cache_path(tmp_path, cohort) != cache_path(tmp_path, alt)
        assert manifest_path(tmp_path, cohort) != manifest_path(tmp_path, alt)
    folded = replace(cohort, split_protocol="stratified_kfold", fold=1, num_folds=5)
    assert len(load_spec(folded, tmp_path).splits["test"]) == 2


def test_manifest_detects_changed_parent(cohort, tmp_path):
    load_spec(cohort, tmp_path)
    path = manifest_path(tmp_path, cohort)
    obj = json.loads(path.read_text())
    obj["cohort"]["source_ids"][0] = "changed"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="manifest"):
        load_spec(cohort, tmp_path)


def test_bad_balanced_data_rejected(cohort, tmp_path):
    classes, rows = balanced._generate(cohort, tmp_path, 2)
    for change, pattern in [
        ({"id": rows[1]["id"]}, "duplicate.*ID"),
        ({"orientable": False}, "orientability"),
        ({"name": "other"}, "count"),
        ({"triangulation": [f[::-1] for f in rows[1]["triangulation"][::-1]]}, "duplicate.*triangulation"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            balanced._describe([dict(rows[0], **change), *rows[1:]], classes, 2, 5)


@pytest.mark.parametrize("task", ["homeomorphism", "orientability"])
def test_metrics_average_recall_across_classes(task, cohort, tmp_path):
    info = load_spec(replace(cohort, task=task), tmp_path).info
    y = np.array([[0], [0], [0], [1]])
    score = np.zeros((4, info.out_channels))
    result = metrics(score, y, info)
    assert result["accuracy"] == 0.75
    assert result["metric"] == 0.5
    assert result["macro_f1"] == pytest.approx(3 / 7)


def test_balanced_configs_and_checkpoint_compatibility():
    cfg = Config()
    old = asdict(cfg)
    for field in ("balanced", "target_count", "balance_seed", "n_moves"):
        del old[field]
    _check_experiment(cfg, old)
    for dim, count in [(2, 2500), (3, 5000)]:
        for task in ("homeomorphism", "orientability"):
            path = Path(__file__).resolve().parents[1] / "configs" / f"mantra{dim}-balanced-{task}.yaml"
            run = Config.from_file(path)
            spec = run.dataset_spec()
            assert spec.balanced and spec.task == task and spec.target_count == count
            assert run.replace(seed=9).dataset_spec() == spec
            assert run.run_name() != run.replace(balance_seed=9).run_name()
            with pytest.raises(ValueError, match="balance_seed"):
                _check_experiment(run.replace(balance_seed=9), asdict(run))


@pytest.mark.parametrize("kwargs", [dict(target_count=4), dict(balance_seed=-1), dict(n_moves=False),
                                    dict(task="betti"), dict(min_class=12), dict(version="unverified")])
def test_invalid_balancing_options(kwargs):
    with pytest.raises(ValueError):
        DatasetSpec("mantra-2", **{"balanced": True, "task": "homeomorphism", **kwargs})


def test_vertex_cap_separates_cohorts(cohort, tmp_path):
    capped = replace(cohort, max_vertices=10)
    assert manifest_path(tmp_path, capped) != manifest_path(tmp_path, cohort)
    assert cache_path(tmp_path, capped) != cache_path(tmp_path, cohort)
    assert "max_vertices" not in cohort.split_options()
    assert load_spec(capped, tmp_path).store.num_cells[:, 0].max() == 10
    with pytest.raises(ValueError, match="exceeds max_vertices"):
        load_spec(replace(cohort, max_vertices=9), tmp_path)
    with pytest.raises(ValueError, match="max_vertices"):
        DatasetSpec("zinc", max_vertices=10)
    with pytest.raises(ValueError, match="max_vertices"):
        replace(capped, max_vertices=False)


def test_subdivision_shards_share_geometry_only(cohort, tmp_path, monkeypatch):
    from Lefschetz.data import subdivisions

    data = load_spec(cohort, tmp_path)
    other = load_spec(replace(cohort, task="orientability"), tmp_path)
    ids, store = next(subdivisions.subdivision_shards(data, tmp_path, "v13"))
    assert ids == data.splits["test"].tolist()
    assert store.num_cells[:, 0].tolist() == [13, 13]
    assert torch.equal(store.y, data.store.y[ids])
    monkeypatch.setattr(subdivisions, "subdivide", lambda *a, **k: pytest.fail("rebuilt cache"))
    again, binary = next(subdivisions.subdivision_shards(other, tmp_path, "v13"))
    assert ids == again and torch.equal(binary.y, 1.0 - store.y.float())
    assert torch.equal(binary.mu_index[2], store.mu_index[2])
    path, = (tmp_path / "processed" / "subdivisions").glob("*/*.pt")
    payload = torch.load(path, weights_only=True)
    payload["parents"].reverse()
    torch.save(payload, path)
    with pytest.raises(ValueError, match="parents"):
        next(subdivisions.subdivision_shards(data, tmp_path, "v13"))


@pytest.mark.parametrize("task", ["homeomorphism", "orientability"])
def test_checkpoint_evaluation(cohort, task, tmp_path):
    from Lefschetz.Generalization import evaluate_subdivisions
    from Lefschetz.Training import build_model

    cfg = Config(dataset=cohort.name, balanced=True, task=task, target_count=5, channels=8,
                 root=str(tmp_path), device="cpu", pools=1, eval_mode="sample", eval_copies=2)
    data = load_spec(cfg.dataset_spec(), tmp_path)
    path = tmp_path / "best.pt"
    state = dict(model=build_model(cfg, data.info).state_dict(), config=asdict(cfg), epoch=2,
                 split_sha256=data.info.options["split_sha256"])
    torch.save(state, path)
    before = path.read_bytes()
    report = evaluate_subdivisions(path, controls=True)
    assert report["split_verified"] and report["eval_copies"] == 2
    assert report["id"]["parents"] == data.splits["test"].tolist()
    assert len(report["variants"]) == 7
    for view in report["variants"].values():
        assert view["parents"] == report["id"]["parents"]
        assert view["metrics"]["euler_rf"]["agreement"] == 1
        assert view["metrics"]["model"]["id"] == report["id"]["metrics"]["model"]
    assert path.read_bytes() == before
    repeat = evaluate_subdivisions(path, variants=["v21"])
    assert repeat["variants"]["v21"]["predictions"]["model"] == report["variants"]["v21"]["predictions"]["model"]
    with pytest.raises(ValueError, match="larger target"):
        evaluate_subdivisions(path, variants=["v4"])
    torch.save(dict(state, split_sha256="different"), path)
    with pytest.raises(ValueError, match="checkpoint split"):
        evaluate_subdivisions(path)
    del state["split_sha256"]
    del state["config"]["max_vertices"]
    torch.save(state, path)
    assert not evaluate_subdivisions(path, variants=["stellar75"])["split_verified"]


def test_prepare_subdivisions_cli(cohort, tmp_path, monkeypatch):
    import runpy
    import sys

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    data = load_spec(cohort, tmp_path)
    out = tmp_path / "prepared.json"
    script = scripts / "prepare_subdivisions.py"
    cfg = scripts.parent / "configs/mantra2-balanced-homeomorphism.yaml"
    monkeypatch.setattr(sys, "argv", [str(script), str(cfg), "target_count=5", f"root={tmp_path}",
                                      "--variants", "stellar75", "barycentric", "--output", str(out)])
    for _ in range(2):
        runpy.run_path(str(script), run_name="__main__")
        report = json.loads(out.read_text())["datasets"][0]
        assert report["shared_source_counts"]["train_test"] == 2
        assert report["splits"]["train"]["class_counts"] == [3, 3]
        assert report["split_sha256"] == data.split_sha256
        for variant in ("stellar75", "barycentric"):
            assert report["variants"][variant]["parents"] == data.splits["test"].tolist()
    assert len(list((tmp_path / "processed/subdivisions").glob("*/*.pt"))) == 2
