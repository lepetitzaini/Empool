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
