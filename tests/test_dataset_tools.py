"""Exercise all six command paths without a network or GPU."""
import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from Lefschetz.Training import Config, fit
from Lefschetz.data import ComplexStore, Data, DatasetInfo, DatasetSpec, load_spec
from Lefschetz.data.adapters.molecular import molecule
from Lefschetz.data.audit import preprocessing_sha256, verify_data

pytestmark = pytest.mark.integration
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def invoke(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))

    def call(script, *args):
        path = SCRIPTS / (script + ".py")
        out = tmp_path / (script + ".json")
        monkeypatch.setattr(sys, "argv", [str(path), *map(str, args), "--output", str(out)])
        runpy.run_path(str(path), run_name="__main__")
        report = json.loads(out.read_text())
        return report if script == "evaluate" else report["datasets"][0]

    return call


def config(root):
    return Config(dataset="mantra-2", task="betti", features="degree", device="cpu",
                  root=str(root), out=str(root / "runs"), epochs=1, channels=8, pools=1,
                  batch_size=3, eval_batch_size=2, estimator="rb")


def test_cold_and_warm_tools(mantra_root, invoke):
    cfg = config(mantra_root)
    path = mantra_root / "fixture.yaml"
    path.write_text(yaml.safe_dump(vars(cfg)))
    with pytest.raises(FileNotFoundError, match="prepare"):
        invoke("verify_data", path)
    prepared = invoke("prepare_data", path, "verify=-1")
    assert not prepared["cache_hit"] and prepared["preprocessing_seconds"] > 0
    assert prepared["cache_bytes"] == Path(prepared["cache"]).stat().st_size
    assert prepared["feature_widths"] == [2, 2, 2]
    assert prepared["splits"]["train"]["size"] == 6
    assert prepared["splits"]["test"]["cells"]["max"] == [6, 15, 10]
    (mantra_root / "mantra/latest/2_manifolds.json.gz").unlink()
    verified = invoke("verify_data", path)
    assert verified["verification"]["verified"] == 10
    assert verified["verification"]["peak_input_batch_bytes"] > 0
    warm = invoke("dataset_stats", path)
    assert warm["cache_hit"] and warm["preprocessing_seconds"] is None
    assert warm["split_sha256"] == prepared["split_sha256"]
    assert warm["preprocessing_sha256"] == prepared["preprocessing_sha256"]
    smoke = invoke("dataset_smoke", path)["smoke"]
    assert smoke["train_size"] == 3 and smoke["gradient_norm"] > 0
    assert smoke["peak_train_cuda_bytes"] is None
    assert not (mantra_root / "runs").exists()


def test_independent_fingerprints(mantra_root):
    spec = config(mantra_root).dataset_spec()
    a = load_spec(spec, mantra_root)
    b = load_spec(replace(spec, split_seed=12), mantra_root)
    c = load_spec(replace(spec, features="none"), mantra_root)
    assert a.split_sha256 != b.split_sha256 and a.split_sha256 == c.split_sha256
    assert preprocessing_sha256(a) == preprocessing_sha256(b) != preprocessing_sha256(c)
    a.store.x[0][0, 0] += 1
    assert preprocessing_sha256(a) != preprocessing_sha256(b)


@pytest.mark.parametrize("fault", ["boundary", "offset", "target", "input", "leak", "sd"])
def test_verification_detects_corruption(mantra_root, fault):
    data = load_spec(DatasetSpec("mantra-2", task="name", min_class=1, features="degree",
                                 subdivide_test=True), mantra_root)
    assert verify_data(data, 3)["verified"] == 12
    store = data.store
    if fault == "boundary":
        store.mu_plus[1][0] += 1
    elif fault == "offset":
        store.inc_ptr[2][-1] -= 1
    elif fault == "target":
        store.y[0] = 500
    elif fault == "input":
        store.x[0][0, 0] = torch.nan
    elif fault == "leak":
        data.splits["val"][0] = data.splits["train"][0]
    else:
        store.y[data.splits["test_sd"]] += 1
    with pytest.raises(ValueError):
        verify_data(data, 3)


def test_molecular_categories_and_missing_labels():
    cx, x = molecule(2, torch.tensor([[0, 1], [1, 0]]), torch.tensor([1, 2]), torch.ones(2).long(), 6)
    store = ComplexStore.build([cx] * 3, [x] * 3, torch.tensor([[0., 1.], [1., torch.nan], [1., 0.]]))
    info = DatasetInfo("peptides-func", 2, [[3], [2], [4]], 2, "multilabel", "bce", "ap", True)
    data = Data(store, dict(train=torch.tensor([0]), val=torch.tensor([1]), test=torch.tensor([2])), info)
    assert verify_data(data, 1)["verified"] == 3
    preprocessing_sha256(data)  # empty, but present, ring feature tensor
    store.x[0][0] = 3
    with pytest.raises(ValueError, match="categorical"):
        verify_data(data, 1)


def test_evaluation_fingerprints_resume_and_legacy(mantra_root, invoke):
    cfg = config(mantra_root)
    summary = fit(cfg)
    path = Path(summary["run_dir"]) / "best.pt"
    before = path.read_bytes()
    result = invoke("evaluate", path)
    assert result["results"]["metric"] == summary["best_val"]
    assert result["split"] == "val" and not result["unverified_fingerprints"]
    assert result["preprocessing_sha256"] == summary["preprocessing_sha256"]
    assert path.read_bytes() == before
    saved = torch.load(path, weights_only=True)
    for key in ("split_sha256", "preprocessing_sha256"):
        torch.save({**saved, key: "changed"}, path)
        with pytest.raises(ValueError, match=key):
            invoke("evaluate", path)
    del saved["preprocessing_sha256"]
    torch.save(saved, path)
    legacy = invoke("evaluate", path, "--split", "test", "--eval-mode", "sample", "--eval-copies", 2)
    assert legacy["unverified_fingerprints"] == ["preprocessing_sha256"]
    assert legacy["results"]["copies"] == 2
    data = load_spec(cfg.dataset_spec(), mantra_root)
    data.store.x[0][0, 0] += 1
    with pytest.raises(ValueError, match="preprocessing"):
        fit(cfg.replace(epochs=2), data)
