"""Offline data conversion, real optimizer steps, and independent CLI processes on resume."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from traceback import extract_tb

import pytest
import torch
import yaml

from Lefschetz.Datasets import load, loader
from Lefschetz.Homology import homology_z, unbatch
from Lefschetz.Model import TrainabilityCheck
from Lefschetz.RLOO import rloo_loss
from Lefschetz.Training import Config, Stats, build_model, fit, per_graph_loss, train_step

CLI = Path(__file__).resolve().parents[1] / "scripts" / "train.py"


@pytest.fixture
def training_case(mantra_root):
    data = load("mantra-2", str(mantra_root), task="betti", features="degree", verify=-1)
    cfg = Config(dataset="mantra-2", root=str(mantra_root), task="betti", features="degree",
                 device="cpu", out=str(mantra_root / "runs"), channels=8, encoder_layers=1,
                 pools=1, block_layers=1, copies=3, batch_size=3, epochs=2, scheduler="cosine",
                 check_steps=10, seed=47)
    return cfg, data


@pytest.mark.integration
def test_dataset_cache_splits_duplicate_ids_and_subdivision(mantra_root):
    options = dict(task="orientability", features="degree", subdivide_test=True, verify=-1)
    data = load("mantra-2", str(mantra_root), **options)
    assert sorted(torch.cat([data.splits[s] for s in ("train", "val", "test")]).tolist()) == list(range(10))
    assert set(data.splits["test_sd"].tolist()).isdisjoint(range(10))
    original = data.store.batch(data.splits["test"])
    divided = data.store.batch(data.splits["test_sd"])
    torch.testing.assert_close(original.y, divided.y)
    for a, b in zip(unbatch(original.complex), unbatch(divided.complex)):
        assert b.num_cells[2] == 6 * a.num_cells[2]
        assert homology_z(b) == homology_z(a)
    # Removing the raw fixture makes the second call prove that its cache is sufficient.
    (mantra_root / "mantra/latest/2_manifolds.json.gz").unlink()
    restored = load("mantra-2", str(mantra_root), **options)
    ids = [5, 0, 5]
    batch = restored.store.batch(ids)
    assert batch.ids.tolist() == ids and batch.y.flatten().tolist() == [0, 1, 0]
    torch.testing.assert_close(batch.x, data.store.batch(ids).x)
    batches = list(loader(restored, "val", 1))
    assert [b.ids.item() for b in batches] == data.splits["val"].tolist()


@pytest.mark.integration
@pytest.mark.parametrize("settings", [
    {"estimator": "rloo"}, {"estimator": "magic", "copies": 1}, {"pools": 0}, {"learn_scores": False},
], ids=["rloo", "magic", "no-pool", "frozen"])
def test_optimizer_step_updates_registered_parameters(training_case, settings):
    cfg, data = training_case
    cfg = cfg.replace(**settings)
    torch.manual_seed(720)
    model = build_model(cfg, data.info)
    batch = data.store.batch([0, 5, 2])
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    guard = TrainabilityCheck(model, opt, steps=2)
    before = [p.detach().clone() for p in model.head.parameters()]
    loss = train_step(model, batch, cfg, data.info, Stats())
    assert torch.isfinite(loss)
    loss.backward()
    if model.pools:
        grads = [p.grad for p in model.pools[0].scorer.parameters() if p.grad is not None]
        if cfg.learn_scores:
            assert any(g.count_nonzero() for g in grads)
        else:
            assert not grads
    guard.before_step()
    opt.step()
    guard.after_step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.head.parameters()))


@pytest.mark.e2e
def test_cli_resume_reproduces_uninterrupted_training(training_case, tmp_path):
    cfg, data = training_case
    cfg = cfg.replace(dropout=0.15)
    reference = fit(cfg.replace(name="continuous"), data, log=lambda _: None)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(vars(cfg)), encoding="utf-8")

    def invoke(*overrides):
        # The application and its checkpoint start in a fresh Python process for each leg.
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        process = subprocess.run([sys.executable, str(CLI), str(config_path), "name=resumed", *overrides],
                                 cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90)
        assert process.returncode == 0, process.stdout + process.stderr

    resumed = Path(cfg.out) / "resumed"
    invoke("time_limit=1.0e-12")
    assert torch.load(resumed / "last.pt", weights_only=False)["state"]["epoch"] == 1
    invoke()
    continuous = Path(reference["run_dir"])
    expected = torch.load(continuous / "last.pt", weights_only=False)
    actual = torch.load(resumed / "last.pt", weights_only=False)
    for key in ("model", "optimizer", "scheduler"):
        assert actual[key] is not None
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["state"] == expected["state"]
    summary = json.loads((resumed / "summary.json").read_text())
    assert summary["done"] and summary["epochs"] == 2 and math.isfinite(summary["best_val"])
    best = torch.load(resumed / "best.pt", weights_only=False)
    assert best["epoch"] == summary["best_epoch"] == reference["best_epoch"]
    rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2]
    assert all(math.isfinite(r["train_loss"]) and math.isfinite(r["test_metric"]) for r in rows)


class KnownTrainingDefect(AssertionError):
    """Only the reproduced discrepancy is eligible for an expected failure."""


@pytest.mark.integration
@pytest.mark.xfail(raises=KnownTrainingDefect, reason="T3 trainer omits the score-function term")
def test_value_gate_trainer_includes_both_gradient_terms(training_case):
    cfg, data = training_case
    cfg = cfg.replace(estimator="value")
    torch.manual_seed(700)
    model = build_model(cfg, data.info).train()
    batch = data.store.batch([0, 5, 2])
    params = list(model.pools[0].scorer.parameters())

    def gradient(loss, retain=False):
        grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grads)])

    torch.manual_seed(441)
    actual = gradient(train_step(model, batch, cfg, data.info, Stats()))
    torch.manual_seed(441)
    out = model(batch.complex, batch.x, copies=cfg.copies)
    losses = per_graph_loss(out.prediction, batch.y.repeat(cfg.copies, 1), data.info.loss)
    pathwise = gradient(losses.mean(), retain=True)
    correct = gradient(rloo_loss(losses, out.samples, cfg.copies).surrogate)
    assert not torch.allclose(pathwise, correct)  # the fixture must distinguish the two estimators
    if torch.allclose(actual, pathwise):
        raise KnownTrainingDefect("the trainer returned only the pathwise scorer gradient")
    torch.testing.assert_close(actual, correct)


@pytest.mark.integration
@pytest.mark.xfail(raises=KnownTrainingDefect, reason="frozen-score ratio penalty lacks root statistics")
def test_frozen_ratio_penalty_has_its_expected_root_counts(training_case):
    cfg, data = training_case
    cfg = cfg.replace(learn_scores=False, ratio_weight=1.0, ratio_target=0.0)
    torch.manual_seed(814)
    model = build_model(cfg, data.info)
    stats = Stats()
    try:
        loss = train_step(model, data.store.batch([0, 5]), cfg, data.info, stats)
    except AttributeError as exc:
        if exc.name == "to" and exc.obj is None and extract_tb(exc.__traceback__)[-1].name == "regularised":
            raise KnownTrainingDefect("expected_roots missing on the frozen draw") from exc
        raise
    assert torch.isfinite(loss) and stats.mean()["objective"] > stats.mean()["loss"]


@pytest.mark.integration
@pytest.mark.xfail(raises=KnownTrainingDefect, reason="incompatible ablations can resume the same checkpoint")
def test_default_resume_protects_other_ablations(training_case):
    cfg, data = training_case
    cfg = cfg.replace(epochs=1)
    first = fit(cfg, data, log=lambda _: None)
    try:
        changed = fit(cfg.replace(estimator="magic", copies=1), data, log=lambda _: None)
    except ValueError as exc:
        # A configuration mismatch may also be detected by a resume guard.
        if any(word in str(exc).lower() for word in ("config", "incompatible", "estimator")):
            return
        raise
    if first["run_dir"] == changed["run_dir"]:
        raise KnownTrainingDefect("two different estimators reused the same run directory")
