"""Offline data conversion, real optimizer steps, and independent CLI processes on resume."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from filelock import FileLock, Timeout

from Lefschetz.Datasets import Batch, DatasetInfo, load, loader
from Lefschetz.Homology import homology_z, unbatch
from Lefschetz.Lifting import graph_complex
from Lefschetz.Model import TrainabilityCheck
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.Training import Config, Stats, build_model, evaluate, fit, per_graph_loss, regularised, train_step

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
    {"score_mode": "independent"},
    {"estimator": "rb", "min_margin": -2., "pools": 2, "feature_pooling": "full", "message_passing": "flow"},
], ids=["rloo", "magic", "encoder-only", "frozen", "independent", "bounded-rb"])
def test_optimizer_step_updates_registered_parameters(training_case, settings):
    cfg, data = training_case
    cfg = cfg.replace(**settings)
    torch.manual_seed(720)
    model = build_model(cfg, data.info)
    if cfg.min_margin is not None:
        assert len(model.pools) == 2
        assert all(p.scorer.min_margin == cfg.min_margin and p.sampler.preserve_margin for p in model.pools)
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


@pytest.mark.integration
@pytest.mark.parametrize("pools,entropy,ratio", [(1, 0.0, 0.0), (2, 0.1, 0.3)])
def test_value_gate_trainer_includes_both_gradient_terms(training_case, pools, entropy, ratio):
    cfg, data = training_case
    cfg = cfg.replace(estimator="value", pools=pools, entropy_weight=entropy, ratio_weight=ratio)
    torch.manual_seed(700)
    model = build_model(cfg, data.info).train()
    batch = data.store.batch([0, 5, 2])
    params = [p for layer in model.pools for p in layer.scorer.parameters()]

    def gradient(loss, retain=False):
        grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grads)])

    torch.manual_seed(441)
    stats = Stats()
    actual = gradient(train_step(model, batch, cfg, data.info, stats))
    torch.manual_seed(441)
    out = model(batch.complex, batch.x, copies=cfg.copies)
    losses = per_graph_loss(out.prediction, batch.y.repeat(cfg.copies, 1), data.info.loss)
    cost = regularised(losses, out.samples, cfg).reshape(cfg.copies, len(batch))
    pathwise = gradient(cost.mean(), retain=True)
    # Each copy uses its own graph's other draws as its baseline.
    values = cost.detach()
    baseline = (values.sum(0) - values) / (cfg.copies - 1)
    log_prob = torch.stack([s.log_prob for s in out.samples]).sum(0).reshape_as(cost)
    correct = gradient((cost + (values - baseline) * log_prob).mean())
    assert not torch.allclose(pathwise, correct)  # the fixture must distinguish the two estimators
    assert stats.mean()["objective"] == pytest.approx(cost.mean().item())
    torch.testing.assert_close(actual, correct)


@pytest.mark.integration
@pytest.mark.parametrize("estimator", ["rloo", "value"])
def test_learned_score_function_needs_two_copies(training_case, estimator):
    cfg, data = training_case
    cfg = cfg.replace(estimator=estimator, copies=1)
    with pytest.raises(ValueError, match="copies = 1 is too small"):
        train_step(build_model(cfg, data.info), data.store.batch([0, 5]), cfg, data.info, Stats())


@pytest.mark.integration
def test_magic_trainer_uses_one_draw_and_only_the_gate_gradient(training_case):
    cfg, data = training_case
    cfg = cfg.replace(estimator="magic", copies=8, eval_copies=4)
    torch.manual_seed(711)
    model = build_model(cfg, data.info)
    batch = data.store.batch([0, 5, 2])
    params = list(model.pools[0].scorer.parameters())
    stats = Stats()
    torch.manual_seed(61)
    surrogate = train_step(model, batch, cfg, data.info, stats)
    torch.manual_seed(61)
    single = model(batch.complex, batch.x, copies=1)
    reference = per_graph_loss(single.prediction, batch.y, data.info.loss).mean()
    assert stats.mean()["copies"] == 1
    torch.testing.assert_close(surrogate, reference)
    torch.testing.assert_close(torch.autograd.grad(surrogate, params), torch.autograd.grad(reference, params))
    with torch.no_grad():
        out = model.eval()(batch.complex, batch.x, copies=cfg.eval_copies, mode="sample")
    assert len(out.prediction) == cfg.eval_copies * len(batch)


@pytest.mark.integration
@pytest.mark.parametrize("entropy,ratio", [(0.0, 0.0), (0.0, 0.7), (0.3, 0.0), (0.3, 0.7)])
def test_frozen_forest_regularizers_against_exact_forests(entropy, ratio):
    # The single edge has three equally likely forests with 2, 1 and 1 roots.
    # The isolated vertex has one forest and one root.
    cx = MuLefschetzComplex.disjoint_union([graph_complex(2, [(0, 1)]), graph_complex(1, [])])
    info = DatasetInfo("edge and point", 1, [0, 0], 1, "regression", "mse", "mae", False)
    batch = Batch(cx, [None, None], torch.tensor([[1.], [-1.]]), torch.arange(2))
    cfg = Config(channels=8, pools=1, learn_scores=False, entropy_weight=entropy,
                 ratio_weight=ratio, ratio_target=0.25)
    torch.manual_seed(814)
    model = build_model(cfg, info)
    stats = Stats()
    samples = []
    with model.register_forward_hook(lambda module, args, output: samples.extend(output.samples)):
        loss = train_step(model, batch, cfg, info, stats)
    sample, = samples
    assert (sample.log_prob is not None) == bool(entropy or ratio)
    mean_ratio = ((2 / 3 - cfg.ratio_target) ** 2 + (1 - cfg.ratio_target) ** 2) / 2
    expected = stats.mean()["loss"] - entropy * math.log(3) / 2 + ratio * mean_ratio
    assert loss.item() == pytest.approx(expected, rel=1e-5, abs=1e-6)
    assert stats.mean()["objective"] == pytest.approx(expected, rel=1e-5, abs=1e-6)
    loss.backward()
    assert all(p.grad is None for p in model.pools[0].scorer.parameters())


@pytest.mark.integration
def test_default_resume_protects_other_ablations(training_case):
    cfg, data = training_case
    cfg = cfg.replace(epochs=1)
    first = fit(cfg, data)
    changed = fit(cfg.replace(estimator="magic", copies=1), data)
    assert first["run_dir"] != changed["run_dir"]
    for summary in (first, changed):
        checkpoint = torch.load(Path(summary["run_dir"], "last.pt"), weights_only=False)
        assert checkpoint["config"]["estimator"] == summary["config"]["estimator"]


@pytest.mark.unit
def test_run_id_distinguishes_experiments_and_allows_operational_changes():
    cfg = Config()
    controls = [cfg.replace(**change) for change in (
        {"pooling": False}, {"score_mode": "independent"}, {"learn_scores": False},
        {"estimator": "magic"}, {"eval_mode": "sample"}, {"split_seed": 2}, {"lr": 0.02},
    )]
    names = {run.run_name() for run in [cfg, *controls]}
    assert len(names) == len(controls) + 1
    assert cfg.run_name() == cfg.replace(epochs=1200, time_limit=1, device="cpu", out="new").run_name()


@pytest.mark.integration
def test_concurrent_fit_cannot_share_a_run_directory(training_case):
    cfg, data = training_case
    run = Path(cfg.out, cfg.run_name())
    run.mkdir(parents=True)
    with FileLock(run / ".run.lock"), pytest.raises(Timeout):
        fit(cfg, data)
    assert not (run / "last.pt").exists()


@pytest.mark.integration
@pytest.mark.parametrize("legacy", [False, True])
def test_named_resume_checks_config_before_writing_and_allows_more_epochs(training_case, legacy):
    cfg, data = training_case
    cfg = cfg.replace(name="existing-run", epochs=1)
    run = Path(fit(cfg, data)["run_dir"])
    old_model = torch.load(run / "last.pt", weights_only=False)["model"]
    if legacy:
        saved = torch.load(run / "last.pt", weights_only=False)
        del saved["config"]
        torch.save(saved, run / "last.pt")
        fields = json.loads((run / "config.json").read_text())
        for field in ("pooling", "score_mode"):
            del fields[field]
        (run / "config.json").write_text(json.dumps(fields))
    else:
        (run / "config.json").unlink()  # checkpoint itself must be sufficient
    files = {p: p.read_bytes() for p in run.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="incompatible.*learn_scores"):
        fit(cfg.replace(learn_scores=False), data)
    assert all(p.read_bytes() == content for p, content in files.items())
    if legacy:
        missing = run / "config.json"
        missing.rename(run / "original.json")
        with pytest.raises(ValueError, match="legacy checkpoint needs"):
            fit(cfg, data)
        (run / "original.json").rename(missing)
    assert fit(cfg.replace(epochs=2, check_steps=0), data)["epochs"] == 2
    rows = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1, 2]
    assert rows[1]["lr"] == pytest.approx(cfg.lr / 2)
    new_model = torch.load(run / "last.pt", weights_only=False)["model"]
    assert any(not torch.equal(value, new_model[k]) for k, value in old_model.items())


@pytest.mark.unit
def test_rank_retention_uses_cell_totals_across_draws_and_batches():
    stats = Stats()
    stats.add_retention([5, 1, 0], [[6, 0, 0], [3, 0, 0]], copies=2)
    stats.add_retention([2, 0, 0], [[4, 0, 0], [3, 0, 0]], copies=2)
    assert stats.mean() == pytest.approx({
        "kept1_0": 10/14, "step_kept1_0": 10/14, "kept2_0": 6/14, "step_kept2_0": 6/10,
        "kept1_1": 0, "step_kept1_1": 0, "kept2_1": 0,
    })


@pytest.mark.integration
@pytest.mark.parametrize("jk", ["cat", "last"])
def test_no_pooling_runs_every_block_on_original_complex(training_case, jk):
    cfg, data = training_case
    cfg = cfg.replace(jk=jk, pools=2)
    baseline = build_model(cfg.replace(pooling=False), data.info).eval()
    pooled = build_model(cfg, data.info)
    assert not baseline.pools and len(pooled.pools) == 2
    def shapes(model):
        return {k: v.shape for k, v in model.named_parameters() if not k.startswith("pools.")}
    assert shapes(baseline) == shapes(pooled)
    batch = data.store.batch([0, 5])
    visited = []
    for block in baseline.blocks:
        block.register_forward_pre_hook(lambda _, args: visited.append(args[0]))
    out = baseline(batch.complex, batch.x)
    assert visited == [batch.complex, batch.complex]
    assert out.samples == [] and out.sizes == [list(batch.complex.num_cells)] * 2
    summary = fit(cfg.replace(pooling=False, epochs=1), data)
    assert summary["message_passing_layers"] == 3
    assert summary["readout_stages"] == (3 if jk == "cat" else 1)
    assert summary["val_step_kept2_0"] == summary["test_kept2_2"] == 1


@pytest.mark.integration
def test_sampled_retention_and_map_on_tied_forest_scores():
    cx = graph_complex(20, [(i, i + 1) for i in range(19)])
    info = DatasetInfo("path", 1, [0, 0], 1, "regression", "mse", "mae", False)
    batch = Batch(cx, [None, None], torch.zeros(1, 1), torch.tensor([0]))
    cfg = Config(channels=4, pools=1, eval_mode="sample", eval_copies=12, seed=33)
    model = build_model(cfg, info)
    def run(settings):
        return evaluate(model, [batch], settings, info, torch.device("cpu"))
    learned = run(cfg)
    model.pools[0].scorer.requires_grad_(False)
    model.pools[0].learn_scores = False
    torch.rand(5)  # unrelated draws must not change the evaluation sample
    frozen = run(cfg.replace(learn_scores=False))
    assert learned == frozen and frozen["copies"] == 12
    assert 0 < frozen["step_kept1_0"] == frozen["kept1_0"] < 1
    assert run(cfg.replace(eval_mode="map"))["kept1_0"] == 1


@pytest.mark.e2e
def test_paired_forest_cli_trains_both_arms(training_case, tmp_path):
    cfg, _ = training_case
    cfg = cfg.replace(name="pair", epochs=1, eval_copies=3, eval_mode="map")
    path = tmp_path / "paired.yaml"
    path.write_text(yaml.safe_dump(vars(cfg)))
    subprocess.run([sys.executable, str(CLI), "--compare-forests", str(path)],
                   cwd=tmp_path, check=True, timeout=90)
    for label, learned in (("learned", True), ("frozen", False)):
        run = Path(cfg.out, "pair-" + label)
        summary = json.loads((run / "summary.json").read_text())
        assert summary["config"]["learn_scores"] is learned
        assert summary["config"]["eval_mode"] == "sample"
        assert summary["val_copies"] == summary["test_copies"] == 3
        assert 0 < summary["test_kept1_0"] <= 1


@pytest.mark.integration
def test_kappa_rule_resumes_legacy_eps_checkpoint(training_case):
    cfg, data = training_case
    cfg = cfg.replace(rule="kappa", epochs=1)
    legacy = Config.from_file(overrides=["rule=eps"])
    assert legacy.rule == "kappa"
    assert legacy.run_name() == Config(rule="kappa").run_name()
    assert legacy.run_name() != Config(rule="mu").run_name()
    run = Path(fit(cfg, data, log=lambda _: None)["run_dir"])
    # Use the original rule spelling in both independent compatibility checks.
    config_path = run / "config.json"
    old = json.loads(config_path.read_text())
    old["rule"] = "eps"
    config_path.write_text(json.dumps(old))
    checkpoint = torch.load(run / "last.pt", weights_only=False)
    checkpoint["config"]["rule"] = "eps"
    torch.save(checkpoint, run / "last.pt")
    messages = []
    result = fit(cfg.replace(epochs=2), data, log=messages.append)
    assert Path(result["run_dir"]) == run
    assert any("resumed" in line and "epoch 1" in line for line in messages)
    with pytest.raises(ValueError, match="incompatible.*rule"):
        fit(cfg.replace(name=run.name, rule="mu"), data)


@pytest.mark.integration
@pytest.mark.parametrize("estimator", ["rb", "mc"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")])])
def test_one_sample_training_and_eval(training_case, estimator, device, monkeypatch):
    from Lefschetz.MatchingSampler import MatchingSampler, _Blocks

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected auxiliary draw or dense solve")

    monkeypatch.setattr(_Blocks, "for_links", forbidden)
    monkeypatch.setattr(MatchingSampler, "_chain_rule", forbidden)
    torch.manual_seed(17)
    cfg, data = training_case
    cfg = cfg.replace(estimator=estimator, pools=2, device=device)
    batch = next(iter(loader(data, "train", 3))).to(device)
    model = build_model(cfg, data.info).to(device).train()
    assert cfg.copies == model.training_copies(4) == 1
    seen = []
    for pool in model.pools:
        pool.register_forward_hook(lambda module, inputs, outputs: seen.append(outputs[2]))
    stats = Stats()
    value = train_step(model, batch, cfg, data.info, stats)
    value.backward()
    assert stats.mean()["copies"] == 1 and len(seen) == 2
    assert all(s.score_delta.shape == (3,) and s.log_prob is None for s in seen)
    gradients = [p.grad for p in model.pools[0].scorer.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)

    monkeypatch.setattr(MatchingSampler, "_paired_draw", forbidden)
    model.eval()
    with torch.no_grad():
        out = model(batch.complex, batch.x, mode="sample", copies=2)
    assert out.prediction.size(0) == 6 and all(s.score_delta is None for s in out.samples)
