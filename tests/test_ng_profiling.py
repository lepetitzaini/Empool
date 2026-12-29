"""Opt-in timings must not change the NG update, and pilot plans must be reproducible."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from Lefschetz.Fisher import FisherMetric
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MatchingSampler import _Blocks
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.NGProfiling import StageProfiler, distribution, timed
from Lefschetz.NaturalGradient import NaturalGradientOptions, solve_natural_gradient
from Lefschetz.Training import Config, Stats, build_model, build_optimizer, optimization_step
from Lefschetz.data import Batch, DatasetInfo


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.cuda,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
]


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_stage_profiler_names_and_inclusive_regions(device):
    profiler = StageProfiler(device)
    scope = profiler.scoped("ng.b1")
    with profiler.region("train.total"):
        for _ in range(2):
            with scope.region("cg.jvp"):
                torch.ones(10, device=device).sum()
            scope.observe("score_coordinates", 10)
    with timed(None, "disabled"):
        pass
    report = profiler.report()
    assert set(report["regions"]) == {"train.total", "ng.b1.cg.jvp"}
    assert report["regions"]["ng.b1.cg.jvp"]["host_ms"]["count"] == 2
    assert report["regions"]["train.total"]["host_ms"]["count"] == 1
    assert report["observations"]["ng.b1.score_coordinates"]["mean"] == 10
    for region in report["regions"].values():
        assert region["host_ms"]["max"] >= 0
        if device == "cuda":
            assert region["cuda_elapsed_ms"]["max"] >= 0
        else:
            assert region["cuda_elapsed_ms"] is None
    assert distribution([1, 2, 3, 4])["p50"] == 2.5
    assert distribution([1, 2, 3, 4])["p95"] == 4
    assert distribution([]) == {"count": 0}


class _Replay:
    """Small nonzero-gradient conditional law, guarantees a Fisher build and CG step."""

    def __init__(self, device):
        self.p = torch.tensor([0.2], dtype=torch.float64, device=device)
        self.size = 2
        self.num_graphs = 1

    def parameters(self):
        return {"p": self.p}

    def scores(self, params):
        return torch.cat((params["p"], -params["p"]))

    def observed_scores(self):
        return self.scores(self.parameters())

    def split(self, vector):
        return (vector,)

    def fisher_metrics(self, **options):
        count = torch.ones(1, dtype=torch.long, device=self.p.device)
        e = torch.zeros_like(count)
        blocks = _Blocks.for_links(count, count.cpu(), e, e, e, False)
        a = self.observed_scores()
        return (FisherMetric.from_blocks(blocks, a[:1], a[1:], e, e, e.bool(), **options),)


@pytest.mark.unit
@pytest.mark.parametrize("device", DEVICES)
def test_instrumented_solver_matches_unprofiled(device):
    replay = _Replay(device)
    gradient = {"p": -torch.ones_like(replay.p)}
    options = NaturalGradientOptions(cg_iterations=3, score_cap=0.1)
    ordinary = solve_natural_gradient(replay, gradient, options)
    profiler = StageProfiler(device)
    measured = solve_natural_gradient(replay, gradient, options, profiler=profiler)
    assert ordinary.accepted and measured.accepted
    torch.testing.assert_close(ordinary.delta, measured.delta)
    assert ordinary.actual_score_change == pytest.approx(measured.actual_score_change)
    report = profiler.report()
    expected = {"vjp_setup", "fisher_build", "cg", "cg.jvp", "cg.fisher_action",
                "cg.vjp", "guard.linearized", "guard.trial"}
    assert expected <= set(report["regions"])
    assert report["regions"]["cg.jvp"]["host_ms"]["count"] >= 1
    assert report["observations"]["score_coordinates"]["mean"] == 2
    assert report["observations"]["fisher_storage_bytes"]["mean"] > 0


@pytest.mark.integration
def test_profiled_training_keeps_the_update_and_stats():
    cx = MuLefschetzComplex.disjoint_union([
        simplicial_complex([[0, 1], [1, 2], [2, 0]])[0],
        simplicial_complex([[0, 1], [1, 2]])[0],
    ])
    batch = Batch(cx, [None, None], torch.tensor([[0.5], [1.5]]), torch.arange(2))
    info = DatasetInfo("toy", 1, [0, 0], 1, "regression", "mse", "mae", False)
    cfg = Config(estimator="rb", scorer_optimizer="natural", channels=3, pools=1,
                 encoder_layers=1, block_layers=1, ng_cg_iterations=2, device="cpu")
    torch.manual_seed(100)
    reference = build_model(cfg, info)
    actual = build_model(cfg, info)
    actual.load_state_dict(reference.state_dict())
    opt0, opt1 = build_optimizer(cfg, reference), build_optimizer(cfg, actual)
    stats0, stats1 = Stats(), Stats()
    torch.manual_seed(103)
    optimization_step(reference, batch, cfg, info, stats0, opt0)
    rng = torch.get_rng_state()
    profiler = StageProfiler("cpu")
    torch.manual_seed(103)
    optimization_step(actual, batch, cfg, info, stats1, opt1, profiler=profiler)
    torch.testing.assert_close(reference.state_dict(), actual.state_dict())
    torch.testing.assert_close(rng, torch.get_rng_state())
    assert stats0.mean() == stats1.mean()
    assert {"train.total", "train.forward", "train.backward", "train.ng", "ng.b1.total",
            "train.adam", "train.direct_add"} <= set(profiler.report()["regions"])


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_pilot_plan_and_status_without_training(tmp_path):
    pilot = _script("zinc_ng_pilot")
    config = tmp_path / "zinc.yaml"
    config.write_text("dataset: zinc\nestimator: rloo\nchannels: 8\n", encoding="utf-8")
    root = tmp_path / "pilot"
    plan = pilot.make_plan(root, config, ["gap=3", "min_margin=-4"], pilot.DEFAULT_ARMS, [0, 1], 30)
    assert len(plan["cases"]) == 8
    for case in plan["cases"]:
        cfg = case["config"]
        assert cfg["estimator"] == "rb" and cfg["copies"] == 1
        assert cfg["gap"] == 3 and cfg["min_margin"] == -4
        assert cfg["epochs"] == 30 and cfg["name"] == case["name"]
        assert cfg["scorer_optimizer"] == ("adam" if case["arm"] == "adam" else "natural")
        if case["arm"] == "ng-small":
            assert cfg["ng_step_size"] == 0.05
    assert pilot.make_plan(root, config, ["gap=3", "min_margin=-4"], pilot.DEFAULT_ARMS, [0, 1], 30) == plan
    with pytest.raises(ValueError, match="different plan"):
        pilot.make_plan(root, config, ["gap=3", "min_margin=-4"], pilot.DEFAULT_ARMS, [0, 1], 31)

    folder = root / "runs" / "ng-full-s0"
    folder.mkdir(parents=True)
    rows = [{"epoch": 1, "train_time": 12, "val_metric": 0.4, "train_ng_b1_actual_score_change_max": 1.9},
            {"epoch": 2, "train_time": 10, "val_metric": 0.3, "train_ng_b1_actual_score_change_max": 1.2}]
    (folder / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + '\n{"epoch":', encoding="utf-8")
    results = pilot.collect(root, plan)
    recorded = next(r for r in results if r["name"] == "ng-full-s0")
    assert recorded["status"] == "partial"
    assert recorded["best_val_mae"] == 0.3 and recorded["best_epoch"] == 2
    assert recorded["mean_epoch_seconds"] == 11
    assert recorded["train_ng_b1_actual_score_change_max"] == 1.9
    assert (root / "results.csv").is_file()


@pytest.mark.unit
def test_diagnostic_marginal_and_margin_summary():
    diag = _script("diagnose_ng")
    p = diag._summarize([torch.tensor([0.0, 0.5, 1.0])], probabilities=True)
    assert p["count"] == 3
    assert p["p50"] == 0.5
    assert p["fraction_le_0p01"] == pytest.approx(1 / 3)
    assert p["fraction_ge_0p99"] == pytest.approx(1 / 3)
    m = diag._summarize([torch.tensor([-10.0, 2.0])], margins=True)
    assert m["fraction_lt_minus5"] == 0.5
    assert diag._summarize([]) == {"count": 0}
