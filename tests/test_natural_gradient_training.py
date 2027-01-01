"""Opt-in NG training, disjoint optimizers, fresh gradients, and checkpoint resume."""
import dataclasses
import json
from pathlib import Path

import pytest
import torch

from Lefschetz import Training
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.Model import TrainabilityCheck
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.NaturalGradient import NaturalGradientResult
from Lefschetz.Training import (Config, Stats, _check_experiment, _experiment, build_model,
                                build_optimizer, direct_step_parameters, fit, optimization_step, train_step)
from Lefschetz.data import Batch, ComplexStore, Data, DatasetInfo


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.cuda,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ]),
]


def _cfg(**overrides):
    return Config(estimator="rb", scorer_optimizer="natural", channels=4, encoder_layers=1,
                  pools=1, block_layers=1, scheduler="none", device="cpu",
                  ng_cg_iterations=3, ng_step_size=0.05, ng_score_cap=0.2).replace(**overrides)


def _batch(device="cpu", dtype=torch.float32):
    graphs = [
        simplicial_complex([[0, 1], [1, 2], [2, 0], [2, 3]])[0],
        simplicial_complex([[0, 1], [1, 2], [2, 3], [3, 0]])[0],
        simplicial_complex([[0, 1], [1, 2], [2, 0]])[0],
    ]
    cx = MuLefschetzComplex.disjoint_union(graphs).to(device)
    gen = torch.Generator(device=device).manual_seed(712)
    x = [torch.randn((cx.num_cells[0], 2), device=device, dtype=dtype, generator=gen),
         torch.randn((cx.num_cells[1], 1), device=device, dtype=dtype, generator=gen)]
    y = torch.tensor([[0.1], [2.5], [-1.4]], dtype=dtype, device=device)
    info = DatasetInfo("toy", 1, [2, 1], 1, "regression", "mse", "mae", False)
    return Batch(cx, x, y, torch.arange(3)), info


@pytest.mark.unit
def test_configuration_legacy_compatibility_and_ng_identity():
    adam = Config(estimator="rb")
    settings = dataclasses.asdict(adam)
    old = {k: v for k, v in settings.items() if k != "scorer_optimizer" and not k.startswith("ng_")}
    assert _experiment(settings) == _experiment(old)
    _check_experiment(adam, old)
    # Inactive NG options must not change an Adam experiment's identity.
    assert adam.run_name() == adam.replace(ng_step_size=0.123).run_name()
    ng = adam.replace(scorer_optimizer="natural")
    assert ng.copies == 1
    assert ng.run_name() != adam.run_name()
    assert ng.run_name() != ng.replace(ng_score_cap=1.0).run_name()
    with pytest.raises(ValueError, match="scorer_optimizer"):
        _check_experiment(ng, old)
    with pytest.raises(ValueError, match="ng_score_cap"):
        _check_experiment(ng, dataclasses.asdict(ng.replace(ng_score_cap=1.0)))
    assert ng.natural_gradient_options().fisher_dtype == torch.float64
    assert ng.replace(ng_fisher_dtype="float32").natural_gradient_options().fisher_dtype == torch.float32


@pytest.mark.unit
@pytest.mark.parametrize("changes", [
    {"estimator": "rloo"}, {"estimator": "magic"}, {"learn_scores": False},
    {"pooling": False}, {"pools": 0}, {"ng_parameter_damping": 0},
    {"ng_solver_dtype": "float16"}, {"lr": 0},
])
def test_invalid_natural_configs(changes):
    with pytest.raises(ValueError):
        _cfg(**changes)


@pytest.mark.integration
def test_partition_fresh_raw_gradients_and_direct_updates(monkeypatch):
    cfg = _cfg(pools=2, weight_decay=0.1, clip=1e-8)
    batch, info = _batch(dtype=torch.float64)
    torch.manual_seed(843)
    model = build_model(cfg, info).double()
    optimizer = build_optimizer(cfg, model)
    direct = direct_step_parameters(cfg, model)
    direct_ids = {id(p) for p in direct}
    managed = {id(p) for group in optimizer.param_groups for p in group["params"]}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert direct_ids and managed
    assert not (managed & direct_ids)
    assert managed | direct_ids == trainable
    check = TrainabilityCheck(model, optimizer, steps=20, direct_step_parameters=direct)
    # A schedule multiplier of 1/2 must scale only the initial NG step size.
    optimizer.param_groups[0]["lr"] = cfg.lr * 0.5

    expected_grads = {}
    calls = []
    snapshots = {}

    def fake_solve(replay, grads, options):
        # Both pools solve before any scorer or Adam parameter is changed.
        for name, p in model.named_parameters():
            torch.testing.assert_close(p, snapshots[name])
        torch.testing.assert_close(replay.scores(replay.parameters()), replay.observed_scores())
        for name, grad in grads.items():
            expected = expected_grads[(id(replay.scorer), name)]
            if expected is None:
                assert grad is None
            else:
                torch.testing.assert_close(grad, expected, atol=1e-10, rtol=1e-8)
        assert options.step_size == pytest.approx(cfg.ng_step_size * 0.5)
        calls.append(id(replay.scorer))
        # Deliberately nonzero direct increment, independent of Adam/clip.
        return NaturalGradientResult({name: torch.full_like(p, 0.002)
                                      for name, p in replay.parameters().items()},
                                     "accepted", 1.0, step_scale=1.0)

    monkeypatch.setattr(Training, "solve_natural_gradient", fake_solve)
    model.train()
    stats = Stats()
    for seed in (924, 925):
        snapshots = {name: p.detach().clone() for name, p in model.named_parameters()}
        # A reference backward from exactly the same main and auxiliary draws.
        model.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        train_step(model, batch, cfg, info, Stats()).backward()
        expected_grads = {(id(pool.scorer), name): None if p.grad is None else p.grad.detach().clone()
                          for pool in model.pools for name, p in pool.scorer.named_parameters()}
        # Poison every direct grad. If only Adam.zero_grad is called, the
        # stale values will leak into the next NG RHS and the test will fail.
        for p in direct:
            p.grad = torch.full_like(p, 123.0)
        torch.manual_seed(seed)
        optimization_step(model, batch, cfg, info, stats, optimizer, check=check)
        for name, p in model.named_parameters():
            if id(p) in direct_ids:
                torch.testing.assert_close(p, snapshots[name] + 0.002, atol=1e-12, rtol=0)
        assert all(id(p) not in direct_ids for p in optimizer.state)
    assert calls == [id(pool.scorer) for pool in model.pools] * 2
    assert check.count == 2
    assert stats.mean()["ng_b1_accepted"] == 1.0
    assert stats.mean()["ng_b2_accepted"] == 1.0
    assert stats.mean()["ng_step_size"] == pytest.approx(cfg.ng_step_size * 0.5)

    wrong = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    with pytest.raises(ValueError, match="excluded from Adam"):
        optimization_step(model, batch, cfg, info, Stats(), wrong)


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
def test_real_fp32_natural_training_step(device):
    cfg = _cfg(device=device)
    batch, info = _batch(device)
    torch.manual_seed(378)
    model = build_model(cfg, info).to(device)
    model.train()
    optimizer = build_optimizer(cfg, model)
    direct_ids = {id(p) for p in direct_step_parameters(cfg, model)}
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    stats = Stats()
    loss = optimization_step(model, batch, cfg, info, stats, optimizer, validate_gradients=True)
    assert bool(torch.isfinite(loss))
    log = stats.mean()
    assert log["ng_b1_accepted"] + log["ng_b1_zero_gradient"] == 1.0
    assert log["ng_b1_actual_score_change_max"] <= cfg.ng_score_cap
    assert log["ng_b1_cg_iterations"] <= cfg.ng_cg_iterations
    assert log["gradient_norm"] > 0
    assert all(id(p) not in direct_ids for p in optimizer.state)
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters()
               if p.requires_grad and id(p) not in direct_ids)
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())


@pytest.mark.integration
def test_adam_default_matches_original_update():
    cfg = _cfg(scorer_optimizer="adam", weight_decay=0.02, clip=0.25)
    batch, info = _batch(dtype=torch.float64)
    torch.manual_seed(18)
    reference = build_model(cfg, info).double()
    actual = build_model(cfg, info).double()
    actual.load_state_dict(reference.state_dict())
    opt0 = torch.optim.Adam([p for p in reference.parameters() if p.requires_grad],
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt1 = build_optimizer(cfg, actual)
    stats0, stats1 = Stats(), Stats()
    torch.manual_seed(361)
    loss0 = train_step(reference, batch, cfg, info, stats0)
    opt0.zero_grad(set_to_none=True)
    loss0.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), cfg.clip)
    opt0.step()
    torch.manual_seed(361)
    loss1 = optimization_step(actual, batch, cfg, info, stats1, opt1)
    torch.testing.assert_close(loss1, loss0.detach())
    torch.testing.assert_close(actual.state_dict(), reference.state_dict(), atol=1e-12, rtol=1e-10)
    assert stats0.mean() == stats1.mean()
    assert not direct_step_parameters(cfg, actual)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["absolute_linear", "absolute_sigmoid"])
def test_absolute_adam_projection_and_logging(mode):
    cfg = _cfg(scorer_optimizer="adam", score_mode=mode, log_scorer_gradients=True,
               lr=10., message_passing="flow", feature_pooling="full")
    batch, info = _batch()
    torch.manual_seed(378)
    model = build_model(cfg, info)
    optimizer = build_optimizer(cfg, model)
    scorer = model.pools[0].scorer
    stats = Stats()
    loss = optimization_step(model, batch, cfg, info, stats, optimizer, validate_gradients=True)
    assert torch.isfinite(loss)
    row = stats.mean()
    for role, head, bound in (("root", scorer.root[0], 2.), ("link", scorer.link[0][-1], 1.)):
        key = f"b1_k1_{role}_grad"
        assert row[key + "_missing"] == row[key + "_zero"] == 0
        assert row[key + "_l2"] == pytest.approx(head.weight.grad.norm().item())
        assert head.weight.norm().item() == pytest.approx(bound)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["coupled", "absolute_linear", "absolute_sigmoid"])
def test_natural_fit_checkpoint_resume(tmp_path, mode):
    graphs = [simplicial_complex(edges)[0] for edges in (
        [[0, 1], [1, 2], [2, 0]],
        [[0, 1], [1, 2], [2, 3]],
        [[0, 1], [1, 2]],
        [[0, 1], [1, 2], [2, 0], [2, 3]],
    )]
    store = ComplexStore.build(graphs, [[None, None] for _ in graphs],
                               torch.tensor([[0.2], [1.2], [0.5], [-0.3]]))
    info = DatasetInfo("toy", 1, [0, 0], 1, "regression", "mse", "mae", False)
    data = Data(store, {"train": torch.tensor([0, 1]), "val": torch.tensor([2]),
                        "test": torch.tensor([3])}, info, split_sha256="toy-splits")
    cfg = _cfg(epochs=2, batch_size=2, eval_batch_size=1, check_steps=0, out=str(tmp_path),
               name="full", scheduler="plateau", patience=0, seed=123, ng_cg_iterations=2,
               score_mode=mode)
    fit(cfg, data=data, log=lambda _: None)
    fit(cfg.replace(name="resumed", epochs=1), data=data, log=lambda _: None)
    fit(cfg.replace(name="resumed"), data=data, log=lambda _: None)
    full = torch.load(Path(tmp_path, "full", "last.pt"), map_location="cpu", weights_only=False)
    resumed = torch.load(Path(tmp_path, "resumed", "last.pt"), map_location="cpu", weights_only=False)
    torch.testing.assert_close(full["model"], resumed["model"], atol=1e-7, rtol=1e-6)
    assert full["optimizer"]["param_groups"] == resumed["optimizer"]["param_groups"]
    ordinary0, ordinary1 = full["optimizer"]["state"], resumed["optimizer"]["state"]
    assert ordinary0.keys() == ordinary1.keys()
    for i, state in ordinary0.items():
        assert state.keys() == ordinary1[i].keys()
        for key, value in state.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(value, ordinary1[i][key], atol=1e-7, rtol=1e-6)
            else:
                assert value == ordinary1[i][key]
    assert full["scheduler"] == resumed["scheduler"]
    assert full["state"]["epoch"] == resumed["state"]["epoch"] == 2
    assert resumed["config"]["scorer_optimizer"] == "natural"

    metrics = [json.loads(line) for line in Path(tmp_path, "resumed", "metrics.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in metrics] == [1, 2]
    assert all(row["train_ng_b1_actual_score_change_max"] <= cfg.ng_score_cap for row in metrics)
    with pytest.raises(ValueError, match="scorer_optimizer"):
        fit(cfg.replace(name="resumed", scorer_optimizer="adam"), data=data, log=lambda _: None)
