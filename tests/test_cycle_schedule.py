"""Wilson scheduling, stable choices, and compaction across disjoint graphs."""
import dataclasses
from importlib import import_module

import pytest
import torch

from Lefschetz import MatchingSampler
from Lefschetz.Datasets import DatasetInfo
from Lefschetz.Training import Config, _check_experiment, build_model

ms = import_module("Lefschetz.MatchingSampler")
pytestmark = pytest.mark.unit


def test_finished_long_path_is_frozen_when_compaction_is_skipped(monkeypatch):
    # Graph 0 is already a chain ending at 9. Graph 1 cycles for two
    # rounds. Its path-length bound alone would misclassify part of graph 0.
    nodes = torch.arange(12)
    target = torch.cat([torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 11, 10]), nodes])
    draws = iter([nodes, nodes, nodes + 12, nodes + 12])
    monkeypatch.setattr(ms._ArrowDraw, "__call__", lambda self: next(draws))
    sampler = MatchingSampler(first_check=1, check_every=1, compact_threshold=0)
    choice, rounds = sampler._sample(nodes.repeat(2), torch.zeros(24), target,
                                     (nodes >= 10).long(), torch.tensor([10, 2]), 10, None)
    assert rounds == 3
    assert choice.tolist() == list(range(10)) + [22, 23]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")])])
def test_multiple_compactions_preserve_original_option_ids(monkeypatch, device):
    # Three two-node graphs, one empty graph, ground targets and a dump option.
    # Graphs finish in order 1, 0, 3. Compact twice, removing a middle graph first.
    node = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6], device=device)
    target = torch.tensor([1, 0, 3, 2, 5, 4, 0, 6, 2, 6, 4, 6, 1], device=device)
    graph = torch.tensor([0, 0, 1, 1, 3, 3], device=device)
    draws = iter([[0, 1, 8, 9, 4, 5], [0, 1, 8, 9, 4, 5],
                  [4, 5, 2, 3], [4, 5, 2, 3], [2, 3], [2, 3]])
    # Each redraw is indexed in the *current* compact option arrays.
    def scripted(self):
        return torch.tensor(next(draws), device=device)

    monkeypatch.setattr(ms._ArrowDraw, "__call__", scripted)
    sampler = MatchingSampler(first_check=1, check_every=1, compact_threshold=0.75)
    choice, rounds = sampler._sample(node, torch.zeros(13, device=device), target,
                                     graph, torch.tensor([2, 2, 0, 2]), 2, None)
    assert rounds == 5  # the last redraw is checked on the following round
    assert choice.tolist() == [6, 7, 8, 9, 10, 11]


def test_delayed_check_and_hard_round_cap():
    nodes = torch.arange(2)
    args = (nodes, torch.zeros(2), nodes, nodes * 0, torch.tensor([2]), 2, None)
    assert MatchingSampler()._sample(*args)[1] == 4
    assert MatchingSampler(check_every=2)._sample(*args)[1] == 2
    assert MatchingSampler(max_rounds=1)._sample(*args)[1] == 1
    # An artificial two-cycle with no root choices can never terminate.
    with pytest.raises(RuntimeError, match="in 5 rounds"):
        MatchingSampler(max_rounds=5)._sample(nodes, args[1], nodes.flip(0), *args[3:])


def test_training_options_and_legacy_config():
    cfg = Config(estimator="rb")
    old = dataclasses.asdict(cfg)
    del old["first_check"], old["compact_threshold"]
    _check_experiment(cfg, old)
    custom = Config.from_file(overrides=["estimator=rb", "first_check=2", "compact_threshold=0.25"])
    assert cfg.run_name() != custom.run_name()
    info = DatasetInfo("toy", 1, [0, 0], 1, "binary", "bce", "rocauc", True)
    sampler = build_model(custom, info).pools[0].sampler
    assert (sampler.first_check, sampler.compact_threshold) == (2, 0.25)


@pytest.mark.parametrize("kwargs", [{"first_check": 0}, {"compact_threshold": -1},
                                    {"compact_threshold": 1.2}, {"check_every": 0}, {"max_rounds": 0}])
def test_invalid_schedule(kwargs):
    with pytest.raises(ValueError):
        MatchingSampler(**kwargs)
