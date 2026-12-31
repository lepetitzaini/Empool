"""Linux process and status tests without importing torch or requiring Slurm."""
import csv
from pathlib import Path
import runpy
import sys

import pytest

from empool_benchmarks import graph_budget as budget

pytestmark = pytest.mark.integration
CLI = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/graph_benchmark.py"))


def launch(folder, code, limit=10):
    return budget.supervise(folder, limit, [sys.executable, "-c", code])


def test_pause_resume_and_terminal_cases(tmp_path):
    pause = "import signal,os,time; os.kill(os.getppid(), signal.SIGUSR1); time.sleep(5)"
    assert launch(tmp_path, pause) == "paused"
    first = budget._read(tmp_path / "budget.json")["seconds"]
    assert first > 0
    summary = tmp_path / "summary.json"
    assert launch(tmp_path, f"open({str(summary)!r}, 'w').write('{{}}')") == "done"
    state = budget._read(tmp_path / "budget.json")
    assert state["seconds"] > first and len(state["attempts"]) == 2
    assert launch(tmp_path, "raise AssertionError") == "done"
    assert budget._read(tmp_path / "budget.json") == state


def test_enforce_remaining_time_during_blocking_preprocessing(tmp_path):
    budget._save(tmp_path / "budget.json",
                 dict(status="paused", limit=10, seconds=9.8, attempts=[], phase_seconds={}))
    assert launch(tmp_path, "import time; time.sleep(5)") == "TIME"
    assert budget._read(tmp_path / "budget.json")["seconds"] >= 10
    assert launch(tmp_path, "raise AssertionError") == "TIME"


@pytest.mark.parametrize("result,expected", [("TIMEOUT", "paused"), ("OUT_OF_MEMORY", "OOM (CPU)")])
def test_reconcile_hard_kill(tmp_path, monkeypatch, result, expected):
    budget._save(tmp_path / "budget.json",
                 dict(status="running", limit=86400, seconds=3., phase_seconds={},
                      attempts=[dict(job="456_0", start=100.)]))
    monkeypatch.setattr(budget.subprocess, "check_output", lambda *a, **kw: f"456_0|{result}|21600\n")
    with pytest.raises(RuntimeError, match="incomplete"):
        launch(tmp_path, "", limit=86400)
    budget.reconcile(tmp_path)
    state = budget._read(tmp_path / "budget.json")
    assert state["status"] == expected and state["seconds"] == 21603.
    with pytest.raises(ValueError, match="interrupted"):
        budget.reconcile(tmp_path)


@pytest.mark.parametrize("method", ["asap", "spread"])
def test_exhausted_case_cannot_publish_partial_accuracy(tmp_path, method):
    extension = CLI["read"](CLI[f"REDDIT_{method.upper()}_SPEC"])
    plan = CLI["plan_for"](CLI["read"](CLI["REDDIT_SPEC"]), "rev", **{method: extension})
    for i, case in enumerate(plan["cases"]):
        folder = tmp_path / CLI["run_name"](**case)
        folder.mkdir()
        budget._save(folder / "budget.json", dict(status="done" if i else "TIME"))
        budget._save(tmp_path / f"fold-{i}.json", dict(fold=i, split_sha256=str(i)))
        budget._save(folder / "summary.json", dict(**case, split_sha256=str(i), epochs=1,
                     best_epoch=1, best_val_accuracy=.5, test_accuracy=.5, parameters=10))
    rows = CLI["collect"](tmp_path, plan)
    assert rows[0]["status"] == "TIME" and rows[0]["test_accuracy"] is None
    with (tmp_path / "aggregate.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["completed"] == "9" and row["mean_test_accuracy"] == row["sample_std"] == ""
