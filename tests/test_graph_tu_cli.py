"""Planning tests for login nodes. No PyTorch, PyG, dataset download or Slurm needed."""
import csv
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

CLI = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/graph_benchmark.py"))
METHODS = ("identity", "topk", "sag", "edge", "diffpool", "mincut", "asap", "spread")


class TestNativeTU(unittest.TestCase):
    def test_protocols_and_pairing(self):
        reddit = CLI["read"](CLI["REDDIT_SPEC"])
        for name, limit in (("proteins", 1024), ("nci1", 128)):
            spec = CLI["read"](CLI["TU_SPECS"][name])
            self.assertEqual(spec["data"], dict(dataset=name, features="native", lifting="graph",
                                                split_protocol="published", num_folds=10))
            self.assertEqual(spec["backbone"], reddit["backbone"])
            self.assertEqual(spec["training"], {**reddit["training"], "batch_size": 32})
            self.assertEqual(spec["stages"], 2)
            self.assertEqual(spec["budget"], dict(seconds=86400, workers=4))
            self.assertEqual(spec["selection"], "max_val_accuracy")
            self.assertEqual(spec["spread"], dict(ratio=.5, max_nodes=limit, backend="auto", block_rows=128))
            self.assertEqual(spec["sparse_methods"], {**reddit["sparse_methods"],
                                                      "asap": dict(ratio=.5, max_nodes=limit, packed=True)})
            zinc = CLI["read"](CLI["DENSE_SPEC"])
            self.assertEqual(spec["dense_methods"], {m: dict(cfg, max_nodes=limit, packed=True)
                                                     for m, cfg in zinc.items()})
            plan = CLI["plan_for"](spec, "abc")
            self.assertEqual(plan["cases"], [dict(method=m, fold=f, seed=f)
                                             for f in range(10) for m in METHODS])
            with self.assertRaises(ValueError):
                CLI["plan_for"](spec, "abc", dense=zinc)
            spec["training"]["batch_size"] = 8
            with self.assertRaises(ValueError):
                CLI["plan_for"](spec, "abc")

    def test_smoke_and_profile_dispatch(self):
        for name in ("proteins", "nci1"):
            for command in (["smoke", "--methods", "edge", "mincut", "--pilot-epochs", "2"], ["profile"]):
                argv = ["graph_benchmark.py", *command, "--" + name, "--fold", "7"]
                calls = []
                with patch.dict("os.environ", EMPOOL_GRAPH_SNAPSHOT="fixture"), patch.object(sys, "argv", argv), \
                        patch.dict(CLI["main"].__globals__, execute=lambda *a: calls.append(a)):
                    CLI["main"]()
                (args, plan, _), = calls
                self.assertEqual(plan["spec"]["data"]["dataset"], name)
                self.assertEqual(args.fold, 7)
                if args.action == "profile":
                    self.assertEqual(args.device, "cpu")
                else:
                    self.assertEqual(args.methods, ["edge", "mincut"])
                    self.assertEqual(args.pilot_epochs, 2)
                self.assertEqual(len(plan["cases"]), 80)

    def test_mixed_status_and_incomplete_aggregate(self):
        spec = CLI["read"](CLI["TU_SPECS"]["proteins"])
        plan = CLI["plan_for"](spec, "abc")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for c in plan["cases"]:
                fold, method = c["fold"], c["method"]
                sha = f"fold-{fold}"
                folder = root / CLI["run_name"](**c)
                folder.mkdir()
                if method == "spread":
                    (folder / "progress.json").write_text(json.dumps(dict(completed=42)))
                    (folder / "budget.json").write_text(json.dumps(dict(status="paused", seconds=12)))
                elif method == "identity" or (method == "asap" and fold < 9):
                    (root / f"fold-{fold}.json").write_text(json.dumps(dict(fold=fold, split_sha256=sha)))
                    (folder / "budget.json").write_text(json.dumps(dict(status="done", seconds=1)))
                    (folder / "summary.json").write_text(json.dumps(dict(
                        **c, epochs=3, parameters=10, best_epoch=1, best_val_accuracy=.6,
                        test_accuracy=fold / 10, split_sha256=sha)))
            with patch("builtins.print"):
                CLI["collect"](root, plan)
            with (root / "results.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            with (root / "aggregate.csv").open() as stream:
                groups = {r["method"]: r for r in csv.DictReader(stream)}
            self.assertEqual(len(rows), 80)
            self.assertEqual(rows[0]["graphs"], "")
            self.assertEqual(rows[79]["graphs"], "42")
            self.assertEqual(rows[79]["status"], "paused")
            self.assertAlmostEqual(float(groups["identity"]["mean_test_accuracy"]), .45)
            self.assertEqual(groups["asap"]["completed"], "9")
            self.assertEqual(groups["asap"]["mean_test_accuracy"], "")
            self.assertEqual(groups["spread"]["sample_std"], "")


if __name__ == "__main__":
    unittest.main()
