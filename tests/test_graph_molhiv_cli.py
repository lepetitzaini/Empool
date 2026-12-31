"""MolHIV planning and whole-split metrics without a GPU or a dataset download."""
import csv
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

CLI = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/graph_benchmark.py"))
from empool_benchmarks.graph_metrics import binary_rocauc
from empool_benchmarks.graph_protocol import BINARY, objective_for


class TestMolHIV(unittest.TestCase):
    def setUp(self):
        self.spec = CLI["read"](CLI["MOLHIV_SPEC"])
        self.plan = CLI["plan_for"](self.spec, "fixture")

    def test_fixed_scaffold_plan(self):
        methods = ("identity", "topk", "sag", "edge", "diffpool", "mincut", "asap", "spread")
        self.assertEqual(self.plan["cases"], [dict(method=m, seed=s) for s in range(10) for m in methods])
        self.assertEqual(self.spec["data"], dict(dataset="molhiv", lifting="graph", split_protocol="official"))
        self.assertEqual(objective_for(self.spec), BINARY)
        self.assertTrue(BINARY.improved(dict(rocauc=.71, bce=.5), dict(val_rocauc=.7)))
        self.assertFalse(BINARY.improved(dict(rocauc=.7, bce=.1), dict(val_rocauc=.7)))
        self.assertEqual(self.spec["budget"], dict(seconds=86400, workers=4, graphs_per_part=64))
        self.assertEqual(self.spec["training"]["epochs"], 150)
        self.assertEqual(self.spec["training"]["batch_size"], 128)
        with self.assertRaises(ValueError):
            CLI["plan_for"](self.spec, "fixture", spread={})
        self.spec["data"]["lifting"] = "ring"
        with self.assertRaises(ValueError):
            CLI["plan_for"](self.spec, "fixture")

    def test_full_split_rocauc(self):
        y = np.array([0, 0, 1, 1, 0])[:, None]
        s = np.array([0., 1., 1., 3., 2.])[:, None]
        self.assertAlmostEqual(binary_rocauc(y, s), .75)
        self.assertAlmostEqual(binary_rocauc(y, s * 100 + 1000), .75)
        self.assertAlmostEqual(binary_rocauc(y, s * 0), .5)
        self.assertIsNone(binary_rocauc(y[:2], s[:2], smoke_subset=True))
        with self.assertRaises(ValueError):
            binary_rocauc(y[:2], s[:2])
        with self.assertRaises(ValueError):
            binary_rocauc(y, s.ravel())
        with self.assertRaises(ValueError):
            binary_rocauc(y + 1, s)
        with self.assertRaises(FloatingPointError):
            binary_rocauc(y, s * np.nan)

    def test_seed_filter(self):
        argv = ["graph_benchmark.py", "smoke", "--molhiv", "--seed", "4", "--methods", "edge", "sag"]
        calls = []
        with patch.dict("os.environ", EMPOOL_GRAPH_SNAPSHOT="fixture"), patch.object(sys, "argv", argv), \
                patch.dict(CLI["main"].__globals__, execute=lambda *a: calls.append(a)):
            CLI["main"]()
        (args, plan, _), = calls
        self.assertEqual(args.seed, 4)
        self.assertEqual(args.methods, ["edge", "sag"])
        self.assertEqual(plan, self.plan)

    def test_aggregate_requires_complete_and_consistent_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "environment.json").write_text(json.dumps(dict(
                spec=self.spec, revision="fixture", split_sha256="official")))
            for case in self.plan["cases"]:
                if case["method"] != "identity" and not (case["method"] == "sag" and case["seed"] < 9):
                    continue
                folder = root / CLI["run_name"](**case)
                folder.mkdir()
                (folder / "budget.json").write_text(json.dumps(dict(status="done")))
                (folder / "summary.json").write_text(json.dumps(dict(
                    **case, epochs=2, parameters=32, best_epoch=1, best_val_rocauc=.6,
                    test_rocauc=case["seed"] / 10, split_sha256="official")))
            with patch("builtins.print"):
                CLI["collect"](root, self.plan)
            with (root / "aggregate.csv").open() as stream:
                rows = {r["method"]: r for r in csv.DictReader(stream)}
            self.assertAlmostEqual(float(rows["identity"]["mean_test_rocauc"]), .45)
            self.assertEqual(rows["sag"]["mean_test_rocauc"], "")
            first = root / "identity-s0/summary.json"
            first.write_text(json.dumps(dict(CLI["read"](first), split_sha256="different")))
            with self.assertRaisesRegex(ValueError, "MolHIV plan"):
                CLI["collect"](root, self.plan)


if __name__ == "__main__":
    unittest.main()
