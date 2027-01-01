"""Peptides-func planning, AP and reporting without a GPU or dataset download."""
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
from empool_benchmarks.graph_metrics import peptides_ap
from empool_benchmarks.graph_protocol import MULTILABEL, objective_for


class TestPeptides(unittest.TestCase):
    def setUp(self):
        self.spec = CLI["read"](CLI["PEPTIDES_SPEC"])
        self.plan = CLI["plan_for"](self.spec, "fixture")

    def test_official_plan(self):
        methods = ("identity", "topk", "sag", "edge", "diffpool", "mincut", "asap", "spread")
        self.assertEqual(self.plan["cases"], [dict(method=m, seed=s) for s in range(10) for m in methods])
        self.assertEqual(self.spec["data"], dict(dataset="peptides-func", lifting="graph", split_protocol="official"))
        self.assertEqual(objective_for(self.spec), MULTILABEL)
        self.assertEqual(self.spec["budget"], dict(seconds=86400, workers=4, graphs_per_part=8))
        mol = CLI["read"](CLI["MOLHIV_SPEC"])
        for k in ("training", "backbone", "stages", "sparse_methods", "dense_methods", "spread"):
            self.assertEqual(self.spec[k], mol[k])
        with self.assertRaises(ValueError):
            CLI["plan_for"](self.spec, "fixture", spread={})
        self.spec["selection"] = "max_val_rocauc"
        with self.assertRaises(ValueError):
            objective_for(self.spec)
        with self.assertRaises(ValueError):
            CLI["plan_for"](self.spec, "fixture")

    def test_ap_is_macro_and_preserves_ties_and_label_order(self):
        y = np.zeros((4, 10))
        y[:, 0] = [1, 0, 1, 0]
        y[:, 1] = [0, 0, 0, 1]
        y[:, 2] = [1, 1, 0, 0]
        y[:, 3] = 1
        scores = np.full_like(y, 1000.)
        scores[:, :2] += np.arange(4, 0, -1)[:, None]
        # First label has positives at ranks 1 and 3, second at 4, third all tied.
        out = peptides_ap(y, scores)
        np.testing.assert_allclose(out["ap_per_label"][:3], [5/6, 1/4, 1/2])
        self.assertEqual(out["ap_per_label"][3:], [None] * 7)
        self.assertAlmostEqual(out["ap"], (5/6 + 1/4 + 1/2) / 3)
        self.assertEqual(peptides_ap(y[::-1], scores[::-1]), out)
        json.dumps(out, allow_nan=False)

    def test_constant_smoke_and_invalid_input(self):
        y = np.zeros((3, 10))
        self.assertIsNone(peptides_ap(y, y, smoke_subset=True)["ap"])
        for bad in (y, y[:, :1], y.ravel(), y + 2, y + np.nan, y[:0]):
            with self.assertRaises(ValueError):
                peptides_ap(bad, bad)
        with self.assertRaises(FloatingPointError):
            peptides_ap(y, y + np.inf, smoke_subset=True)

    def test_seed_and_profile(self):
        for action in ("smoke", "profile"):
            argv = ["graph_benchmark.py", action, "--peptides-func", "--seed", "9"]
            if action == "smoke":
                argv.extend(["--methods", "sag", "diffpool", "--pilot-epochs", "2"])
            calls = []
            with patch.dict("os.environ", EMPOOL_GRAPH_SNAPSHOT="fixture"), patch.object(sys, "argv", argv), \
                    patch.dict(CLI["main"].__globals__, execute=lambda *a: calls.append(a)):
                CLI["main"]()
            (args, plan, _), = calls
            self.assertEqual(plan, self.plan)
            self.assertEqual(args.seed, 9)
            self.assertIsNone(args.fold)
            if action == "profile":
                self.assertEqual(args.device, "cpu")
            else:
                self.assertEqual(args.methods, ["sag", "diffpool"])

    def test_aggregate_all_seeds_on_one_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "environment.json").write_text(json.dumps(dict(
                spec=self.spec, revision="fixture", split_sha256="official")))
            for case in self.plan["cases"]:
                if case["method"] != "identity" and not (case["method"] == "sag" and case["seed"] < 9):
                    continue
                folder = root / CLI["run_name"](**case)
                folder.mkdir()
                (folder / "budget.json").write_text('{"status":"done"}')
                (folder / "summary.json").write_text(json.dumps(dict(
                    **case, epochs=2, parameters=32, best_epoch=1, best_val_ap=.6,
                    test_ap=case["seed"] / 10, split_sha256="official")))
            with patch("builtins.print"):
                CLI["collect"](root, self.plan)
            with (root / "aggregate.csv").open() as stream:
                rows = {r["method"]: r for r in csv.DictReader(stream)}
            self.assertAlmostEqual(float(rows["identity"]["mean_test_ap"]), .45)
            self.assertAlmostEqual(float(rows["identity"]["sample_std"]), np.std(np.arange(10)/10, ddof=1))
            self.assertEqual(rows["sag"]["mean_test_ap"], "")
            path = root / "identity-s0/summary.json"
            path.write_text(json.dumps(dict(CLI["read"](path), split_sha256="wrong")))
            with self.assertRaisesRegex(ValueError, "Peptides-func plan"):
                CLI["collect"](root, self.plan)


if __name__ == "__main__":
    unittest.main()
