"""Checks for the single-cell score, design, transport and manuscript summaries."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from importlib.util import find_spec

import numpy as np

from scripts.single_cell.report import summarize
from scripts.single_cell.study import CHECK_CAP, HERE, PRIMARY_CAP, checkpointed_case, draw, forecast, w2


class SingleCellTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("ot"), "requires POT for exact transport")
    def test_weighted_quadratic_distance(self):
        x = np.array([[0.0], [4.0]])
        # W2^2 = 0.25 * 0 + 0.75 * 16. Ordinary distance would give 3.
        self.assertAlmostEqual(w2(x, [0.25, 0.75], np.zeros((1, 1))), np.sqrt(12))

    @unittest.skipUnless(find_spec("ot"), "requires POT for exact transport")
    def test_two_intervals_with_unequal_counts(self):
        rng = np.random.default_rng(12)
        control = [rng.normal(size=(n, 3)) for n in (21, 24, 19)]
        target = rng.normal(size=(23, 3))
        curve, diagnostics = forecast(control, target)
        self.assertEqual(len(diagnostics), 4)
        np.testing.assert_array_equal(curve[0].locs, target)
        for mu in curve:
            self.assertTrue(np.isfinite(mu.locs).all())
            np.testing.assert_allclose(mu.weights, np.full(23, 1 / 23))

    def test_nested_panels(self):
        clouds = {str(i): np.arange(n)[:, None] for i, n in enumerate((100, 80, 35, 90, 45, 51))}
        small, _ = draw(clouds, "SNI", 30, 42)
        large, _ = draw(clouds, "SNI", 60, 42)
        for x, y in zip(small, large):
            self.assertTrue(np.isin(x, y).all())

    def test_resume(self):
        with TemporaryDirectory() as folder, patch("scripts.single_cell.study.run_case") as run:
            sample = np.ones((6, 3))
            job = ("Sham", PRIMARY_CAP, 43, 3, [sample], Path(folder))
            run.return_value = ([{"w2": 1.25}], [{"step": 1}])
            self.assertEqual(checkpointed_case(job, True), run.return_value)
            self.assertEqual(checkpointed_case(job, True), run.return_value)
            self.assertEqual(run.call_count, 1)
            sample[0, 0] = 0
            checkpointed_case(job, True)
            self.assertEqual(run.call_count, 2)

    def test_archived_design(self):
        with (HERE / "results" / "draws.csv").open() as f:
            groups = list(csv.DictReader(f))
        for cond in ("organoid", "Sham", "SNI"):
            for cap, seeds in ((PRIMARY_CAP, {42, 43, 44}), (CHECK_CAP, {42})):
                panel = [r for r in groups if r["condition"] == cond and int(r["cap"]) == cap]
                self.assertEqual({int(r["seed"]) for r in panel}, seeds)
                for seed in seeds:
                    draw = [int(r["kept"]) for r in panel if int(r["seed"]) == seed]
                    self.assertEqual(len(draw), 6)
                    self.assertEqual(max(draw), cap)

    def test_archived_summary(self):
        with (HERE / "results" / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        actual = list(summarize(rows))
        with (HERE / "results" / "summary.csv").open() as f:
            expected = list(csv.DictReader(f))
        self.assertEqual(len(rows), 448)
        self.assertEqual(len(actual), 84)
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in actual], expected)
        with self.assertRaises(ValueError):
            list(summarize(rows[:-1]))
        with self.assertRaises(ValueError):
            list(summarize(rows + rows[:1]))
