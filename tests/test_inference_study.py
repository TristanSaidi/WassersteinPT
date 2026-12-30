import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.inference.report import HERE, block_summary
from scripts.inference.study import StudyConfig, run_study
from src.wpt import as_vector, param_names, random_design


class CoverageTests(unittest.TestCase):
    def test_saved_design_and_coverage(self):
        for d in (2, 20, 50):
            path = HERE / "results" / f"coverage_d{d}" / "summary.csv"
            with path.open(newline="") as f:
                data = list(csv.DictReader(f))
            design = random_design(d, np.random.default_rng(0))
            self.assertEqual([r["param"] for r in data], param_names(d) * 4)
            np.testing.assert_allclose([float(r["truth"]) for r in data],
                                       np.tile(as_vector(design.truth()), 4), atol=1e-12)
            stats = block_summary(path, d)
            self.assertEqual(len(stats), 16)
            self.assertEqual({r["n"] for r in stats}, {250, 500, 1000, 2000})
            for row in stats:
                self.assertLessEqual(row["minimum"], row["coverage"] + 1e-14)
                self.assertLessEqual(row["coverage"], row["maximum"] + 1e-14)

    def test_small_run_and_resume(self):
        cfg = StudyConfig(sample_sizes=(60, 90), n_sim=4, n_boot=12)
        with TemporaryDirectory() as tmp:
            out = run_study(cfg, Path(tmp) / "coverage_d2")
            first = (out / "summary.csv").read_bytes()
            timing = (out / "timing.csv").read_bytes()
            self.assertEqual(len(block_summary(out / "summary.csv", 2)), 8)
            run_study(replace(cfg, workers=2), out)
            self.assertEqual(first, (out / "summary.csv").read_bytes())
            self.assertEqual(timing, (out / "timing.csv").read_bytes())
            with self.assertRaises(ValueError):
                run_study(replace(cfg, seed=3), out)
