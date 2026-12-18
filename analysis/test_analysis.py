"""Check synthetic examples and any optional local data."""

from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from . import archived
from .bo import archived_trajectories
from .deformation_and_flow import Fields, ReferenceGridMismatch, load_fields, reference_distance
from .expected_convergence import read_summary
from .paths import ARCHIVE_DATA, DEFAULT_FIELDS, REFERENCE_DATA


class AnalysisTests(unittest.TestCase):
    def test_reference_matches_coordinates_and_times(self):
        plate = pd.DataFrame({"time_step": [1, 1], "x": [1, 0], "y": [0, 0], "w_mean": [2, 4]})
        fields = Fields({"time_values": [1]}, plate, pd.DataFrame(), pd.DataFrame())
        data = {"times": [1], "points": [[0, 0], [1, 0]], "deformation": [[3, 1]]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertAlmostEqual(reference_distance(fields, path), 0.5)
            fields.metadata["time_values"] = [2]
            with self.assertRaises(ReferenceGridMismatch):
                reference_distance(fields, path)

    @unittest.skipUnless(DEFAULT_FIELDS.is_dir() and REFERENCE_DATA.is_file(), "Local solve unavailable")
    def test_current_fields(self):
        fields = load_fields()
        distance = reference_distance(fields)
        self.assertTrue(np.isfinite(distance) and distance >= 0)

    def test_export_requires_all_methods_and_a_common_budget(self):
        csv = ("mesh,method,evaluation,n,mean,std,ci_low,ci_high\n"
               "very_low,case1,1,1,0.2,,,\nvery_low,case2,1,1,0.3,,,\n")
        with self.assertRaises(ValueError):
            read_summary(StringIO(csv))
        csv += "very_low,random_search,1,1,0.4,,,\n"
        self.assertEqual(len(read_summary(StringIO(csv))), 3)
        with self.assertRaises(ValueError):
            read_summary(StringIO(csv + "very_low,case1,2,1,0.1,,,\n"))

    @unittest.skipUnless(ARCHIVE_DATA.is_dir(), "Optional archive unavailable")
    def test_archived_statistics(self):
        curves = archived.load_convergence()
        runs = archived.load_regret()
        self.assertEqual(set(curves.method), {"case1", "case2", "random_search"})
        self.assertTrue(curves.n.eq(runs["paired_summary"]["Pairs"]).all())
        expected = set(zip(runs["runs"]["Method"], runs["runs"]["source_seed"]))
        for report in (archived.load_gp_scores(), archived.load_best_scores()):
            scores = report["seed_scores"]
            self.assertEqual(set(zip(scores["Method"], scores["GP seed"])), expected)

    @unittest.skipUnless(ARCHIVE_DATA.is_dir(), "Optional archive unavailable")
    def test_archived_exploration_curves(self):
        local = archived_trajectories.load_exploration()["local_summary"]
        self.assertTrue(local["Mean cumulative fraction nearby"].between(0, 1).all())
        with self.assertRaisesRegex(ValueError, "raw BO runs"):
            archived_trajectories.load_exploration((.05, .2))
        report = archived_trajectories.load_distances_to_best()
        nearest = report["metadata"]["nearest_other_by_method"]
        for method, curve in report["summary"].groupby("Method"):
            self.assertTrue(curve["Mean fraction within"].is_monotonic_increasing)
            self.assertAlmostEqual(curve["Mean fraction within"].iloc[-1], 1)
            self.assertTrue(0 <= nearest[method]["mean_normalized_distance"] <= curve.Radius.max())
