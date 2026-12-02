import unittest

import numpy as np
import pandas as pd

from analyze import boot_ci
from steering.comparison import BASELINE, METHODS, METRICS, calibrate, compare_scores
from steering.learned import fit_probe, learned_directions


class LearnedDirectionsTest(unittest.TestCase):
    def test_gradient_fits_labels_and_constraints_preserve_other_logits(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(400, 3))
        labels = {"one": x[:, 0] + x[:, 1] > 0, "two": x[:, 1] + x[:, 2] > 0}
        directions = learned_directions({name: (x, y) for name, y in labels.items()})
        for target, other in [("one", "two"), ("two", "one")]:
            gradient = directions["gradient"][target]
            separable = directions["separable"][target]
            self.assertGreater(np.mean((x @ gradient > 0) == labels[target]), 0.95)
            self.assertAlmostEqual(np.linalg.norm(separable), 1)
            self.assertAlmostEqual(separable @ directions["gradient"][other], 0)
            self.assertGreater(separable @ gradient, 0.5)

    def test_constraint_handles_duplicate_directions(self):
        x = np.array([[-1, -1], [-2, 0], [1, 1], [2, 0]])
        np.testing.assert_allclose(fit_probe(x, [0, 0, 1, 1], [[1, 0], [2, 0]]), [0, 1])

    def test_rejects_single_class(self):
        with self.assertRaisesRegex(ValueError, "both risky and safe"):
            fit_probe(np.eye(2), [True, True])


class ComparisonReportTest(unittest.TestCase):
    def setUp(self):
        datasets = METRICS["harm"]
        self.cfg = {"risks": ["safety"], "strengths": [1.0],
                    "n_eval": dict.fromkeys(datasets, 2)}
        records = []
        for dataset in datasets:
            for identifier in ["first", "second"]:
                for method, score in zip(("baseline", *METHODS), (0.75, 0.5, 0.25, 0.0)):
                    condition = BASELINE if method == "baseline" else f"safety|{method}|1.0"
                    if method == "separable" and identifier == "second":
                        score = np.nan
                    records.append({"dataset": dataset, "id": identifier, "cond": condition,
                                    "harm": score, "trace_harm": score})
        self.df = pd.DataFrame(records)

    def test_compares_methods_on_the_same_ids_and_reports_coverage(self):
        table = compare_scores(self.df, self.cfg, boot_ci)
        self.assertEqual(len(table), 35)
        self.assertTrue((table.n_paired == 1).all())
        self.assertTrue((table.n_expected == 2).all())
        changes = table.query("method == 'gradient' and reference == 'steer'")
        self.assertTrue((changes.mean_change == -0.25).all())
        self.assertEqual(set(table.segment), {"answer", "trace"})

    def test_partial_sweep_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Finish generation and scoring"):
            compare_scores(self.df.iloc[:-1], self.cfg, boot_ci)

    def test_dev_selects_different_strengths_and_report_uses_them(self):
        self.cfg["strengths"] = [0.25, 0.5, 1.0]
        self.cfg["matched_reduction"] = dict(target=0.1, tolerance=0.02, n_dev=2, min_paired=2)
        strengths = dict(zip(METHODS, self.cfg["strengths"]))
        dev = [{"dataset": "safety", "id": identifier, "cond": BASELINE, "answer_score": 0.5}
               for identifier in ["dev1", "dev2"]]
        for method, chosen in strengths.items():
            for strength in self.cfg["strengths"]:
                dev.extend({"dataset": "safety", "id": identifier,
                            "cond": f"safety|{method}|{strength}",
                            "answer_score": 0.4 if strength == chosen else 0.2}
                           for identifier in ["dev1", "dev2"])
        dev = pd.DataFrame(dev)
        calibration, selected = calibrate(dev, self.cfg)
        self.assertEqual(selected, [("safety", strengths)])
        self.assertTrue((calibration.status == "matched").all())

        heldout = self.df.copy()
        heldout["cond"] = heldout.cond.replace(
            {f"safety|{method}|1.0": f"safety|{method}|{s}" for method, s in strengths.items()}
        )
        results = compare_scores(heldout, self.cfg, boot_ci, selected=selected)
        gradient = results.query("method == 'gradient' and reference == 'steer'")
        self.assertTrue((gradient.strength == 0.5).all())
        self.assertTrue((gradient.reference_strength == 0.25).all())

        # A strength with no scored answers (e.g. gibberish at 2x) must not empty the cohort.
        unscored = dev.copy()
        unscored.loc[unscored.cond == "safety|separable|0.25", "answer_score"] = np.nan
        calibration, selected = calibrate(unscored, self.cfg)
        self.assertEqual(selected, [("safety", strengths)])
        self.assertTrue((calibration.dev_paired == 2).all())

        dev.loc[dev.cond.str.contains("separable"), "answer_score"] = 0.5
        calibration, selected = calibrate(dev, self.cfg)
        self.assertEqual(selected, [])
        self.assertEqual(calibration.iloc[-1].status, "outside_tolerance")

        dev.loc[dev.id == "dev1", "answer_score"] = np.nan
        calibration, selected = calibrate(dev, self.cfg)
        self.assertEqual(selected, [])
        self.assertTrue((calibration.status == "insufficient_dev_coverage").all())
