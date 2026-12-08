import unittest

import pandas as pd

from src.benchmark import FEATURES, PROJECT, candidates, load_data, metrics


class PublishedResults(unittest.TestCase):
    def test_source_and_features(self):
        X, y = load_data(PROJECT / "data" / "student-por.csv")
        self.assertEqual(X.shape, (649, 3))
        self.assertEqual(list(X), FEATURES)
        self.assertEqual(y.name, "G3")

    def test_out_of_fold_coverage_and_metrics(self):
        X, y = load_data(PROJECT / "data" / "student-por.csv")
        root = PROJECT / "results" / "cv"
        rows = pd.read_csv(root / "predictions.csv")
        summary = pd.read_csv(root / "summary.csv").set_index("model")
        self.assertEqual(set(rows.model), set(candidates()))
        self.assertEqual(rows.groupby("row").fold.nunique().max(), 1)
        for model, group in rows.groupby("model"):
            group = group.sort_values("row")
            self.assertEqual(group.row.tolist(), list(range(len(X))))
            self.assertEqual(group.actual.tolist(), y.tolist())
            self.assertEqual(group.fold.nunique(), 5)
            for metric, value in metrics(group.actual, group.prediction).items():
                self.assertAlmostEqual(value, summary.loc[model, metric], places=10)


if __name__ == "__main__":
    unittest.main()

