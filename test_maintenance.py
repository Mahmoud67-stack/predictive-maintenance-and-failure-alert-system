import unittest

from maintenance import evaluate_reading, fit, threshold_for_budget, transform


class AlertTests(unittest.TestCase):
    def test_validation_budget_handles_equal_probabilities(self):
        scores = [0.9, 0.9, 0.7, 0.4]
        cut = threshold_for_budget(scores, [1, 0, 1, 0], 0.25)
        self.assertEqual(sum(value >= cut for value in scores), 0)
        self.assertEqual(threshold_for_budget(scores, [1, 0, 1, 0], 0.5), 0.9)

    def test_invalid_readings_are_rejected(self):
        with self.assertRaises(ValueError):
            transform([[300, 310, 1500, 40, float("inf")]])

    def test_fit_and_explain(self):
        readings = [[300, 310, 1500, 40, float(i % 20)] for i in range(200)]
        labels = [int(row[-1] > 12) for row in readings]
        artifact = fit(readings, labels, alert_budget=0.4)
        self.assertGreater(artifact["metrics"]["average_precision"], 0.9)
        result = evaluate_reading(artifact, [300, 310, 1500, 40, 10000])
        self.assertIn("tool_wear", result["sensor_anomalies"])
        self.assertGreater(result["score_change_at_median"]["tool_wear"], 0)
