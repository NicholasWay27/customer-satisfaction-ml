"""Fast offline checks of the split, queue, benchmark and committed report."""
import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

from run import FEATURES, TARGET, channel_scores, draw, evaluate, np, pd, queue, split, uncertainty


class QueueTests(unittest.TestCase):
    def test_only_checkout_fields(self):
        forbidden = {TARGET, "low", "customer_id", "order_id", "store_id",
                     "fulfillment_time_min", "customer_gender", "customer_age_group"}
        self.assertFalse(set(FEATURES) & forbidden)
        self.assertEqual(len(set(FEATURES)), 13)

    def test_split_by_time_and_customer(self):
        dates = pd.to_datetime(["2024-09-01", "2025-01-01", "2025-07-01"])
        data = pd.DataFrame({"customer_id": np.tile(np.arange(20), 3),
                             "order_date": dates.repeat(20)})
        train, valid, future, cold = split(data)
        self.assertEqual([len(x) for x in (train, valid, future, cold)], [16, 16, 16, 4])
        self.assertEqual(set(valid.order_date), {dates[1]})
        self.assertEqual(set(future.order_date), {dates[2]})
        self.assertFalse(set(cold.customer_id) & set(pd.concat([train, valid, future]).customer_id))
        self.assertEqual(len(set(future.index) | set(cold.index)), 20)

    def test_ties_and_capacity(self):
        ties = np.ones(109)
        self.assertEqual(queue(ties).sum(), 10)
        np.testing.assert_array_equal(queue(ties), queue(ties))
        for bad in [np.ones(9), np.full(45, np.nan), np.ones((4, 12))]:
            with self.assertRaises(ValueError):
                queue(bad)

    def test_channel_uses_only_prior_labels(self):
        past = pd.DataFrame({"order_channel": ["a", "a", "b"], "low": [0, 1, 1]})
        test = pd.DataFrame({"order_channel": ["a", "b", "c"]})
        np.testing.assert_allclose(channel_scores(past, test), [.5, 1, 2/3])

    def test_metrics_and_paired_bootstrap(self):
        test = pd.DataFrame({"customer_id": np.tile(np.arange(10), 10),
                             "low": np.repeat([0, 1], [80, 20])})
        score = np.arange(100) / 100
        metrics = evaluate(test, score)
        self.assertEqual(metrics["hits"], 10)
        self.assertAlmostEqual(metrics["recall"], .5)
        self.assertAlmostEqual(metrics["auc"], 1)
        gain, paired = uncertainty(test, score, score, reps=50)
        np.testing.assert_allclose(gain, [.8, .8])
        np.testing.assert_array_equal(paired, [0, 0])

    def test_report(self):
        m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
        winner = max(m["validation"], key=lambda k: m["validation"][k]["ap"])
        self.assertEqual(winner, m["model"])
        self.assertEqual(m["train"] + m["validation"][winner]["n"] + m["future"]["n"]
                         + m["unseen"]["n"] + m["excluded_early_holdout"], 100_000)
        self.assertEqual(m["unseen"]["repeat_share"], 0)
        for key in ["future", "unseen"]:
            test = m[key]
            self.assertEqual(test["selected"], test["n"] // 10)
            self.assertEqual(test["selected"], test["channel_only"]["selected"])
            self.assertAlmostEqual(test["hits"]/test["selected"], test["precision"])
            self.assertGreater(test["precision_gain_ci"][0], 0)
            self.assertLess(test["vs_channel_ci"][0], 0)
            self.assertGreater(test["vs_channel_ci"][1], 0)
        self.assertEqual((m["future"]["hits"], m["future"]["channel_only"]["hits"]), (915, 939))
        svg = Path("results/queue.svg").read_text(encoding="utf-8")
        ElementTree.fromstring(svg)
        self.assertEqual(svg, draw(m))


if __name__ == "__main__":
    unittest.main()
