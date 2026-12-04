import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fraudlens.analytics import fallback_relationship_layout
from fraudlens.data import generate_transactions
from fraudlens.database import load_investigations, persist_transactions, update_investigation
from fraudlens.detection import calculate_risk_band, score_transactions, train_detector
from fraudlens.explainability import explain_transaction
from fraudlens.features import FEATURE_COLUMNS, model_features
from fraudlens.reports import csv_bytes, pdf_bytes


class FraudLensTests(unittest.TestCase):
    def test_risk_band_boundaries(self):
        cases = {34.9: "Low", 35.0: "Review", 69.9: "Review", 70.0: "High"}
        for score, expected in cases.items():
            with self.subTest(score=score):
                self.assertEqual(calculate_risk_band(score), expected)

    def test_synthetic_dataset_and_model_features_exclude_labels_and_ids(self):
        frame = generate_transactions(700, seed=11)
        features = model_features(frame)
        self.assertIn("synthetic_label", frame.columns)
        self.assertIn("synthetic_scenario", frame.columns)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        self.assertNotIn("synthetic_label", features.columns)
        self.assertNotIn("synthetic_scenario", features.columns)
        self.assertNotIn("customer_id", features.columns)
        self.assertGreater(int(frame["synthetic_label"].sum()), 0)

    def test_default_synthetic_sample_demonstrates_all_risk_bands(self):
        frame = generate_transactions(n=3000, seed=42)
        scored = score_transactions(frame, train_detector(frame))
        self.assertEqual(set(scored["risk_band"]), {"Low", "Review", "High"})
        self.assertIn("New-device account takeover pattern", set(frame["synthetic_scenario"]))
        self.assertIn("Rapid-retry high-value purchase pattern", set(frame["synthetic_scenario"]))
        scenarios = frame[frame["synthetic_scenario"] != "Routine synthetic activity"]
        self.assertTrue(scenarios["new_device"].eq(1).all())
        self.assertTrue(scenarios["amount_ratio"].ge(4.5).all())
        self.assertTrue(scenarios["failed_attempts_24h"].ge(2).all())
        self.assertTrue(scenarios["txns_last_24h"].ge(7).all())
        self.assertTrue(scenarios["amount"].ge(500).all())
        self.assertTrue((scenarios["timestamp"].dt.hour == scenarios["hour"]).all())

    def test_chronological_detector_scores_without_overwriting_labels(self):
        frame = generate_transactions(1000, seed=19)
        detector = train_detector(frame)
        scored = score_transactions(frame, detector)
        self.assertEqual(len(scored), len(frame))
        self.assertTrue(scored["risk_score"].between(0, 100).all())
        self.assertIn("roc_auc", detector.metrics)
        self.assertIn("synthetic_label", scored.columns)

    def test_investigation_persists_status_and_notes(self):
        frame = generate_transactions(400, seed=9)
        detector = train_detector(frame)
        scored = score_transactions(frame.head(10), detector)
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "local.sqlite"
            persist_transactions(scored, db_path)
            transaction_id = scored.iloc[0]["transaction_id"]
            update_investigation(transaction_id, "Under review", "Check related activity.", db_path)
            cases = load_investigations(db_path)
            case = cases.loc[cases["transaction_id"] == transaction_id].iloc[0]
            self.assertEqual(case["status"], "Under review")
            self.assertEqual(case["analyst_notes"], "Check related activity.")

    def test_exports_exclude_synthetic_ground_truth(self):
        frame = generate_transactions(400, seed=23)
        detector = train_detector(frame)
        scored = score_transactions(frame.head(10), detector)
        self.assertNotIn(b"synthetic_label", csv_bytes(scored))
        self.assertTrue(pdf_bytes(scored).startswith(b"%PDF"))

    def test_relationship_layout_falls_back_without_networkx(self):
        frame = generate_transactions(120, seed=31)
        frame["risk_score"] = range(len(frame))
        positions, edges, node_kinds = fallback_relationship_layout(frame, limit=20)
        self.assertTrue(edges)
        self.assertEqual(set(node_kinds.values()), {"customer", "merchant"})
        self.assertTrue(all(source in positions and target in positions for source, target in edges))

    def test_explanation_falls_back_when_shap_is_unavailable(self):
        frame = generate_transactions(600, seed=37)
        detector = train_detector(frame)
        with patch.dict(sys.modules, {"shap": None}):
            explanation = explain_transaction(frame.iloc[0], detector)
        self.assertEqual(explanation["method"], "Model feature-importance fallback")
        self.assertIn("SHAP explanation unavailable", explanation["note"])


if __name__ == "__main__":
    unittest.main()
