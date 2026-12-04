import sys
import tempfile
import unittest

import pandas as pd
from pathlib import Path
from unittest.mock import patch

from fraudlens.analytics import (
    connected_component_summary,
    fallback_relationship_layout,
    shared_device_patterns,
    shared_merchant_patterns,
)
from fraudlens.data import generate_transactions
from fraudlens.database import load_investigations, persist_transactions, update_investigation
from fraudlens.detection import (
    calculate_risk_band, evaluate_threshold, score_transactions,
    select_threshold, train_detector,
)
from fraudlens.explainability import (
    _positive_class_base_value, _positive_class_shap_values,
    explain_global, explain_transaction,
)
from fraudlens.features import FEATURE_COLUMNS, model_features
from fraudlens.reports import (
    csv_bytes, evaluation_json_bytes, investigation_pdf_bytes, pdf_bytes,
)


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
            update_investigation(
                transaction_id,
                "Under review",
                "Check related activity.",
                db_path,
                "Analyst review required; no confirmed fraud conclusion.",
            )
            cases = load_investigations(db_path)
            case = cases.loc[cases["transaction_id"] == transaction_id].iloc[0]
            self.assertEqual(case["status"], "Under review")
            self.assertEqual(case["analyst_notes"], "Check related activity.")
            self.assertEqual(
                case["analyst_conclusion"],
                "Analyst review required; no confirmed fraud conclusion.",
            )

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
        self.assertEqual(set(node_kinds.values()), {"customer", "device", "merchant"})
        self.assertTrue(all(source in positions and target in positions for source, target in edges))

    def test_explanation_falls_back_when_shap_is_unavailable(self):
        frame = generate_transactions(600, seed=37)
        detector = train_detector(frame)
        with patch.dict(sys.modules, {"shap": None}):
            explanation = explain_transaction(frame.iloc[0], detector)
        self.assertEqual(explanation["method"], "Model feature-importance fallback")
        self.assertIn("SHAP explanation unavailable", explanation["note"])


    def test_three_way_chronological_split_and_validation_threshold(self):
        frame = generate_transactions(1200, seed=51)
        detector = train_detector(frame)
        self.assertEqual(detector.train_rows + detector.validation_rows + detector.test_rows, len(frame))
        self.assertGreater(detector.selected_threshold, 0)
        self.assertLess(detector.selected_threshold, 1)
        expected = select_threshold(
            detector.y_validation,
            detector.validation_probabilities,
        )
        self.assertAlmostEqual(detector.selected_threshold, expected)
        self.assertIn("precision", detector.metrics)
        self.assertIn("recall", detector.metrics)
        self.assertIn("f1_score", detector.metrics)
        self.assertIn("average_precision", detector.metrics)

    def test_shared_device_requires_three_transactions_and_two_customers(self):
        frame = pd.DataFrame([
            {"device_id": "D1", "customer_id": "A", "merchant_id": "M1", "transaction_id": "1", "risk_score": 80},
            {"device_id": "D1", "customer_id": "B", "merchant_id": "M1", "transaction_id": "2", "risk_score": 75},
            {"device_id": "D2", "customer_id": "A", "merchant_id": "M1", "transaction_id": "3", "risk_score": 80},
            {"device_id": "D2", "customer_id": "B", "merchant_id": "M2", "transaction_id": "4", "risk_score": 75},
            {"device_id": "D2", "customer_id": "A", "merchant_id": "M3", "transaction_id": "5", "risk_score": 70},
            {"device_id": "D3", "customer_id": "A", "merchant_id": "M1", "transaction_id": "6", "risk_score": 90},
            {"device_id": "D3", "customer_id": "A", "merchant_id": "M2", "transaction_id": "7", "risk_score": 90},
            {"device_id": "D3", "customer_id": "A", "merchant_id": "M3", "transaction_id": "8", "risk_score": 90},
        ])
        result = shared_device_patterns(frame)
        self.assertEqual(result["device_id"].tolist(), ["D2"])
        self.assertEqual(int(result.iloc[0]["transaction_count"]), 3)
        self.assertEqual(int(result.iloc[0]["customer_count"]), 2)

    def test_shared_merchant_requires_three_high_risk_transactions(self):
        frame = pd.DataFrame([
            {"merchant_id": "M1", "customer_id": "A", "transaction_id": "1", "risk_score": 80},
            {"merchant_id": "M1", "customer_id": "B", "transaction_id": "2", "risk_score": 75},
            {"merchant_id": "M1", "customer_id": "A", "transaction_id": "3", "risk_score": 72},
            {"merchant_id": "M2", "customer_id": "A", "transaction_id": "4", "risk_score": 90},
            {"merchant_id": "M2", "customer_id": "B", "transaction_id": "5", "risk_score": 20},
        ])
        result = shared_merchant_patterns(frame)
        self.assertEqual(result["merchant_id"].tolist(), ["M1"])
        self.assertEqual(int(result.iloc[0]["transaction_count"]), 3)

    def test_connected_component_summary_counts_entity_types(self):
        result = connected_component_summary(
            [
                ("Customer A", "Device D1"),
                ("Device D1", "Customer B"),
                ("Customer B", "Merchant M1"),
                ("Customer C", "Merchant M2"),
            ]
        )
        self.assertEqual(len(result), 2)
        largest = result.iloc[0]
        self.assertEqual(int(largest["customer_count"]), 2)
        self.assertEqual(int(largest["device_count"]), 1)
        self.assertEqual(int(largest["merchant_count"]), 1)

    def test_shap_output_shape_normalization_handles_common_class_layouts(self):
        values_samples_features_classes = __import__("numpy").arange(1 * 8 * 2).reshape(1, 8, 2)
        selected = _positive_class_shap_values(
            values_samples_features_classes, n_samples=1, n_features=8, n_classes=2
        )
        self.assertEqual(selected.shape, (1, 8))
        self.assertEqual(float(selected[0, 0]), 1.0)
        class_sample_feature = __import__("numpy").arange(2 * 1 * 8).reshape(2, 1, 8)
        selected_old = _positive_class_shap_values(
            class_sample_feature, n_samples=1, n_features=8, n_classes=2
        )
        self.assertEqual(selected_old.shape, (1, 8))
        self.assertEqual(float(selected_old[0, 0]), 8.0)
        self.assertAlmostEqual(
            _positive_class_base_value([0.2, 0.7], n_samples=1, n_classes=2),
            0.7,
        )

    def test_synthetic_generation_is_reproducible_for_fixed_as_of(self):
        first = generate_transactions(250, seed=71, as_of="2026-12-04")
        second = generate_transactions(250, seed=71, as_of="2026-12-04")
        self.assertTrue(first.equals(second))

    def test_investigation_pdf_and_evaluation_json_are_case_specific(self):
        frame = generate_transactions(500, seed=61)
        detector = train_detector(frame)
        scored = score_transactions(frame.head(5), detector)
        selected = scored.iloc[0]
        pdf = investigation_pdf_bytes(
            "OBSERVED EVIDENCE\\n- Test evidence",
            transaction=selected,
            investigation_id=str(selected["transaction_id"]),
        )
        self.assertTrue(pdf.startswith(b"%PDF"))
        evaluation = evaluation_json_bytes(detector, dataset_rows=len(frame))
        self.assertIn(b"selected_threshold", evaluation)
        self.assertIn(b"validation", evaluation)


    def test_local_and_global_explanations_are_grounded_in_model_outputs(self):
        frame = generate_transactions(650, seed=81)
        detector = train_detector(frame)
        scored = score_transactions(frame.head(100), detector)
        local = explain_transaction(scored.iloc[0], detector)
        self.assertIn(local["method"], {"SHAP", "Model feature-importance fallback"})
        self.assertGreaterEqual(local["prediction_value"], 0)
        self.assertLessEqual(local["prediction_value"], 1)
        if local["method"] == "SHAP":
            reconstructed = local["base_value"] + sum(
                item["impact"] for item in local["contributions"]
            )
            self.assertAlmostEqual(
                reconstructed, local["prediction_value"], places=4
            )

        global_result = explain_global(
            detector, scored, max_samples=40, top_n=5, random_state=9
        )
        self.assertEqual(global_result["sample_rows"], 40)
        self.assertEqual(len(global_result["importance"]), 5)
        self.assertIn("value_label", global_result)


    def test_legacy_database_migration_preserves_existing_investigation(self):
        import sqlite3
        from fraudlens.database import connect

        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "legacy.sqlite"
            connection = sqlite3.connect(db_path)
            connection.executescript(
                """
                CREATE TABLE transactions (
                    transaction_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                    customer_id TEXT NOT NULL, merchant_id TEXT NOT NULL,
                    amount REAL NOT NULL, currency TEXT NOT NULL,
                    risk_score REAL NOT NULL, model_score REAL NOT NULL,
                    rule_score REAL NOT NULL, risk_band TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE investigations (
                    transaction_id TEXT PRIMARY KEY REFERENCES transactions(transaction_id),
                    status TEXT NOT NULL DEFAULT 'Unreviewed',
                    analyst_notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                INSERT INTO transactions VALUES (
                    'TX-LEGACY', '2026-12-01', 'C1', 'M1', 10, 'USD',
                    40, 30, 50, 'Review', '{}'
                );
                INSERT INTO investigations(transaction_id, status, analyst_notes)
                VALUES ('TX-LEGACY', 'Under review', 'Existing note');
                """
            )
            connection.commit()
            connection.close()

            migrated = connect(db_path)
            columns = {
                row["name"]
                for row in migrated.execute("PRAGMA table_info(investigations)").fetchall()
            }
            preserved = migrated.execute(
                "SELECT status, analyst_notes, analyst_conclusion "
                "FROM investigations WHERE transaction_id='TX-LEGACY'"
            ).fetchone()
            migrated.close()

            self.assertIn("analyst_conclusion", columns)
            self.assertEqual(preserved["status"], "Under review")
            self.assertEqual(preserved["analyst_notes"], "Existing note")
            self.assertEqual(preserved["analyst_conclusion"], "")


if __name__ == "__main__":
    unittest.main()
