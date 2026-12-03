import json
import ast
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.artifacts import ARTIFACT_NAMES, commit_artifact_bundle
from src.event_export import serialize_event_exports
from src.event_generator import generate_events
from src.evaluation import evaluate_event_episodes, extract_true_episodes
from src.inference import run_inference
from src.preprocessing import FEATURES, prepare_data
from src.train_model import _window_data
from src.windowing import create_window_indices


class IdentityScaler:
    def transform(self, values):
        return values.to_numpy(dtype=float)


class IdentityModel:
    def predict(self, windows, verbose=0):
        return windows.copy()


def telemetry_for_window_tests():
    rows = []
    for device_id, start, count in (
        ("router_a", pd.Timestamp("2026-01-01"), 8),
        ("router_b", pd.Timestamp("2026-01-01"), 6),
    ):
        for index in range(count):
            timestamp = start + pd.Timedelta(minutes=index)
            if device_id == "router_a" and index >= 4:
                timestamp += pd.Timedelta(minutes=40)
            row = {
                "timestamp": timestamp,
                "device_id": device_id,
                "is_anomaly": int(index in (2, 5)),
            }
            row.update({feature: 10.0 + index for feature in FEATURES})
            row["vpn_state"] = 1.0
            rows.append(row)
    data = pd.DataFrame(rows).sort_values(
        ["device_id", "timestamp"], kind="stable"
    ).reset_index(drop=True)
    data.loc[1, "errors"] = np.nan
    return data


class PreprocessingAndWindowTests(unittest.TestCase):
    def test_preprocessing_rejects_duplicate_timestamps_and_keeps_unfilled_gaps(self):
        data = telemetry_for_window_tests()
        data.loc[3, "timestamp"] = data.loc[2, "timestamp"]
        with self.assertRaisesRegex(ValueError, "повторяющиеся timestamp"):
            prepare_data(data)

        data = telemetry_for_window_tests()
        prepared = prepare_data(data)
        self.assertTrue(pd.isna(prepared.loc[1, "errors"]))

    def test_training_validation_and_shared_inference_use_same_valid_indices(self):
        data = prepare_data(telemetry_for_window_tests())
        scaled = np.full((len(data), len(FEATURES)), np.nan, dtype=float)
        valid = data[FEATURES].notna().all(axis=1).to_numpy()
        scaled[valid] = data.loc[valid, FEATURES].to_numpy(dtype=float)

        train_starts, train_windows, train_labels = _window_data(data, scaled, 3)
        validation_starts, validation_windows, validation_labels = _window_data(
            data.copy(), scaled.copy(), 3
        )
        inference = run_inference(data, IdentityModel(), IdentityScaler(), 3)

        np.testing.assert_array_equal(train_starts, validation_starts)
        np.testing.assert_array_equal(train_starts, inference["window_starts"])
        np.testing.assert_array_equal(train_windows, validation_windows)
        np.testing.assert_array_equal(train_windows, inference["windows"])
        np.testing.assert_array_equal(train_labels, validation_labels)
        self.assertTrue(np.isfinite(inference["windows"]).all())
        self.assertTrue(np.isfinite(inference["anomaly_scores"]).all())

        expected_indices = create_window_indices(
            len(data),
            3,
            timestamps=data["timestamp"],
            device_ids=data["device_id"],
            valid_rows=valid,
        )
        np.testing.assert_array_equal(train_starts, expected_indices)
        for start in train_starts:
            window_devices = data["device_id"].iloc[start:start + 3].unique()
            self.assertEqual(len(window_devices), 1)

    def test_console_and_streamlit_use_the_shared_inference_function(self):
        console = importlib.import_module("src.detect_anomalies")
        self.assertIs(console.run_inference, run_inference)

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_tree = ast.parse(app_path.read_text(encoding="utf-8"))
        imports_shared_inference = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "src.inference"
            and any(alias.name == "run_inference" for alias in node.names)
            for node in ast.walk(app_tree)
        )
        uses_shared_inference = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_inference"
            for node in ast.walk(app_tree)
        )
        self.assertTrue(imports_shared_inference)
        self.assertTrue(uses_shared_inference)

    def test_window_indices_split_at_gaps_devices_and_invalid_rows(self):
        data = prepare_data(telemetry_for_window_tests())
        valid_rows = data[FEATURES].notna().all(axis=1).to_numpy()
        starts = create_window_indices(
            len(data),
            3,
            timestamps=data["timestamp"],
            device_ids=data["device_id"],
            valid_rows=valid_rows,
        )
        for start in starts:
            window = data.iloc[start:start + 3]
            self.assertEqual(window["device_id"].nunique(), 1)
            self.assertTrue(valid_rows[start:start + 3].all())
            steps = window["timestamp"].diff().dropna().dt.total_seconds()
            self.assertTrue((steps <= 180).all())


class EventAndEvaluationTests(unittest.TestCase):
    def test_event_generation_requires_k_and_splits_time_gaps(self):
        timestamps = pd.to_datetime(
            [
                "2026-01-01 00:00",
                "2026-01-01 00:01",
                "2026-01-01 00:02",
                "2026-01-01 01:00",
                "2026-01-01 01:01",
                "2026-01-01 01:02",
            ]
        )
        events, threshold_t2 = generate_events(
            timestamps,
            [2, 2, 2, 2, 2, 2],
            1.0,
            np.ones((6, 3)),
            ["cpu", "memory", "traffic"],
            min_consecutive_windows=3,
        )

        self.assertEqual(len(events), 2)
        self.assertEqual(threshold_t2, 2.0)
        self.assertEqual(events["number_of_windows"].tolist(), [3, 3])

    def test_episode_metrics_match_one_to_one_on_same_device_overlap(self):
        start = pd.Timestamp("2026-01-01 00:00")
        labels = [0, 1, 1, 0, 1, 1, 0]
        true_episodes = extract_true_episodes(
            pd.date_range(start, periods=len(labels), freq="min"),
            labels,
            device_ids=["a"] * len(labels),
            scenario_ids=["normal", "alpha", "alpha", "normal", "beta", "beta", "normal"],
        )
        detected_events = pd.DataFrame(
            [
                {
                    "event_id": "event-a",
                    "device_id": "a",
                    "start_time": start + pd.Timedelta(minutes=1),
                    "end_time": start + pd.Timedelta(minutes=2),
                    "confirmation_time": start + pd.Timedelta(minutes=2),
                },
                {
                    "event_id": "false-event",
                    "device_id": "b",
                    "start_time": start + pd.Timedelta(minutes=1),
                    "end_time": start + pd.Timedelta(minutes=2),
                },
            ]
        )

        summary, by_scenario, matches = evaluate_event_episodes(
            true_episodes,
            detected_events,
        )

        self.assertEqual(summary["true_episodes"], 2)
        self.assertEqual(summary["detected_episodes"], 1)
        self.assertEqual(summary["missed_episodes"], 1)
        self.assertEqual(summary["false_events"], 1)
        self.assertEqual(summary["mean_detection_delay_seconds"], 60.0)
        self.assertEqual(len(matches), 1)
        self.assertEqual(set(by_scenario["scenario"]), {"alpha", "beta"})


class ArtifactAndExportTests(unittest.TestCase):
    def test_failed_artifact_replacement_preserves_previous_bundle(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            old_folder = root / "models"
            staging_folder = root / "staging"
            old_folder.mkdir()
            staging_folder.mkdir()
            for name in ARTIFACT_NAMES:
                (old_folder / name).write_text("old:" + name, encoding="utf-8")
                (staging_folder / name).write_text("new:" + name, encoding="utf-8")

            actual_replace = __import__("os").replace
            failed = False

            def fail_once(source, destination):
                nonlocal failed
                if Path(source).name == "scaler.pkl" and not failed:
                    failed = True
                    raise OSError("simulated write failure")
                actual_replace(source, destination)

            with mock.patch("src.artifacts.os.replace", side_effect=fail_once):
                with self.assertRaisesRegex(OSError, "simulated"):
                    commit_artifact_bundle(staging_folder, old_folder)
            for name in ARTIFACT_NAMES:
                self.assertEqual(
                    (old_folder / name).read_text(encoding="utf-8"),
                    "old:" + name,
                )

    def test_event_export_serializes_csv_and_json_and_escapes_formulas(self):
        events = pd.DataFrame(
            [{"event_id": "EVT-001", "device_id": "=1+1"}]
        )
        csv_bytes, json_text = serialize_event_exports(events, {"T1": 1.25})

        self.assertIn(b"'=1+1", csv_bytes)
        self.assertEqual(json.loads(json_text)["events"][0]["event_id"], "EVT-001")
        self.assertEqual(json.loads(json_text)["metadata"]["T1"], 1.25)


if __name__ == "__main__":
    unittest.main()
