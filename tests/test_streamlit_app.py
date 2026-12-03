import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.preprocessing import FEATURES
from src.windowing import create_window_indices


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def valid_telemetry_with_a_gap():
    row_count = 70
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=row_count,
                freq="min",
            ),
            **{
                feature: np.full(row_count, 10.0, dtype=float)
                for feature in FEATURES
            },
        }
    )
    data["cpu"] = 20.0
    data["memory"] = 40.0
    data["vpn_state"] = 1.0
    data["device_id"] = "router_a"
    data.loc[20, "errors"] = np.nan
    return data


class StreamlitIntegrationTests(unittest.TestCase):
    def test_analysis_uses_valid_window_indices_and_renders_all_tabs(self):
        app = AppTest.from_file(
            str(PROJECT_ROOT / "app.py"),
            default_timeout=120,
        ).run()
        data = valid_telemetry_with_a_gap()
        app.get("file_uploader")[0].upload(
            "telemetry.csv",
            data.to_csv(index=False).encode("utf-8"),
            "text/csv",
        ).run()
        app.button[0].click().run()

        self.assertEqual(len(app.exception), 0)
        captions = [element.value for element in app.caption]
        self.assertIn("Анализ завершён", captions)
        self.assertIn("Модель загружена в память", captions)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Мониторинг", "События", "Данные", "Модель"],
        )
        result = app.session_state["analysis_result"]
        expected_indices = create_window_indices(
            len(result["data"]),
            result["window_size"],
            timestamps=result["data"]["timestamp"],
            device_ids=result["data"]["device_id"],
            valid_rows=result["data"][FEATURES].notna().all(axis=1),
        )
        np.testing.assert_array_equal(result["window_starts"], expected_indices)
        self.assertEqual(len(result["windows"]), 20)
        self.assertTrue(np.isfinite(result["windows"]).all())

    def test_invalid_csv_is_reported_without_an_exception(self):
        app = AppTest.from_file(
            str(PROJECT_ROOT / "app.py"),
            default_timeout=120,
        ).run()
        app.get("file_uploader")[0].upload(
            "invalid.csv",
            b"timestamp,cpu\n2026-01-01,10\n",
            "text/csv",
        ).run()
        app.button[0].click().run()

        self.assertGreater(len(app.error), 0)
        self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
