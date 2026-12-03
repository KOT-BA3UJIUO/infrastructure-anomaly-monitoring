import numpy as np
import pandas as pd

try:
    from .preprocessing import scale_data
    from .windowing import create_window_indices, create_windows
except ImportError:
    from preprocessing import scale_data
    from windowing import create_window_indices, create_windows


def run_inference(data, model, scaler, window_size):
    """Runs the shared validated-window inference path for UI and CLI."""
    scaled_data = scale_data(data, scaler)
    valid_rows = np.isfinite(scaled_data).all(axis=1)
    window_starts = create_window_indices(
        len(data),
        window_size,
        timestamps=data["timestamp"],
        device_ids=data["device_id"] if "device_id" in data else None,
        valid_rows=valid_rows,
    )
    windows = create_windows(scaled_data, window_size, indices=window_starts)
    if len(windows) == 0:
        raise ValueError("Недостаточно данных для формирования временных окон")
    if not np.isfinite(windows).all():
        raise ValueError("Сформированы окна с NaN или бесконечными значениями")

    reconstructed = model.predict(windows, verbose=0)
    if reconstructed.shape != windows.shape or not np.isfinite(reconstructed).all():
        raise ValueError("Модель вернула некорректную реконструкцию")

    feature_errors = np.mean(np.square(windows - reconstructed), axis=1)
    anomaly_scores = feature_errors.mean(axis=1)
    endpoint_indices = window_starts + window_size - 1
    result = {
        "scaled_data": scaled_data,
        "window_starts": window_starts,
        "windows": windows,
        "reconstructed": reconstructed,
        "feature_errors": feature_errors,
        "anomaly_scores": anomaly_scores,
        "window_start_timestamps": (
            data["timestamp"].iloc[window_starts].reset_index(drop=True)
        ),
        "window_timestamps": (
            data["timestamp"].iloc[endpoint_indices].reset_index(drop=True)
        ),
        "window_devices": (
            data["device_id"].iloc[endpoint_indices]
            .astype(str)
            .reset_index(drop=True)
            if "device_id" in data
            else pd.Series(["device_01"] * len(windows))
        ),
    }
    if len(result["window_timestamps"]) != len(anomaly_scores):
        raise RuntimeError("Временные метки не соответствуют anomaly score")
    return result
