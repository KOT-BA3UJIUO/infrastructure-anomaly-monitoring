"""Сборка оконных anomaly scores в события мониторинга."""

import numpy as np
import pandas as pd


EVENT_COLUMNS = [
    "event_id",
    "start_time",
    "first_exceedance_time",
    "confirmation_time",
    "end_time",
    "duration",
    "number_of_windows",
    "max_anomaly_score",
    "mean_anomaly_score",
    "threshold_T1",
    "severity",
    "top_feature_1",
    "top_feature_1_pct",
    "top_feature_2",
    "top_feature_2_pct",
    "top_feature_3",
    "top_feature_3_pct",
]


def generate_events(
    timestamps,
    anomaly_scores,
    threshold_t1,
    feature_errors,
    feature_names,
    min_consecutive_windows=3,
    window_start_times=None,
    max_gap_factor=3.0,
    t2_multiplier=2.0,
):
    """Объединяет последовательные превышения, разделяя временные разрывы."""
    timestamps = pd.to_datetime(pd.Series(timestamps), errors="coerce").reset_index(
        drop=True
    )
    anomaly_scores = np.asarray(anomaly_scores, dtype=float)
    feature_errors = np.asarray(feature_errors, dtype=float)
    feature_names = list(feature_names)

    if anomaly_scores.ndim != 1:
        raise ValueError("anomaly_scores должен быть одномерным")
    if len(timestamps) != len(anomaly_scores):
        raise ValueError("timestamps и anomaly_scores должны быть одной длины")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps должны быть корректными и отсортированными")
    if timestamps.duplicated().any():
        raise ValueError("timestamps окон должны быть уникальными")
    if not np.isfinite(anomaly_scores).all() or (anomaly_scores < 0).any():
        raise ValueError("anomaly_scores должны быть конечными и неотрицательными")
    if feature_errors.shape != (len(anomaly_scores), len(feature_names)):
        raise ValueError("feature_errors должны иметь размер [окон, признаков]")
    if not np.isfinite(feature_errors).all() or (feature_errors < 0).any():
        raise ValueError("feature_errors должны быть конечными и неотрицательными")
    if len(feature_names) < 3 or len(set(feature_names)) != len(feature_names):
        raise ValueError("Для TOP-3 нужны не менее трех уникальных признаков")
    if (
        isinstance(min_consecutive_windows, (bool, np.bool_))
        or not isinstance(min_consecutive_windows, (int, np.integer))
        or min_consecutive_windows < 1
    ):
        raise ValueError("min_consecutive_windows должно быть положительным целым")
    if not np.isfinite(max_gap_factor) or max_gap_factor <= 1:
        raise ValueError("max_gap_factor должен быть конечным числом больше 1")
    try:
        threshold_t1 = float(threshold_t1)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("threshold_t1 должен быть конечным числом") from error
    if not np.isfinite(threshold_t1) or threshold_t1 < 0:
        raise ValueError("threshold_t1 должен быть конечным и неотрицательным")
    try:
        t2_multiplier = float(t2_multiplier)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("t2_multiplier должен быть конечным числом") from error
    if not np.isfinite(t2_multiplier) or t2_multiplier <= 0:
        raise ValueError("t2_multiplier должен быть конечным и положительным")
    threshold_t2 = threshold_t1 * t2_multiplier
    if not np.isfinite(threshold_t2):
        raise ValueError("Порог T2 вышел за пределы числового диапазона")

    if window_start_times is None:
        window_start_times = timestamps
    else:
        window_start_times = pd.to_datetime(
            pd.Series(window_start_times),
            errors="coerce",
        ).reset_index(drop=True)
        if (
            len(window_start_times) != len(timestamps)
            or window_start_times.isna().any()
            or (window_start_times > timestamps).any()
        ):
            raise ValueError("window_start_times должны соответствовать timestamps")

    break_before = np.zeros(len(timestamps), dtype=bool)
    if len(timestamps) > 1:
        time_differences = timestamps.diff().dt.total_seconds().to_numpy()[1:]
        if (time_differences <= 0).any():
            raise ValueError("timestamps должны строго возрастать")
        typical_step = float(np.quantile(time_differences, 0.25))
        break_before[1:] = time_differences > typical_step * max_gap_factor

    event_rows = []
    run_start = None

    def append_event(run_end):
        number_of_windows = run_end - run_start
        if number_of_windows < min_consecutive_windows:
            return

        event_scores = anomaly_scores[run_start:run_end]
        event_feature_errors = feature_errors[run_start:run_end].mean(axis=0)
        total_feature_error = event_feature_errors.sum()
        contributions_pct = (
            event_feature_errors / total_feature_error * 100
            if total_feature_error > 0
            else np.zeros(len(feature_names))
        )
        top_indices = np.argsort(contributions_pct, kind="stable")[::-1][:3]
        top_features = {}
        for rank, feature_index in enumerate(top_indices, start=1):
            top_features[f"top_feature_{rank}"] = feature_names[feature_index]
            top_features[f"top_feature_{rank}_pct"] = round(
                float(contributions_pct[feature_index]),
                1,
            )

        max_score = float(event_scores.max())
        event = {
            "event_id": f"EVT-{len(event_rows) + 1:03d}",
            "start_time": window_start_times.iloc[run_start],
            "first_exceedance_time": timestamps.iloc[run_start],
            "confirmation_time": timestamps.iloc[
                run_start + min_consecutive_windows - 1
            ],
            "end_time": timestamps.iloc[run_end - 1],
            "duration": (
                timestamps.iloc[run_end - 1] - window_start_times.iloc[run_start]
            ).total_seconds() / 60,
            "number_of_windows": number_of_windows,
            "max_anomaly_score": max_score,
            "mean_anomaly_score": float(event_scores.mean()),
            "threshold_T1": threshold_t1,
            "severity": "high" if max_score > threshold_t2 else "medium",
        }
        event.update(top_features)
        event_rows.append(event)

    for index in range(len(anomaly_scores) + 1):
        is_anomalous = (
            index < len(anomaly_scores)
            and anomaly_scores[index] > threshold_t1
        )
        if index < len(anomaly_scores) and break_before[index]:
            if run_start is not None:
                append_event(index)
                run_start = None

        if is_anomalous and run_start is None:
            run_start = index
        elif not is_anomalous and run_start is not None:
            append_event(index)
            run_start = None

    return pd.DataFrame(event_rows, columns=EVENT_COLUMNS), threshold_t2
