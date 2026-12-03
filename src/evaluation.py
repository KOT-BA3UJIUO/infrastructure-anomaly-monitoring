"""Episode metrics with deterministic one-to-one temporal-overlap matching."""

import numpy as np
import pandas as pd


EPISODE_COLUMNS = [
    "episode_id",
    "device_id",
    "scenario",
    "start_time",
    "end_time",
]


def extract_true_episodes(
    timestamps,
    labels,
    device_ids=None,
    scenario_ids=None,
    max_gap_factor=3.0,
):
    """Extracts contiguous labeled episodes, splitting at gaps/devices/scenarios."""
    timestamps = pd.to_datetime(pd.Series(timestamps), errors="coerce").reset_index(
        drop=True
    )
    labels = np.asarray(labels)
    if timestamps.isna().any() or labels.ndim != 1 or len(labels) != len(timestamps):
        raise ValueError("timestamps и labels должны быть корректными векторами одной длины")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels должны содержать только значения 0 и 1")
    if (
        isinstance(max_gap_factor, (bool, np.bool_))
        or not isinstance(max_gap_factor, (int, float, np.number))
        or not np.isfinite(max_gap_factor)
        or max_gap_factor <= 1
    ):
        raise ValueError("max_gap_factor должен быть конечным числом больше 1")

    if device_ids is None:
        devices = np.full(len(timestamps), "device_01", dtype=object)
    else:
        devices = np.asarray(device_ids, dtype=object)
        if devices.shape != (len(timestamps),) or pd.isna(devices).any():
            raise ValueError("device_ids должен соответствовать timestamps без пропусков")
    if scenario_ids is None:
        scenarios = np.full(len(timestamps), "unknown", dtype=object)
    else:
        scenarios = np.asarray(scenario_ids, dtype=object)
        if scenarios.shape != (len(timestamps),) or pd.isna(scenarios).any():
            raise ValueError("scenario_ids должен соответствовать timestamps без пропусков")

    rows = []
    for device_id in pd.unique(devices):
        indices = np.flatnonzero(devices == device_id)
        indices = indices[np.argsort(timestamps.iloc[indices].to_numpy(), kind="stable")]
        device_times = timestamps.iloc[indices]
        if device_times.duplicated().any():
            raise ValueError(f"Дублирующиеся timestamp устройства {device_id}")
        steps = device_times.diff().dt.total_seconds().to_numpy()[1:]
        if (steps <= 0).any():
            raise ValueError("timestamp должны возрастать внутри каждого устройства")
        cadence = float(np.quantile(steps, 0.25)) if len(steps) else None
        run_start = None
        for position, row_index in enumerate(indices):
            anomalous = labels[row_index] == 1
            separated = False
            if position and cadence is not None:
                step = (
                    timestamps.iloc[row_index] - timestamps.iloc[indices[position - 1]]
                ).total_seconds()
                separated = step > cadence * max_gap_factor
            scenario_changed = (
                position > 0
                and scenarios[row_index] != scenarios[indices[position - 1]]
            )
            if run_start is not None and (separated or scenario_changed or not anomalous):
                last_index = indices[position - 1]
                rows.append(
                    {
                        "episode_id": f"TRUE-{len(rows) + 1:03d}",
                        "device_id": str(device_id),
                        "scenario": str(scenarios[run_start]),
                        "start_time": timestamps.iloc[run_start],
                        "end_time": timestamps.iloc[last_index],
                    }
                )
                run_start = None
            if anomalous and run_start is None:
                run_start = row_index
        if run_start is not None:
            last_index = indices[-1]
            rows.append(
                {
                    "episode_id": f"TRUE-{len(rows) + 1:03d}",
                    "device_id": str(device_id),
                    "scenario": str(scenarios[run_start]),
                    "start_time": timestamps.iloc[run_start],
                    "end_time": timestamps.iloc[last_index],
                }
            )
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


def evaluate_event_episodes(
    true_episodes,
    detected_events,
    evaluation_start=None,
    evaluation_end=None,
):
    """Match one-to-one on same-device interval overlap.

    Candidate overlaps are ranked by overlap duration (descending), then by
    input order. Each true episode and detected event can be matched once.
    Confirmation delay is max(0, confirmation_time - true episode start).
    """
    true_episodes = true_episodes.copy().reset_index(drop=True)
    detected_events = detected_events.copy().reset_index(drop=True)
    if not {"start_time", "end_time"}.issubset(true_episodes.columns):
        raise ValueError("true_episodes должны содержать start_time и end_time")
    if not {"start_time", "end_time"}.issubset(detected_events.columns):
        raise ValueError("detected_events должны содержать start_time и end_time")
    if "episode_id" not in true_episodes:
        true_episodes["episode_id"] = [
            f"TRUE-{index + 1:03d}" for index in range(len(true_episodes))
        ]
    if "scenario" not in true_episodes:
        true_episodes["scenario"] = "unknown"
    matches = []
    candidates = []

    def device_of(row):
        return str(row.get("device_id", "device_01"))

    for true_index, true_event in true_episodes.iterrows():
        true_start = pd.Timestamp(true_event["start_time"])
        true_end = pd.Timestamp(true_event["end_time"])
        for event_index, event in detected_events.iterrows():
            if device_of(true_event) != device_of(event):
                continue
            event_start = pd.Timestamp(event["start_time"])
            event_end = pd.Timestamp(event["end_time"])
            overlap_start = max(true_start, event_start)
            overlap_end = min(true_end, event_end)
            overlap_seconds = (overlap_end - overlap_start).total_seconds()
            if overlap_seconds >= 0:
                candidates.append(
                    (-overlap_seconds, true_index, event_index, true_start)
                )

    matched_true = set()
    matched_events = set()
    for _, true_index, event_index, true_start in sorted(candidates):
        if true_index in matched_true or event_index in matched_events:
            continue
        event = detected_events.iloc[event_index]
        confirmation = pd.Timestamp(
            event.get(
                "confirmation_time",
                event.get("first_exceedance_time", event["end_time"]),
            )
        )
        delay = max(0.0, (confirmation - true_start).total_seconds())
        matches.append(
            {
                "episode_id": true_episodes.iloc[true_index].get(
                    "episode_id", str(true_index)
                ),
                "event_id": event.get("event_id", str(event_index)),
                "detection_delay_seconds": delay,
            }
        )
        matched_true.add(true_index)
        matched_events.add(event_index)

    delays = [match["detection_delay_seconds"] for match in matches]
    summary = {
        "true_episodes": len(true_episodes),
        "detected_episodes": len(matched_true),
        "missed_episodes": len(true_episodes) - len(matched_true),
        "false_events": len(detected_events) - len(matched_events),
        "mean_detection_delay_seconds": float(np.mean(delays)) if delays else None,
    }

    scenarios = true_episodes["scenario"].astype(str).unique().tolist()
    scenario_rows = []
    for scenario in scenarios:
        episode_indices = set(
            true_episodes.index[true_episodes["scenario"].astype(str) == scenario]
        )
        scenario_episode_ids = set(
            true_episodes.loc[list(episode_indices), "episode_id"].tolist()
        )
        scenario_matches = [
            match for match in matches
            if match["episode_id"] in scenario_episode_ids
        ]
        scenario_rows.append(
            {
                "scenario": scenario,
                "true_episodes": len(episode_indices),
                "detected_episodes": len(scenario_matches),
                "missed_episodes": len(episode_indices) - len(scenario_matches),
                "mean_detection_delay_seconds": (
                    float(np.mean([
                        match["detection_delay_seconds"]
                        for match in scenario_matches
                    ]))
                    if scenario_matches
                    else None
                ),
            }
        )
    return summary, pd.DataFrame(scenario_rows), pd.DataFrame(matches)
