import math

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "cpu",
    "memory",
    "traffic_in",
    "traffic_out",
    "packets_in",
    "packets_out",
    "active_sessions",
    "new_sessions",
    "errors",
    "drops",
    "vpn_state",
    "firewall_events",
    "ips_events",
]

CONTINUOUS_FEATURES = [
    "cpu",
    "memory",
    "traffic_in",
    "traffic_out",
    "packets_in",
    "packets_out",
]
COUNT_FEATURES = [
    "active_sessions",
    "new_sessions",
    "errors",
    "drops",
    "firewall_events",
    "ips_events",
]
MAX_INTERPOLATION_GAP = 2
MAX_TIME_GAP_FACTOR = 3.0


def _validate_gap_limit(max_missing_gap):
    if (
        isinstance(max_missing_gap, (bool, np.bool_))
        or not isinstance(max_missing_gap, (int, np.integer))
        or max_missing_gap < 0
    ):
        raise ValueError("max_missing_gap должен быть целым числом не меньше нуля")


def _device_groups(data):
    if "device_id" in data.columns:
        return data.groupby("device_id", sort=False, dropna=False)
    return [(None, data)]


def prepare_data(data, max_missing_gap=MAX_INTERPOLATION_GAP):
    """Проверяет телеметрию и интерполирует только короткие непрерывные пропуски."""
    _validate_gap_limit(max_missing_gap)
    required_columns = ["timestamp", *FEATURES]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(
            "Отсутствуют обязательные столбцы: " + ", ".join(missing_columns)
        )

    data = data.copy().reset_index(drop=True)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    invalid_timestamps = int(data["timestamp"].isna().sum())
    if invalid_timestamps:
        raise ValueError(f"Некорректных timestamp: {invalid_timestamps}")

    if "device_id" in data:
        if data["device_id"].isna().any():
            raise ValueError("Столбец device_id содержит пустые значения")
        data["device_id"] = data["device_id"].astype(str).str.strip()
        if data["device_id"].eq("").any():
            raise ValueError("Столбец device_id содержит пустые значения")
        if data["device_id"].str.len().gt(128).any():
            raise ValueError("Длина device_id не должна превышать 128 символов")
        duplicate_mask = data.duplicated(["device_id", "timestamp"], keep=False)
    else:
        duplicate_mask = data.duplicated(["timestamp"], keep=False)
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count:
        raise ValueError(
            "Обнаружены повторяющиеся timestamp в пределах одного устройства "
            f"({duplicate_count} строк). Устраните дубликаты явно."
        )

    unsorted_devices = []
    for device_id, group in _device_groups(data):
        if not group["timestamp"].is_monotonic_increasing:
            unsorted_devices.append(device_id if device_id is not None else "один ряд")

    non_numeric = {}
    infinite_values = {}
    for feature in FEATURES:
        original = data[feature]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid_mask = original.notna() & numeric.isna()
        if invalid_mask.any():
            non_numeric[feature] = int(invalid_mask.sum())
        numeric_array = numeric.to_numpy(dtype=float, na_value=np.nan)
        infinity_mask = np.isinf(numeric_array)
        if infinity_mask.any():
            infinite_values[feature] = int(infinity_mask.sum())
        data[feature] = numeric.replace([np.inf, -np.inf], np.nan)

    if non_numeric:
        details = ", ".join(f"{name}: {count}" for name, count in non_numeric.items())
        raise ValueError(f"Нечисловые значения признаков ({details})")
    if infinite_values:
        details = ", ".join(
            f"{name}: {count}" for name, count in infinite_values.items()
        )
        raise ValueError(f"Значения inf/-inf в признаках ({details})")

    invalid_ranges = {}
    for feature in (
        "traffic_in",
        "traffic_out",
        "packets_in",
        "packets_out",
    ):
        invalid = data[feature].notna() & (data[feature] < 0)
        if invalid.any():
            invalid_ranges[feature] = int(invalid.sum())
    for feature in ("cpu", "memory"):
        invalid = data[feature].notna() & ~data[feature].between(0, 100)
        if invalid.any():
            invalid_ranges[feature] = int(invalid.sum())
    invalid_vpn = data["vpn_state"].notna() & ~data["vpn_state"].isin((0, 1))
    if invalid_vpn.any():
        invalid_ranges["vpn_state"] = int(invalid_vpn.sum())
    for feature in COUNT_FEATURES:
        invalid = data[feature].notna() & (data[feature] < 0)
        if invalid.any():
            invalid_ranges[feature] = int(invalid.sum())
    if invalid_ranges:
        details = ", ".join(
            f"{name}: {count}" for name, count in invalid_ranges.items()
        )
        raise ValueError(f"Значения вне допустимых физических диапазонов ({details})")

    missing_before = {
        feature: int(data[feature].isna().sum()) for feature in FEATURES
    }
    if "device_id" in data:
        missing_by_device = {
            str(device_id): int(group[FEATURES].isna().sum().sum())
            for device_id, group in data.groupby("device_id", sort=False)
        }
    else:
        missing_by_device = {"device_01": sum(missing_before.values())}
    missing_locations = {}
    for feature in FEATURES:
        missing_rows = data.index[data[feature].isna()]
        missing_locations[feature] = [
            {
                "row": int(data.index.get_loc(row)),
                "timestamp": data.at[row, "timestamp"].isoformat(),
                "device_id": (
                    data.at[row, "device_id"] if "device_id" in data else None
                ),
            }
            for row in missing_rows[:100]
        ]

    sort_columns = ["timestamp"]
    if "device_id" in data:
        sort_columns = ["device_id", "timestamp"]
    data = data.sort_values(sort_columns, kind="stable").copy()

    segment_ids = pd.Series(index=data.index, dtype="int64")
    next_segment_id = 0
    for _, group in _device_groups(data):
        differences = group["timestamp"].diff().dt.total_seconds()
        positive_differences = differences[differences > 0]
        cadence = positive_differences.median() if not positive_differences.empty else None
        starts_new_segment = differences.isna()
        if cadence is not None:
            starts_new_segment |= differences > cadence * MAX_TIME_GAP_FACTOR
        group_segments = starts_new_segment.cumsum()
        for segment in group_segments.unique():
            segment_ids.loc[group_segments.index[group_segments == segment]] = (
                next_segment_id
            )
            next_segment_id += 1
    data["_preprocessing_segment"] = segment_ids.astype("int64")

    imputed_values = {feature: 0 for feature in FEATURES}
    for feature in CONTINUOUS_FEATURES:
        if max_missing_gap == 0:
            continue
        for _, group in data.groupby("_preprocessing_segment", sort=False):
            values = group[feature].copy()
            missing = values.isna()
            run_ids = missing.ne(missing.shift(fill_value=False)).cumsum()
            for _, run in values[missing].groupby(run_ids[missing]):
                if len(run) > max_missing_gap:
                    continue
                first_position = group.index.get_loc(run.index[0])
                last_position = group.index.get_loc(run.index[-1])
                if first_position == 0 or last_position == len(group) - 1:
                    continue
                left_value = values.iloc[first_position - 1]
                right_value = values.iloc[last_position + 1]
                if pd.isna(left_value) or pd.isna(right_value):
                    continue
                interpolated = np.linspace(
                    left_value,
                    right_value,
                    len(run) + 2,
                )[1:-1]
                data.loc[run.index, feature] = interpolated
                imputed_values[feature] += len(run)

    remaining_missing = {
        feature: int(data[feature].isna().sum()) for feature in FEATURES
    }
    data = data.drop(columns="_preprocessing_segment").reset_index(drop=True)
    data.attrs["quality_report"] = {
        "row_count": len(data),
        "feature_count": len(FEATURES),
        "missing_values_before": missing_before,
        "missing_values_by_device": missing_by_device,
        "missing_values_after": remaining_missing,
        "imputed_values": imputed_values,
        "missing_locations": missing_locations,
        "duplicate_timestamp_rows": duplicate_count,
        "unsorted_devices": unsorted_devices,
        "max_missing_gap": max_missing_gap,
        "max_time_gap_factor": MAX_TIME_GAP_FACTOR,
    }
    return data


def split_data(data, train_fraction=0.6, validation_fraction=0.1):
    """Разделяет каждый временной ряд по времени, не перемешивая строки."""
    try:
        train_fraction = float(train_fraction)
        validation_fraction = float(validation_fraction)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("Доли train и validation должны быть числами") from error

    if not math.isfinite(train_fraction) or not 0 < train_fraction < 1:
        raise ValueError("train_fraction должна быть между 0 и 1")
    if (
        not math.isfinite(validation_fraction)
        or not 0 <= validation_fraction < 1
    ):
        raise ValueError("validation_fraction должна быть от 0 включительно до 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Сумма долей train и validation должна быть меньше 1")

    data = data.copy()
    if "device_id" in data:
        data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
        if data["timestamp"].isna().any():
            raise ValueError("timestamp содержит некорректные значения")
        if data.duplicated(["device_id", "timestamp"]).any():
            raise ValueError("Повторяющиеся timestamp в пределах устройства")
        data = data.sort_values(["device_id", "timestamp"], kind="stable")
        parts = [[], [], []]
        for _, group in data.groupby("device_id", sort=False):
            train_end = int(len(group) * train_fraction)
            validation_end = train_end + int(len(group) * validation_fraction)
            for target, subset in zip(
                parts,
                (
                    group.iloc[:train_end],
                    group.iloc[train_end:validation_end],
                    group.iloc[validation_end:],
                ),
            ):
                target.append(subset)
        return tuple(
            pd.concat(part, axis=0).sort_values(
                ["device_id", "timestamp"], kind="stable"
            ).copy()
            if part
            else data.iloc[0:0].copy()
            for part in parts
        )

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    if data["timestamp"].isna().any():
        raise ValueError("timestamp содержит некорректные значения")
    if data["timestamp"].duplicated().any():
        raise ValueError("Обнаружены повторяющиеся timestamp")
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)

    train_end = int(len(data) * train_fraction)
    validation_end = train_end + int(len(data) * validation_fraction)

    return (
        data.iloc[:train_end].copy(),
        data.iloc[train_end:validation_end].copy(),
        data.iloc[validation_end:].copy(),
    )


def fit_scaler(train_data):
    valid_rows = train_data[FEATURES].notna().all(axis=1)
    if not valid_rows.any():
        raise ValueError("В train нет полностью валидных строк для обучения scaler")
    scaler = StandardScaler()
    scaler.fit(train_data.loc[valid_rows, FEATURES])
    return scaler


def scale_data(data, scaler):
    valid_rows = data[FEATURES].notna().all(axis=1)
    scaled = np.full((len(data), len(FEATURES)), np.nan, dtype=float)
    if valid_rows.any():
        scaled[valid_rows.to_numpy()] = scaler.transform(
            data.loc[valid_rows, FEATURES]
        )
    return scaled
