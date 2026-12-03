import numpy as np
import pandas as pd


def _validate_window_size(window_size):
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or window_size < 1
    ):
        raise ValueError("window_size должен быть положительным целым числом")


def _validate_indices(indices, row_count, window_size, data_name):
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError("indices должен быть одномерным массивом целых чисел")
    if indices.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("indices должен быть одномерным массивом целых чисел")
    if ((indices < 0) | (indices + window_size > row_count)).any():
        raise ValueError(f"indices содержит границы вне массива {data_name}")
    return indices.astype(np.int64, copy=False)


def create_window_indices(
    row_count,
    window_size=30,
    timestamps=None,
    device_ids=None,
    valid_rows=None,
    max_gap_factor=3.0,
):
    """Возвращает начала окон без пропусков, разрывов времени и смены устройства."""
    _validate_window_size(window_size)
    if (
        isinstance(row_count, (bool, np.bool_))
        or not isinstance(row_count, (int, np.integer))
        or row_count < 0
    ):
        raise ValueError("row_count должен быть целым числом не меньше нуля")
    if (
        isinstance(max_gap_factor, (bool, np.bool_))
        or not isinstance(max_gap_factor, (int, float, np.number))
        or not np.isfinite(max_gap_factor)
        or max_gap_factor <= 1
    ):
        raise ValueError("max_gap_factor должен быть конечным числом больше 1")
    if timestamps is not None and len(timestamps) != row_count:
        raise ValueError("Число timestamps должно совпадать с числом строк")
    if device_ids is not None and len(device_ids) != row_count:
        raise ValueError("Число device_ids должно совпадать с числом строк")

    if valid_rows is None:
        valid = np.ones(row_count, dtype=bool)
    else:
        valid = np.asarray(valid_rows, dtype=bool)
        if valid.shape != (row_count,):
            raise ValueError("valid_rows должен содержать одно значение на строку")

    if row_count < window_size:
        return np.empty(0, dtype=np.int64)

    edge_valid = np.ones(max(0, row_count - 1), dtype=bool)
    if device_ids is not None:
        devices = np.asarray(device_ids)
        edge_valid &= devices[:-1] == devices[1:]

    if timestamps is not None and row_count > 1:
        parsed_times = pd.to_datetime(pd.Series(timestamps), errors="coerce")
        if parsed_times.isna().any():
            raise ValueError("timestamps содержат некорректные значения")
        if device_ids is None:
            device_groups = [np.arange(row_count)]
        else:
            devices = np.asarray(device_ids)
            device_groups = []
            start = 0
            while start < row_count:
                end = start + 1
                while end < row_count and devices[end] == devices[start]:
                    end += 1
                device_groups.append(np.arange(start, end))
                start = end

        for indices in device_groups:
            if len(indices) < 2:
                continue
            group_differences = (
                parsed_times.iloc[indices]
                .diff()
                .dt.total_seconds()
                .to_numpy()[1:]
            )
            if (group_differences <= 0).any():
                raise ValueError("timestamps должны возрастать внутри каждого устройства")
            cadence = float(np.quantile(group_differences, 0.25))
            if not np.isfinite(cadence) or cadence <= 0:
                raise ValueError("Не удалось определить шаг временного ряда")
            local_edges = group_differences <= cadence * max_gap_factor
            edge_valid[indices[0]:indices[-1]] &= local_edges

    starts = []
    for start in range(row_count - window_size + 1):
        end = start + window_size
        if not valid[start:end].all():
            continue
        if not edge_valid[start:end - 1].all():
            continue
        starts.append(start)
    return np.asarray(starts, dtype=np.int64)


def create_windows(data, window_size=30, indices=None):
    """Формирует перекрывающиеся окна формы [число окон, длина, признаки]."""
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data должен быть двумерным массивом [строки, признаки]")
    _validate_window_size(window_size)
    if indices is None:
        indices = np.arange(max(0, len(data) - window_size + 1), dtype=np.int64)
    else:
        indices = _validate_indices(indices, len(data), window_size, "data")

    if len(indices) == 0:
        return np.empty((0, window_size, data.shape[1]), dtype=data.dtype)
    return np.stack([data[start:start + window_size] for start in indices])


def create_label_windows(labels, window_size=30, indices=None):
    """Помечает окно как аномальное, если в нём есть хотя бы одна метка 1."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels должен быть одномерным массивом")
    _validate_window_size(window_size)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels должны содержать только значения 0 и 1")
    if indices is None:
        indices = np.arange(max(0, len(labels) - window_size + 1), dtype=np.int64)
    else:
        indices = _validate_indices(indices, len(labels), window_size, "labels")

    return np.fromiter(
        (
            int(np.any(labels[start:start + window_size] == 1))
            for start in indices
        ),
        dtype=np.int8,
        count=len(indices),
    )
