import hashlib
import json
import math
from io import BytesIO
from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow.keras.models import load_model

from src.artifacts import validate_artifact_bundle
from src.event_generator import generate_events
from src.event_export import serialize_event_exports
from src.preprocessing import FEATURES, prepare_data
from src.inference import run_inference


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "lstm_autoencoder.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.pkl"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "threshold.json"
MODEL_CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"
DEFAULT_DEVICE_ID = "device_01"
MAX_UPLOAD_SIZE_MB = 50
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
FEATURE_LABELS = {
    "cpu": "Загрузка процессора (cpu)",
    "memory": "Оперативная память (memory)",
    "traffic_in": "Входящий трафик (traffic_in)",
    "traffic_out": "Исходящий трафик (traffic_out)",
    "packets_in": "Входящие пакеты (packets_in)",
    "packets_out": "Исходящие пакеты (packets_out)",
    "active_sessions": "Активные сессии (active_sessions)",
    "new_sessions": "Новые сессии (new_sessions)",
    "errors": "Ошибки (errors)",
    "drops": "Отброшенные пакеты (drops)",
    "vpn_state": "Состояние VPN (vpn_state)",
    "firewall_events": "События межсетевого экрана (firewall_events)",
    "ips_events": "События IPS (ips_events)",
}


st.set_page_config(
    page_title="Аналитический модуль мониторинга",
    layout="wide",
)


st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }
    [data-testid="stAppViewContainer"] {
        background-color: #0f131a;
        color: #e6edf3;
    }
    .block-container {
        max-width: 1500px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        background-color: #141b26;
        border-right: 1px solid #293548;
    }
    [data-testid="stMetric"] {
        background-color: #18212e;
        border: 1px solid #293548;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }
    [data-testid="stTabs"] [role="tab"] {
        padding: 0.65rem 1rem;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #293548;
        border-radius: 8px;
    }
    div[data-testid="stExpander"] {
        border: 1px solid #293548;
        border-radius: 8px;
    }
    .stButton button {
        border-radius: 6px;
    }
    [data-testid="stPlotlyChart"] {
        width: 100%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_threshold_config():
    try:
        with THRESHOLD_PATH.open("r", encoding="utf-8") as threshold_file:
            config = json.load(threshold_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Не удалось прочитать threshold.json: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("threshold.json должен содержать JSON-объект")
    try:
        threshold = float(config["threshold"])
        window_size = int(config["window_size"])
        multiplier = float(config.get("T2_multiplier", 2.0))
        k = int(config.get("k", 3))
    except (KeyError, OverflowError, TypeError, ValueError) as error:
        raise ValueError("threshold.json содержит некорректные параметры") from error
    if (
        not math.isfinite(threshold)
        or threshold < 0
        or isinstance(config["window_size"], bool)
        or window_size < 1
        or not math.isfinite(multiplier)
        or multiplier <= 0
        or isinstance(config.get("k", 3), bool)
        or k < 1
    ):
        raise ValueError("threshold.json содержит недопустимые параметры")
    config.update(
        threshold=threshold,
        window_size=window_size,
        T2_multiplier=multiplier,
        k=k,
    )
    return config


@st.cache_resource
def load_artifacts(model_mtime_ns, scaler_mtime_ns):
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def load_model_config():
    try:
        config, _ = validate_artifact_bundle(MODEL_PATH.parent)
    except (OSError, ValueError) as error:
        raise ValueError(f"Комплект модели некорректен: {error}") from error
    if config.get("features") != FEATURES:
        raise ValueError("FEATURES в model_config.json не совпадают с проектом")
    if config.get("window_size") != 30 or config.get("input_shape") != [30, 13]:
        raise ValueError("Размерность модели в model_config.json несовместима")
    return config


def inspect_csv(file_bytes, window_size):
    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise ValueError(
            "Размер CSV превышает допустимый предел "
            f"{MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} МБ"
        )
    try:
        data = pd.read_csv(BytesIO(file_bytes))
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        raise ValueError(f"Не удалось прочитать CSV: {error}") from error

    required_columns = ["timestamp", *FEATURES]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(
            "В CSV отсутствуют обязательные столбцы: "
            + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("CSV не содержит строк данных")

    if len(data) < window_size:
        raise ValueError(
            f"Для анализа нужно не менее {window_size} строк; в файле {len(data)}"
        )

    data = prepare_data(data)
    if data[FEATURES].isna().all().any():
        empty_features = data[FEATURES].columns[data[FEATURES].isna().all()].tolist()
        raise ValueError("Полностью пустые признаки: " + ", ".join(empty_features))
    quality_report = data.attrs.get("quality_report", {})
    time_differences = []
    time_gap_count = 0
    for _, group in (
        data.groupby("device_id", sort=False)
        if "device_id" in data
        else [(None, data)]
    ):
        differences = group["timestamp"].diff().dt.total_seconds().dropna()
        positive = differences[differences > 0]
        if not positive.empty:
            cadence = float(positive.quantile(0.25))
            time_differences.extend(positive.tolist())
            time_gap_count += int((positive > cadence * 3).sum())
    approximate_step = (
        float(np.median(time_differences))
        if time_differences
        else None
    )

    quality = {
        "row_count": len(data),
        "feature_count": len(FEATURES),
        "duplicate_rows": int(data.duplicated().sum()),
        "missing_values": sum(quality_report.get("missing_values_before", {}).values()),
        "missing_values_by_device": quality_report.get(
            "missing_values_by_device", {}
        ),
        "remaining_missing_values": sum(
            quality_report.get("missing_values_after", {}).values()
        ),
        "imputed_values": sum(quality_report.get("imputed_values", {}).values()),
        "missing_locations": quality_report.get("missing_locations", {}),
        "duplicate_timestamps": quality_report.get("duplicate_timestamp_rows", 0),
        "time_gap_count": time_gap_count,
        "unsorted_devices": quality_report.get("unsorted_devices", []),
        "infinity_values": 0,
        "non_numeric_values": 0,
        "time_start": data["timestamp"].min(),
        "time_end": data["timestamp"].max(),
        "labelled_anomaly_rows": (
            int(pd.to_numeric(data["is_anomaly"], errors="coerce").fillna(0).sum())
            if "is_anomaly" in data
            else None
        ),
        "anomaly_scenarios": (
            data.loc[
                pd.to_numeric(data["is_anomaly"], errors="coerce").fillna(0).gt(0),
                "anomaly_scenario",
            ].value_counts().to_dict()
            if "is_anomaly" in data and "anomaly_scenario" in data
            else {}
        ),
        "approximate_step_seconds": approximate_step,
        "excluded_windows": 0,
    }
    return data, quality


def run_analysis(data, quality, threshold_config, model_config=None):
    model_mtime_ns = MODEL_PATH.stat().st_mtime_ns
    scaler_mtime_ns = SCALER_PATH.stat().st_mtime_ns
    model, scaler = load_artifacts(model_mtime_ns, scaler_mtime_ns)
    st.session_state["artifacts_loaded_mtime"] = (
        model_mtime_ns,
        scaler_mtime_ns,
    )
    if model_config is None:
        model_config = load_model_config()
    window_size = int(threshold_config["window_size"])
    threshold_t1 = float(threshold_config["threshold"])
    t2_multiplier = float(threshold_config.get("T2_multiplier", 2.0))
    min_consecutive_windows = int(threshold_config.get("k", 3))
    threshold_t2 = threshold_t1 * t2_multiplier
    if model_config.get("features") != FEATURES:
        raise ValueError("Порядок признаков модели несовместим с загруженным файлом")
    if model_config.get("window_size") != window_size:
        raise ValueError("Размер окна threshold.json и model_config.json различается")
    stored_threshold = model_config.get("threshold", {}).get("T1")
    if stored_threshold is not None and not np.isclose(
        float(stored_threshold),
        threshold_t1,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError("T1 в threshold.json и model_config.json различается")

    if getattr(scaler, "n_features_in_", len(FEATURES)) != len(FEATURES):
        raise ValueError("Число признаков в scaler не совпадает с текущей схемой")
    scaler_features = getattr(scaler, "feature_names_in_", None)
    if scaler_features is not None and list(scaler_features) != FEATURES:
        raise ValueError("Порядок признаков scaler не совпадает с текущей схемой")
    model_shape = model.input_shape
    if (
        len(model_shape) != 3
        or model_shape[1] != window_size
        or model_shape[2] != len(FEATURES)
    ):
        raise ValueError("Размерность модели не совместима с окном и признаками")

    inference = run_inference(data, model, scaler, window_size)
    window_starts = inference["window_starts"]
    windows = inference["windows"]
    reconstructed = inference["reconstructed"]
    feature_errors = inference["feature_errors"]
    anomaly_scores = inference["anomaly_scores"]
    window_timestamps = inference["window_timestamps"]
    window_start_timestamps = inference["window_start_timestamps"]
    window_devices = inference["window_devices"]
    scaled_data = inference["scaled_data"]
    if len(windows) == 0:
        raise ValueError("Недостаточно данных для формирования временных окон")
    quality["excluded_windows"] = (
        max(0, len(data) - window_size + 1) - len(window_starts)
    )
    training_interval = model_config.get("sampling_interval_seconds")
    current_interval = quality.get("approximate_step_seconds")
    quality["sampling_compatible"] = (
        training_interval is None
        or current_interval is None
        or np.isclose(training_interval, current_interval, rtol=0.1)
    )

    endpoint_indices = window_starts + window_size - 1

    event_parts = []
    for device_id in window_devices.drop_duplicates():
        device_mask = window_devices.eq(device_id).to_numpy()
        device_events, threshold_t2 = generate_events(
            window_timestamps[device_mask].reset_index(drop=True),
            anomaly_scores[device_mask],
            threshold_t1,
            feature_errors[device_mask],
            FEATURES,
            min_consecutive_windows=min_consecutive_windows,
            window_start_times=window_start_timestamps[device_mask].reset_index(
                drop=True
            ),
            t2_multiplier=t2_multiplier,
        )
        if not device_events.empty:
            device_events.insert(1, "device_id", device_id)
            event_parts.append(device_events)
    if event_parts:
        events = pd.concat(event_parts, ignore_index=True)
        events["event_id"] = [
            f"EVT-{index:03d}" for index in range(1, len(events) + 1)
        ]
    else:
        events, threshold_t2 = generate_events(
            [],
            np.array([]),
            threshold_t1,
            np.empty((0, len(FEATURES))),
            FEATURES,
            min_consecutive_windows=min_consecutive_windows,
            t2_multiplier=t2_multiplier,
        )
        events.insert(1, "device_id", pd.Series(dtype=str))

    reconstructed_endpoints = scaler.inverse_transform(reconstructed[:, -1, :])
    original_endpoints = data[FEATURES].iloc[endpoint_indices].reset_index(drop=True)
    reconstructed_endpoints = pd.DataFrame(
        reconstructed_endpoints,
        columns=FEATURES,
    )

    log = [
        f"Данные загружены: {quality['row_count']} наблюдений.",
        f"Структура проверена: {quality['feature_count']} технических признаков.",
        (
            "Предобработка завершена: "
            f"интерполировано значений {quality['imputed_values']}; "
            f"оставлено пропусков {quality['remaining_missing_values']}."
        ),
        (
            f"Временные окна сформированы: {len(windows)}; "
            f"исключено окон {quality['excluded_windows']}."
        ),
        "Нейросетевая реконструкция выполнена.",
        "Ошибка реконструкции MSE рассчитана.",
        f"Событий мониторинга сформировано: {len(events)}.",
        "Анализ завершён.",
    ]

    return {
        "data": data,
        "quality": quality,
        "window_starts": window_starts,
        "windows": windows,
        "reconstructed": reconstructed,
        "original_endpoints": original_endpoints,
        "reconstructed_endpoints": reconstructed_endpoints,
        "feature_errors": feature_errors,
        "anomaly_scores": anomaly_scores,
        "window_timestamps": window_timestamps,
        "window_start_timestamps": window_start_timestamps,
        "window_devices": window_devices,
        "events": events,
        "threshold_t1": threshold_t1,
        "threshold_t2": threshold_t2,
        "t2_multiplier": t2_multiplier,
        "window_size": window_size,
        "k": min_consecutive_windows,
        "model_config": model_config,
        "log": log,
    }


def filter_result_by_device(result, device_id):
    if "device_id" not in result["data"]:
        return result

    window_mask = result["window_devices"].eq(device_id).to_numpy()
    filtered = dict(result)
    for key in (
        "window_starts",
        "windows",
        "reconstructed",
        "feature_errors",
        "anomaly_scores",
        "window_timestamps",
        "window_start_timestamps",
        "window_devices",
    ):
        value = result[key]
        filtered[key] = value[window_mask].reset_index(drop=True) if isinstance(
            value, pd.Series
        ) else value[window_mask]
    filtered["events"] = result["events"].loc[
        result["events"]["device_id"].astype(str) == str(device_id)
    ].reset_index(drop=True)
    filtered["original_endpoints"] = result["original_endpoints"].loc[
        window_mask
    ].reset_index(drop=True)
    filtered["reconstructed_endpoints"] = result[
        "reconstructed_endpoints"
    ].loc[window_mask].reset_index(drop=True)
    filtered["data"] = result["data"].loc[
        result["data"]["device_id"].astype(str) == str(device_id)
    ].reset_index(drop=True)
    filtered["quality"] = dict(result["quality"])
    filtered["quality"]["row_count"] = len(filtered["data"])
    filtered["quality"]["missing_values"] = result["quality"].get(
        "missing_values_by_device", {}
    ).get(str(device_id), 0)
    filtered["quality"]["excluded_windows"] = max(
        0,
        len(filtered["data"]) - result["window_size"] + 1 - len(filtered["windows"]),
    )
    if not filtered["data"].empty:
        filtered["quality"]["time_start"] = filtered["data"]["timestamp"].min()
        filtered["quality"]["time_end"] = filtered["data"]["timestamp"].max()
    return filtered


def display_events(events):
    display_columns = {
        "event_id": "Событие",
        "device_id": "Устройство",
        "start_time": "Начало",
        "first_exceedance_time": "Первое превышение",
        "confirmation_time": "Подтверждение",
        "end_time": "Окончание",
        "duration": "Длительность, мин",
        "max_anomaly_score": "Максимальная ошибка",
        "mean_anomaly_score": "Средняя ошибка",
        "severity": "Выраженность",
        "top_feature_1": "Основной признак",
    }
    displayed = events[list(display_columns)].rename(columns=display_columns)
    displayed["Выраженность"] = displayed["Выраженность"].map(
        {"high": "Высокая", "medium": "Умеренная"}
    )
    displayed["Основной признак"] = displayed["Основной признак"].map(
        lambda value: FEATURE_LABELS.get(value, value)
    )
    for column in (
        "Начало",
        "Первое превышение",
        "Подтверждение",
        "Окончание",
    ):
        displayed[column] = pd.to_datetime(displayed[column]).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    displayed["Длительность, мин"] = displayed["Длительность, мин"].map(
        lambda value: f"{float(value):.0f}" if pd.notna(value) else "—"
    )
    for column in ("Максимальная ошибка", "Средняя ошибка"):
        displayed[column] = displayed[column].map(
            lambda value: f"{float(value):.4f}" if pd.notna(value) else "—"
        )
    return displayed


def event_feature_contributions(result, event):
    event_mask = result["window_timestamps"].between(
        event["first_exceedance_time"],
        event["end_time"],
    )
    if "device_id" in event and "device_id" in result["events"]:
        event_mask &= result["window_devices"].eq(event["device_id"])
    mean_errors = result["feature_errors"][event_mask.to_numpy()].mean(axis=0)
    total_error = mean_errors.sum()
    if total_error == 0:
        contributions = np.zeros(len(FEATURES))
    else:
        contributions = mean_errors / total_error * 100
    return pd.DataFrame({"Признак": FEATURES, "Вклад, %": contributions})


def make_score_figure(
    result,
    selected_event_id=None,
    scale="Линейный",
    time_range="Весь период",
    show_reference=False,
    custom_dates=None,
):
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=result["window_timestamps"],
        y=result["anomaly_scores"],
        mode="lines",
        name="Ошибка реконструкции",
        line={"color": "#38bdf8", "width": 1.8},
        hovertemplate="Время: %{x}<br>Ошибка реконструкции: %{y:.4f}<extra></extra>",
    ))
    figure.add_hline(
        y=result["threshold_t1"],
        line_dash="dash",
        line_color="#d97706",
    )
    figure.add_hline(
        y=result["threshold_t2"],
        line_dash="dot",
        line_color="#b42318",
    )
    figure.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode="lines",
        name=f"Основной порог T1: {result['threshold_t1']:.3f}",
        line={"color": "#d97706", "width": 1.5, "dash": "dash"},
    ))
    figure.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode="lines",
        name=f"Порог выраженной аномалии T2: {result['threshold_t2']:.3f}",
        line={"color": "#b42318", "width": 1.5, "dash": "dot"},
    ))
    if not result["events"].empty:
        figure.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="Подтвержденные события",
            line={"color": "#f59e0b", "width": 8},
        ))

    selected = None
    if selected_event_id is not None:
        selected_rows = result["events"].loc[
            result["events"]["event_id"] == selected_event_id
        ]
        if not selected_rows.empty:
            selected = selected_rows.iloc[0]

    for event in result["events"].itertuples(index=False):
        is_selected = selected is not None and event.event_id == selected_event_id
        is_high = event.severity == "high"
        event_color = "#ef4444" if is_high else "#f59e0b"
        figure.add_vrect(
            x0=event.start_time,
            x1=event.end_time,
            fillcolor=event_color,
            opacity=0.22 if is_selected else 0.12,
            line_width=2 if is_selected else 0,
            line_color=event_color,
        )
        event_mask = result["window_timestamps"].between(
            event.first_exceedance_time,
            event.end_time,
        )
        if "device_id" in result["events"]:
            event_mask &= result["window_devices"].eq(str(event.device_id))
        event_positions = np.flatnonzero(event_mask.to_numpy())
        if event_positions.size:
            peak_position = event_positions[
                np.argmax(result["anomaly_scores"][event_positions])
            ]
            figure.add_trace(go.Scatter(
                x=[result["window_timestamps"].iloc[peak_position]],
                y=[result["anomaly_scores"][peak_position]],
                mode="markers",
                name=f"{event.event_id} · {'высокая' if is_high else 'умеренная'}",
                marker={
                    "color": event_color,
                    "size": 10 if is_selected else 8,
                    "symbol": "diamond",
                    "line": {"color": "#e6edf3", "width": 1 if is_selected else 0},
                },
                customdata=[[
                    event.event_id,
                    event.start_time,
                    event.end_time,
                    "Высокая" if is_high else "Умеренная",
                ]],
                hovertemplate=(
                    "%{customdata[0]}<br>Начало: %{customdata[1]}"
                    "<br>Окончание: %{customdata[2]}"
                    "<br>Выраженность: %{customdata[3]}"
                    "<br>Ошибка реконструкции: %{y:.4f}<extra></extra>"
                ),
                showlegend=False,
            ))

    if (
        show_reference
        and "is_anomaly" in result["data"]
        and result["data"]["is_anomaly"].notna().any()
    ):
        anomaly_values = pd.to_numeric(
            result["data"]["is_anomaly"], errors="coerce"
        ).fillna(0)
        anomaly_mask = anomaly_values.gt(0)
        anomaly_rows = result["data"].loc[anomaly_mask].copy()
        if not anomaly_rows.empty:
            cadence = result["quality"].get("approximate_step_seconds") or 60
            new_episode = (
                anomaly_rows["timestamp"].diff().dt.total_seconds().gt(cadence * 3)
            )
            if "anomaly_scenario" in anomaly_rows:
                new_episode |= anomaly_rows["anomaly_scenario"].ne(
                    anomaly_rows["anomaly_scenario"].shift()
                )
            groups = new_episode.cumsum()
            for _, group in anomaly_rows.groupby(groups):
                figure.add_vrect(
                    x0=group["timestamp"].min(),
                    x1=group["timestamp"].max(),
                    fillcolor="#6366f1",
                    opacity=0.10,
                    line_width=0,
                )
            figure.add_trace(go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name="Эталонная тестовая разметка",
                line={"color": "#6366f1", "width": 8},
            ))

    figure.update_layout(
        height=460,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        hovermode="x unified",
        xaxis_title="Время",
        yaxis_title="Ошибка реконструкции (MSE)",
        yaxis={"type": "log" if scale == "Логарифмический" else "linear"},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        template="plotly_dark",
        paper_bgcolor="#0f131a",
        plot_bgcolor="#141b26",
    )
    figure.update_xaxes(
        tickformat="%d.%m %H:%M",
        hoverformat="%d.%m.%Y %H:%M:%S",
    )
    if time_range == "Выбранное событие" and selected is not None:
        step = result["quality"].get("approximate_step_seconds") or 60
        margin = pd.Timedelta(seconds=step * result["window_size"])
        figure.update_xaxes(
            range=[
                selected["start_time"] - margin,
                selected["end_time"] + margin,
            ]
        )
    elif time_range == "Последние 24 часа":
        end_time = result["data"]["timestamp"].max()
        figure.update_xaxes(range=[end_time - pd.Timedelta(hours=24), end_time])
    elif time_range == "Произвольный период" and custom_dates:
        start_date, end_date = custom_dates
        figure.update_xaxes(
            range=[
                pd.Timestamp(start_date),
                pd.Timestamp(end_date) + pd.Timedelta(days=1),
            ]
        )
    return figure


def make_feature_figure(data, feature, start_time, end_time, margin, severity="medium"):
    chart_data = data.loc[
        data["timestamp"].between(start_time - margin, end_time + margin)
    ]
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=chart_data["timestamp"],
        y=chart_data[feature],
        mode="lines",
        name=feature,
        line={"color": "#2dd4bf", "width": 1.7},
        hovertemplate="Время: %{x}<br>Значение: %{y:.3f}<extra></extra>",
    ))
    figure.add_vrect(
        x0=start_time,
        x1=end_time,
        fillcolor="#ef4444" if severity == "high" else "#f59e0b",
        opacity=0.12,
        line_width=0,
    )
    severity_color = "#ef4444" if severity == "high" else "#f59e0b"
    figure.add_vline(x=start_time, line_dash="dash", line_color=severity_color)
    figure.add_vline(x=end_time, line_dash="dash", line_color=severity_color)
    figure.update_layout(
        height=300,
        margin={"l": 15, "r": 15, "t": 35, "b": 15},
        title=feature,
        xaxis_title="Время",
        yaxis_title="Значение",
        hovermode="x unified",
        template="plotly_dark",
        paper_bgcolor="#0f131a",
        plot_bgcolor="#141b26",
    )
    figure.update_xaxes(
        tickformat="%d.%m %H:%M",
        hoverformat="%d.%m.%Y %H:%M:%S",
    )
    return figure


def make_reconstruction_figure(result, event, feature, contribution_pct, margin):
    timestamps = result["window_timestamps"]
    chart_mask = timestamps.between(
        event["start_time"] - margin,
        event["end_time"] + margin,
    )
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=timestamps[chart_mask],
        y=result["original_endpoints"].loc[chart_mask, feature],
        mode="lines",
        name="Исходные значения",
        line={"color": "#38bdf8", "width": 1.8},
        hovertemplate="Время: %{x}<br>Исходное: %{y:.3f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=timestamps[chart_mask],
        y=result["reconstructed_endpoints"].loc[chart_mask, feature],
        mode="lines",
        name="Реконструкция модели",
        line={"color": "#f59e0b", "width": 1.8, "dash": "dash"},
        hovertemplate="Время: %{x}<br>Реконструкция: %{y:.3f}<extra></extra>",
    ))
    figure.add_vrect(
        x0=event["start_time"],
        x1=event["end_time"],
        fillcolor="#ef4444" if event["severity"] == "high" else "#f59e0b",
        opacity=0.10,
        line_width=0,
    )
    figure.update_layout(
        height=360,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        title=f"{feature} · вклад {contribution_pct:.1f}%",
        xaxis_title="Время",
        yaxis_title="Значение в исходных единицах",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
        template="plotly_dark",
        paper_bgcolor="#0f131a",
        plot_bgcolor="#141b26",
    )
    figure.update_xaxes(
        tickformat="%d.%m %H:%M",
        hoverformat="%d.%m.%Y %H:%M:%S",
    )
    return figure


st.title("Аналитический модуль мониторинга угроз безопасности")
st.subheader(
    "Анализ многомерной телеметрии на основе LSTM-автоэнкодера "
    "с выявлением аномальных состояний."
)
st.caption(
    "Anomaly score характеризует степень отклонения данных от нормального "
    "профиля и не является вероятностью атаки."
)

try:
    threshold_config = load_threshold_config()
    sidebar_error = None
except (OSError, ValueError) as error:
    threshold_config = None
    sidebar_error = str(error)
try:
    model_config = load_model_config()
    model_config_error = None
except ValueError as error:
    model_config = None
    model_config_error = str(error)

with st.sidebar:
    st.header("Параметры анализа")
    uploaded_file = st.file_uploader(
        "Загрузить CSV",
        type=["csv"],
        max_upload_size=MAX_UPLOAD_SIZE_MB,
    )
    uploaded_hash = (
        hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        if uploaded_file is not None
        else None
    )
    previous_upload_hash = st.session_state.get("active_upload_hash")
    if uploaded_hash != previous_upload_hash:
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("events_show_details", None)
        st.session_state["active_upload_hash"] = uploaded_hash
        st.session_state["analysis_status"] = (
            "data_loaded" if uploaded_hash is not None else "waiting"
        )
    if uploaded_file is not None:
        st.caption(f"Файл: {uploaded_file.name}")

    run_button = st.button(
        "Запустить анализ",
        type="primary",
        width="stretch",
        disabled=(
            uploaded_file is None
            or threshold_config is None
            or model_config is None
        ),
    )

    st.markdown("**Состояние модуля**")
    artifacts_ready = MODEL_PATH.is_file() and SCALER_PATH.is_file()
    status_placeholder = st.empty()
    model_load_placeholder = st.empty()
    status = st.session_state.get("analysis_status", "waiting")
    status_labels = {
        "waiting": "Ожидание загрузки данных",
        "data_loaded": "Данные загружены",
        "running": "Анализ выполняется",
        "completed": "Анализ завершён",
        "error": "Ошибка анализа",
    }
    if status == "completed":
        saved_result = st.session_state.get("analysis_result")
        if saved_result is None or saved_result.get("upload_hash") != uploaded_hash:
            status = "data_loaded" if uploaded_hash else "waiting"
    status_placeholder.caption(status_labels.get(status, "Ожидание загрузки данных"))
    st.caption(
        "Файлы модели доступны" if artifacts_ready else "Файлы модели недоступны"
    )
    current_artifact_mtimes = (
        (MODEL_PATH.stat().st_mtime_ns, SCALER_PATH.stat().st_mtime_ns)
        if artifacts_ready
        else None
    )
    model_is_loaded = (
        current_artifact_mtimes is not None
        and st.session_state.get("artifacts_loaded_mtime")
        == current_artifact_mtimes
    )
    model_load_placeholder.caption(
        "Модель загружена в память"
        if model_is_loaded
        else "Модель ещё не загружалась"
    )
    if threshold_config is None:
        st.error(f"Не удалось прочитать параметры модели: {sidebar_error}")
    if model_config_error:
        st.error(model_config_error)

    if threshold_config is not None:
        with st.expander("Параметры модели", expanded=False):
            st.caption("LSTM-автоэнкодер · MSE реконструкции")
            st.write(f"Размер временного окна: {threshold_config['window_size']}")
            st.write(f"Окон для подтверждения: {threshold_config['k']}")
            st.write(f"Основной порог T1: {threshold_config['threshold']:.4f}")
            st.write(
                "Порог выраженной аномалии T2: "
                f"{threshold_config['threshold'] * threshold_config['T2_multiplier']:.4f}"
            )

prepared_data = None
quality = None
validation_error = None

if uploaded_file is not None and threshold_config is not None:
    file_bytes = uploaded_file.getvalue()
    try:
        prepared_data, quality = inspect_csv(
            file_bytes,
            int(threshold_config["window_size"]),
        )
    except ValueError as error:
        validation_error = str(error)
        st.session_state["analysis_status"] = "error"
    else:
        if st.session_state.get("analysis_status") != "completed":
            st.session_state["analysis_status"] = "data_loaded"

    if run_button:
        if validation_error:
            st.session_state["analysis_status"] = "error"
            st.error(validation_error)
        else:
            try:
                st.session_state["analysis_status"] = "running"
                analysis_started = perf_counter()
                with st.spinner("Выполняется анализ временного ряда..."):
                    result = run_analysis(
                        prepared_data,
                        quality,
                        threshold_config,
                        model_config,
                    )
                result["analysis_duration_seconds"] = perf_counter() - analysis_started
                result["analysis_at_utc"] = datetime.now(timezone.utc).isoformat()
                result["upload_hash"] = uploaded_hash
                st.session_state["analysis_result"] = result
                st.session_state["artifacts_loaded"] = True
                st.session_state["analysis_status"] = "completed"
            except (
                OSError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                st.session_state.pop("analysis_result", None)
                st.session_state["analysis_status"] = "error"
                st.error(f"Не удалось выполнить анализ: {error}")

status_placeholder.caption(
    {
        "waiting": "Ожидание загрузки данных",
        "data_loaded": "Данные загружены",
        "running": "Анализ выполняется",
        "completed": "Анализ завершён",
        "error": "Ошибка анализа",
    }.get(
        st.session_state.get("analysis_status", "waiting"),
        "Ожидание загрузки данных",
    )
)
model_load_placeholder.caption(
    "Модель загружена в память"
    if current_artifact_mtimes is not None
    and st.session_state.get("artifacts_loaded_mtime") == current_artifact_mtimes
    else "Модель ещё не загружалась"
)

if validation_error:
    st.error(validation_error)
elif quality is not None:
    if quality["missing_values"]:
        st.warning(
            f"Пропущенные или некорректные числовые значения: "
            f"{quality['missing_values']}. Перед анализом они интерполируются."
        )
    if quality["infinity_values"]:
        st.error(f"Значения inf/-inf: {quality['infinity_values']}")
    if quality["duplicate_timestamps"]:
        st.warning(
            f"Найдено повторяющихся timestamp: {quality['duplicate_timestamps']}"
        )
    if quality["imputed_values"]:
        st.info(
            f"Коротких пропусков непрерывных признаков интерполировано: "
            f"{quality['imputed_values']}; допустимая длина — до 2 строк."
        )
    if quality["remaining_missing_values"]:
        st.warning(
            f"Осталось пропусков: {quality['remaining_missing_values']}. "
            "Окна, содержащие такие значения, исключаются из анализа."
        )
    if quality["time_gap_count"]:
        st.warning(
            f"Найдено временных разрывов: {quality['time_gap_count']}; "
            "окна через разрывы не формируются."
        )
    if quality["unsorted_devices"]:
        st.info("Временные метки были отсортированы для сохранения порядка.")

result = st.session_state.get("analysis_result")
if result is not None and result["upload_hash"] != uploaded_hash:
    st.session_state.pop("analysis_result", None)
    if uploaded_hash is None:
        st.session_state["analysis_status"] = "waiting"
    result = None

selected_device_id = "device_01"
if prepared_data is not None and "device_id" in prepared_data:
    device_options = sorted(prepared_data["device_id"].astype(str).unique())
    with st.sidebar:
        selected_device_id = st.selectbox(
            "Устройство",
            device_options,
            key=f"device_choice_{uploaded_hash}",
        )
if result is not None and "device_id" in result["data"]:
    result = filter_result_by_device(result, selected_device_id)

monitor_tab, events_tab, data_tab, model_tab = st.tabs(
    ["Мониторинг", "События", "Данные", "Модель"]
)

with monitor_tab:
    if result is None:
        st.subheader("Анализ телеметрии сетевого шлюза")
        st.write(
            "Модуль анализирует загруженный временной ряд обученным "
            "LSTM-автоэнкодером. Ошибка реконструкции показывает отклонение "
            "от нормального профиля и не является вероятностью кибератаки."
        )
        st.markdown(
            "1. Загрузите CSV-файл в боковой панели.\n"
            "2. Проверьте структуру и качество данных.\n"
            "3. Запустите анализ.\n"
            "4. Просмотрите временной ряд и обнаруженные события."
        )
        st.caption(
            "CSV должен содержать timestamp и все 13 числовых технических "
            "признаков; временные метки должны быть корректными и не повторяться "
            "в пределах одного устройства."
        )
        with st.expander("Обязательные столбцы CSV", expanded=False):
            st.code(", ".join(["timestamp", "device_id", *FEATURES]))
        if prepared_data is not None:
            st.info(
                f"Данные проверены: {len(prepared_data):,} наблюдений. "
                "Нажмите «Запустить анализ» в боковой панели."
            )
    else:
        events = result["events"]
        scores = result["anomaly_scores"]
        above_t1_pct = float((scores > result["threshold_t1"]).mean() * 100)

        if events.empty:
            selected_event = None
            selected_event_id = None
        else:
            selected_event_id = st.selectbox(
                "Выберите событие для просмотра",
                events["event_id"].tolist(),
                key=f"selected_event_{uploaded_hash}_{selected_device_id}",
            )
            selected_event = events.loc[
                events["event_id"] == selected_event_id
            ].iloc[0]

        training_devices = result["model_config"].get("training_devices", [])
        if selected_device_id not in training_devices:
            st.warning(
                "Модель обучалась на других устройствах; совместимость нормализации "
                "и профиля сигналов для выбранного устройства не подтверждена."
            )
        if not result["quality"]["sampling_compatible"]:
            st.warning(
                "Шаг данных отличается от шага, использованного при обучении; "
                "сопоставимость временных окон не подтверждена."
            )

        metric_columns = st.columns(4)
        metric_columns[0].metric(
            "Обработано наблюдений",
            f"{result['quality']['row_count']:,}",
        )
        metric_columns[1].metric(
            "Сформировано временных окон",
            f"{len(result['windows']):,}",
        )
        metric_columns[2].metric("Обнаружено событий", len(events))
        metric_columns[3].metric(
            "Максимальная ошибка реконструкции",
            f"{scores.max():.4f}",
        )
        with st.expander("Дополнительные параметры", expanded=False):
            st.write(f"Технических признаков: {len(FEATURES)}")
            st.write(f"Основной порог T1: {result['threshold_t1']:.4f}")
            st.write(
                f"Порог выраженной аномалии T2: {result['threshold_t2']:.4f}"
            )
            st.write(f"Доля окон выше T1: {above_t1_pct:.2f}%")
            st.write(
                f"Время обработки: {result['analysis_duration_seconds']:.2f} с · "
                f"исключено окон: {result['quality']['excluded_windows']}"
            )
            st.write(
                "Последний запуск (UTC): "
                f"{pd.Timestamp(result['analysis_at_utc']).strftime('%d.%m.%Y %H:%M:%S')}"
            )
            time_start = result["quality"].get("time_start")
            time_end = result["quality"].get("time_end")
            st.caption(
                f"Период исходных данных: "
                f"{pd.Timestamp(time_start).strftime('%d.%m.%Y %H:%M:%S')} — "
                f"{pd.Timestamp(time_end).strftime('%d.%m.%Y %H:%M:%S')}"
            )

        chart_columns = st.columns(3)
        scale_choice = chart_columns[0].segmented_control(
            "Масштаб шкалы",
            ["Линейный", "Логарифмический"],
            default="Линейный",
        )
        time_range_options = [
            "Весь период",
            "Последние 24 часа",
            "Произвольный период",
        ]
        if selected_event is not None:
            time_range_options.insert(2, "Выбранное событие")
        range_choice = chart_columns[1].selectbox(
            "Временной диапазон",
            time_range_options,
            key=f"score_time_range_{uploaded_hash}",
        )
        show_reference = chart_columns[2].checkbox(
            "Показать тестовую разметку",
            value=False,
            disabled="is_anomaly" not in result["data"],
            key=f"show_reference_{uploaded_hash}",
        )
        custom_dates = None
        if range_choice == "Произвольный период":
            first_day = pd.Timestamp(result["quality"]["time_start"]).date()
            last_day = pd.Timestamp(result["quality"]["time_end"]).date()
            date_range = st.date_input(
                "Выберите даты",
                value=(first_day, last_day),
                min_value=first_day,
                max_value=last_day,
                key=f"score_date_range_{uploaded_hash}",
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                custom_dates = date_range
        if scale_choice == "Логарифмический" and np.any(scores == 0):
            st.caption(
                "Нулевые значения не отображаются на логарифмической шкале; "
                "исходные данные и расчёты не изменяются."
            )
        score_figure = make_score_figure(
            result,
            selected_event_id,
            scale_choice,
            range_choice,
            show_reference,
            custom_dates,
        )
        st.plotly_chart(score_figure, width="stretch")

        if selected_event is None:
            st.info("Событий, удовлетворяющих порогу и k, не обнаружено.")
        else:
            st.subheader("Характеристики события")
            st.markdown(f"**{selected_event_id}**")
            st.caption(f"Устройство: {selected_event.get('device_id', DEFAULT_DEVICE_ID)}")
            st.write(
                f"Начало: `{pd.Timestamp(selected_event['start_time']).strftime('%d.%m.%Y %H:%M:%S')}` · "
                f"первое превышение: `{pd.Timestamp(selected_event['first_exceedance_time']).strftime('%d.%m.%Y %H:%M:%S')}`"
            )
            st.write(
                f"Подтверждение: `{pd.Timestamp(selected_event['confirmation_time']).strftime('%d.%m.%Y %H:%M:%S')}` · "
                f"окончание: `{pd.Timestamp(selected_event['end_time']).strftime('%d.%m.%Y %H:%M:%S')}`"
            )
            detail_columns = st.columns(4)
            detail_columns[0].metric(
                "Длительность, мин",
                f"{selected_event['duration']:.0f}",
            )
            detail_columns[1].metric(
                "Число окон",
                int(selected_event["number_of_windows"]),
            )
            detail_columns[2].metric(
                "Максимальная ошибка реконструкции",
                f"{selected_event['max_anomaly_score']:.4f}",
            )
            detail_columns[3].metric(
                "Средняя ошибка реконструкции",
                f"{selected_event['mean_anomaly_score']:.4f}",
            )
            severity_label = {
                "high": "Высокая",
                "medium": "Умеренная",
            }.get(selected_event["severity"], selected_event["severity"])
            st.write(f"Выраженность отклонения: **{severity_label}**")
            st.caption(
                "Уровень характеризует выраженность отклонения от нормального "
                "профиля, а не тяжесть инцидента безопасности."
            )
            event_rows = result["data"].loc[
                result["data"]["timestamp"].between(
                    selected_event["start_time"],
                    selected_event["end_time"],
                )
            ]
            interval_missing = int(event_rows[FEATURES].isna().sum().sum())
            interval_gaps = int(
                (
                    event_rows["timestamp"].diff().dt.total_seconds()
                    > (result["quality"]["approximate_step_seconds"] or 60) * 3
                ).sum()
            )
            interval_quality = (
                "Качество интервала хорошее"
                if interval_missing == 0 and interval_gaps == 0
                else (
                    f"В интервале осталось пропусков: {interval_missing}; "
                    f"временных разрывов: {interval_gaps}."
                )
            )
            st.caption(interval_quality)

            contributions = event_feature_contributions(result, selected_event)
            contributions = contributions.sort_values("Вклад, %", ascending=False)
            top_three = contributions.head(3)
            st.subheader("Признаки, связанные с отклонением")
            top_columns = st.columns(3)
            for column, row in zip(top_columns, top_three.itertuples(index=False)):
                column.metric(
                    FEATURE_LABELS.get(row.Признак, row.Признак),
                    f"{row[1]:.1f}%",
                )
            st.caption(
                "Вклад характеризует долю признака в ошибке реконструкции "
                "и не устанавливает причину события."
            )

            with st.expander("Все признаки", expanded=False):
                bar_figure = go.Figure(go.Bar(
                    x=contributions["Вклад, %"],
                    y=contributions["Признак"],
                    orientation="h",
                    marker_color="#38bdf8",
                    hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
                ))
                bar_figure.update_layout(
                    height=430,
                    margin={"l": 20, "r": 20, "t": 20, "b": 20},
                    xaxis_title="Вклад в ошибку реконструкции, %",
                    yaxis={"categoryorder": "total ascending"},
                    template="plotly_dark",
                    paper_bgcolor="#0e1117",
                    plot_bgcolor="#151c28",
                )
                st.plotly_chart(bar_figure, width="stretch")

            margin = pd.Timedelta(
                seconds=(result["quality"]["approximate_step_seconds"] or 60)
                * result["window_size"]
            )
            st.subheader("Динамика технических показателей")
            feature_columns = st.columns(3)
            for column, row in zip(feature_columns, top_three.itertuples(index=False)):
                feature_name = row.Признак
                contribution_pct = row[1]
                figure = make_feature_figure(
                    result["data"],
                    feature_name,
                    selected_event["start_time"],
                    selected_event["end_time"],
                    margin,
                    selected_event["severity"],
                )
                figure.update_layout(
                    title=(
                        f"{FEATURE_LABELS.get(feature_name, feature_name)} · "
                        f"вклад {contribution_pct:.1f}%"
                    ),
                    template="plotly_dark",
                    paper_bgcolor="#0f131a",
                    plot_bgcolor="#141b26",
                )
                column.plotly_chart(figure, width="stretch")

            top_feature = st.selectbox(
                "Признак для сравнения с реконструкцией",
                FEATURES,
                format_func=lambda value: FEATURE_LABELS.get(value, value),
                key=f"reconstruction_feature_{uploaded_hash}",
            )
            top_contribution = float(
                contributions.loc[
                    contributions["Признак"] == top_feature,
                    "Вклад, %",
                ].iloc[0]
            )
            reconstruction_figure = make_reconstruction_figure(
                result,
                selected_event,
                top_feature,
                top_contribution,
                margin,
            )
            st.subheader("Исходный ряд и реконструкция")
            st.caption(
                "Для наглядности показана реконструкция последних точек "
                "перекрывающихся окон; повторный inference не выполняется."
            )
            st.plotly_chart(reconstruction_figure, width="stretch")

with events_tab:
    if result is None:
        st.info("После запуска анализа здесь появится таблица событий.")
    else:
        events = result["events"]
        if events.empty:
            st.info("Событий мониторинга не обнаружено.")
        else:
            filter_columns = st.columns(4)
            device_options = ["Все"] + sorted(
                events["device_id"].astype(str).unique().tolist()
            )
            severity_options = ["Все", "Умеренная", "Высокая"]
            selected_device = filter_columns[0].selectbox(
                "Устройство",
                device_options,
                key=f"events_device_{uploaded_hash}",
            )
            selected_severity = filter_columns[1].selectbox(
                "Выраженность",
                severity_options,
                key=f"events_severity_{uploaded_hash}",
            )
            sort_choice = filter_columns[2].selectbox(
                "Сортировка",
                [
                    "Начало: по возрастанию",
                    "Начало: по убыванию",
                    "Длительность: по убыванию",
                    "Максимальная ошибка: по убыванию",
                ],
                key=f"events_sort_{uploaded_hash}",
            )
            first_event_date = pd.Timestamp(events["start_time"].min()).date()
            last_event_date = pd.Timestamp(events["end_time"].max()).date()
            selected_dates = filter_columns[3].date_input(
                "Период",
                value=(first_event_date, last_event_date),
                min_value=first_event_date,
                max_value=last_event_date,
                key=f"events_date_range_{uploaded_hash}",
            )

            filtered_events = events.copy()
            if selected_device != "Все":
                filtered_events = filtered_events[
                    filtered_events["device_id"].astype(str) == selected_device
                ]
            if selected_severity != "Все":
                severity_value = "high" if selected_severity == "Высокая" else "medium"
                filtered_events = filtered_events[
                    filtered_events["severity"] == severity_value
                ]
            if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
                date_start = pd.Timestamp(selected_dates[0])
                date_end = pd.Timestamp(selected_dates[1]) + pd.Timedelta(days=1)
                filtered_events = filtered_events[
                    (filtered_events["start_time"] < date_end)
                    & (filtered_events["end_time"] >= date_start)
                ]

            sort_map = {
                "Начало: по возрастанию": ("start_time", True),
                "Начало: по убыванию": ("start_time", False),
                "Длительность: по убыванию": ("duration", False),
                "Максимальная ошибка: по убыванию": ("max_anomaly_score", False),
            }
            sort_column, ascending = sort_map[sort_choice]
            filtered_events = filtered_events.sort_values(
                sort_column,
                ascending=ascending,
            )

            if filtered_events.empty:
                st.info("Нет событий, соответствующих выбранным фильтрам.")
            else:
                selected_event_id_from_table = st.selectbox(
                    "Выбрать событие для подробного просмотра",
                    filtered_events["event_id"].tolist(),
                    key=f"event_table_selection_{uploaded_hash}",
                )
                table_height = min(500, max(130, 42 * len(filtered_events) + 38))
                displayed_events = display_events(filtered_events)
                styled_events = displayed_events.style.map(
                    lambda value: (
                        "color: #ef4444; font-weight: 600"
                        if value == "Высокая"
                        else "color: #f59e0b; font-weight: 600"
                    ),
                    subset=["Выраженность"],
                )
                st.dataframe(
                    styled_events,
                    hide_index=True,
                    width="stretch",
                    height=table_height,
                )
                if st.button("Перейти к характеристикам события", width="stretch"):
                    st.session_state["events_show_details"] = selected_event_id_from_table
                if st.session_state.get("events_show_details") in filtered_events["event_id"].tolist():
                    table_event = filtered_events.loc[
                        filtered_events["event_id"]
                        == st.session_state["events_show_details"]
                    ].iloc[0]
                    st.subheader(f"Характеристики {table_event['event_id']}")
                    st.write(
                        f"Устройство: {table_event.get('device_id', DEFAULT_DEVICE_ID)} · "
                        f"выраженность: "
                        f"{'Высокая' if table_event['severity'] == 'high' else 'Умеренная'}"
                    )
                    st.write(
                        f"Начало: `{pd.Timestamp(table_event['start_time']).strftime('%d.%m.%Y %H:%M:%S')}` · "
                        f"окончание: `{pd.Timestamp(table_event['end_time']).strftime('%d.%m.%Y %H:%M:%S')}`"
                    )
                    st.write(
                        f"Первое превышение: `{pd.Timestamp(table_event['first_exceedance_time']).strftime('%d.%m.%Y %H:%M:%S')}` · "
                        f"подтверждение: `{pd.Timestamp(table_event['confirmation_time']).strftime('%d.%m.%Y %H:%M:%S')}`"
                    )
                    st.caption(
                        f"{table_event['number_of_windows']} аномальных окон · "
                        f"максимальная ошибка {table_event['max_anomaly_score']:.4f} · "
                        f"средняя ошибка {table_event['mean_anomaly_score']:.4f}"
                    )
                    if st.button("Скрыть подробности", key=f"hide_event_{uploaded_hash}"):
                        st.session_state.pop("events_show_details", None)
            metadata = {
                "device_id": selected_device_id,
                "model_version": result["model_config"].get("model_version"),
                "analysis_time_utc": result["analysis_at_utc"],
                "T1": result["threshold_t1"],
                "T2": result["threshold_t2"],
                "window_size": result["window_size"],
                "k": result["k"],
            }
            csv_bytes, json_text = serialize_event_exports(events, metadata)
            st.caption(
                "Экспорт включает все обнаруженные события выбранного устройства; "
                "табличные фильтры не применяются."
            )
            export_columns = st.columns(2)
            export_columns[0].download_button(
                "Скачать detected_events.csv",
                data=csv_bytes,
                file_name="detected_events.csv",
                mime="text/csv",
                width="stretch",
            )
            export_columns[1].download_button(
                "Скачать detected_events.json",
                data=json_text,
                file_name="detected_events.json",
                mime="application/json",
                width="stretch",
            )

with data_tab:
    if prepared_data is None or quality is None:
        st.info("Загрузите CSV с timestamp и всеми 13 признаками.")
    else:
        selected_data = (
            prepared_data.loc[
                prepared_data["device_id"].astype(str) == selected_device_id
            ].reset_index(drop=True)
            if "device_id" in prepared_data
            else prepared_data
        )
        selected_quality = dict(quality)
        selected_quality["row_count"] = len(selected_data)
        selected_quality["missing_values"] = int(
            selected_data[FEATURES].isna().sum().sum()
        )
        selected_quality["duplicate_rows"] = int(selected_data.duplicated().sum())
        selected_quality["duplicate_timestamps"] = int(
            selected_data.duplicated(
                ["device_id", "timestamp"] if "device_id" in selected_data
                else ["timestamp"]
            ).sum()
        )
        if not selected_data.empty:
            selected_quality["time_start"] = selected_data["timestamp"].min()
            selected_quality["time_end"] = selected_data["timestamp"].max()
            differences = (
                selected_data.groupby("device_id", sort=False)["timestamp"].diff()
                if "device_id" in selected_data
                else selected_data["timestamp"].diff()
            )
            positive_steps = differences.dt.total_seconds()
            positive_steps = positive_steps[positive_steps > 0]
            selected_quality["approximate_step_seconds"] = (
                float(positive_steps.median()) if not positive_steps.empty else None
            )
        st.subheader("Качество данных")
        with st.container(border=True):
            quality_columns = st.columns(4)
            quality_columns[0].metric("Наблюдений", f"{len(selected_data):,}")
            quality_columns[1].metric("Признаков", selected_quality["feature_count"])
            quality_columns[2].metric("Пропуски", selected_quality["missing_values"])
            quality_columns[3].metric(
                "Дублирующиеся записи",
                selected_quality["duplicate_rows"],
            )
            time_start = selected_quality["time_start"]
            time_end = selected_quality["time_end"]
            st.caption(
                f"Период: "
                f"{pd.Timestamp(time_start).strftime('%d.%m.%Y %H:%M:%S')} — "
                f"{pd.Timestamp(time_end).strftime('%d.%m.%Y %H:%M:%S')} · "
                f"повторяющиеся timestamp: {selected_quality['duplicate_timestamps']} · "
                f"временные разрывы: {selected_quality['time_gap_count']}"
            )
            step_seconds = selected_quality["approximate_step_seconds"]
            step_text = (
                f"{step_seconds:g} с" if step_seconds is not None else "не определён"
            )
            st.caption(f"Примерный шаг: {step_text}")

        st.subheader("Предварительный просмотр")
        preview = selected_data.head(100).copy()
        preview["timestamp"] = pd.to_datetime(preview["timestamp"]).dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        st.dataframe(
            preview,
            hide_index=True,
            width="stretch",
            height=360,
        )
        if "is_anomaly" in selected_data:
            labels = pd.to_numeric(
                selected_data["is_anomaly"], errors="coerce"
            ).fillna(0)
            st.caption(
                "Служебные столбцы anomaly_scenario и is_anomaly — экспериментальная "
                "разметка; они не входят в признаки модели."
            )
            label_summary = pd.DataFrame(
                {
                    "Размеченные аномальные наблюдения": [int(labels.gt(0).sum())],
                    "Нормальные наблюдения": [int(labels.eq(0).sum())],
                }
            )
            st.dataframe(label_summary, hide_index=True, width="stretch")
            if "anomaly_scenario" in selected_data:
                labelled = selected_data.loc[labels.gt(0)]
                if not labelled.empty:
                    st.dataframe(
                        labelled.groupby("anomaly_scenario", as_index=False)
                        .size()
                        .rename(columns={
                            "anomaly_scenario": "Эталонный сценарий",
                            "size": "Число наблюдений",
                        }),
                        hide_index=True,
                        width="stretch",
                    )

        with st.expander("Описательная статистика", expanded=False):
            descriptive = selected_data[FEATURES].describe().T.reset_index(
                names="Признак"
            )
            descriptive = descriptive.rename(columns={
                "count": "Количество наблюдений",
                "mean": "Среднее",
                "std": "Стандартное отклонение",
                "min": "Минимум",
                "25%": "Первый квартиль",
                "50%": "Медиана",
                "75%": "Третий квартиль",
                "max": "Максимум",
            })
            for column in descriptive.columns:
                if column == "Количество наблюдений":
                    descriptive[column] = descriptive[column].map(
                        lambda value: f"{int(value):,}" if pd.notna(value) else "—"
                    )
                elif column != "Признак":
                    descriptive[column] = descriptive[column].map(
                        lambda value: f"{float(value):.3f}" if pd.notna(value) else "—"
                    )
            st.dataframe(descriptive, hide_index=True, width="stretch")

        selected_feature = st.selectbox(
            "Признак для временного графика",
            FEATURES,
            format_func=lambda value: FEATURE_LABELS.get(value, value),
            key=f"data_feature_{uploaded_hash}",
        )
        feature_figure = go.Figure(go.Scatter(
            x=selected_data["timestamp"],
            y=selected_data[selected_feature],
            mode="lines",
            name=FEATURE_LABELS.get(selected_feature, selected_feature),
            hovertemplate="Время: %{x}<br>Значение: %{y:.3f}<extra></extra>",
        ))
        feature_figure.update_layout(
            height=360,
            margin={"l": 20, "r": 20, "t": 25, "b": 20},
            xaxis_title="Время",
            yaxis_title="Значение",
            hovermode="x unified",
            template="plotly_dark",
            paper_bgcolor="#0f131a",
            plot_bgcolor="#141b26",
        )
        st.plotly_chart(feature_figure, width="stretch")

with model_tab:
    st.subheader("Архитектура нейросетевой модели")
    if model_config:
        architecture = model_config.get("architecture", {})
        input_shape = model_config.get("input_shape", [])
        architecture_steps = [
            f"Вход ({input_shape[0]} × {input_shape[1]})"
            if len(input_shape) == 2
            else "Вход",
            f"Кодировщик {architecture.get('encoder', '—')}",
            architecture.get("repeat", "RepeatVector"),
            f"Декодировщик {architecture.get('decoder', '—')}",
            architecture.get("output", "Реконструкция"),
        ]
        st.markdown(" **→** ".join(f"`{step}`" for step in architecture_steps))
        st.caption("Выход формируется слоем TimeDistributed(Dense(n_features)).")
    else:
        st.warning("Конфигурация архитектуры недоступна.")

    model_columns = st.columns(2)
    with model_columns[0]:
        st.markdown("**Нейросетевая модель**")
        st.metric(
            "Размер временного окна",
            model_config.get("window_size", "—") if model_config else "—",
        )
        st.metric(
            "Количество признаков",
            len(model_config.get("features", [])) if model_config else "—",
        )
        training_config = model_config.get("training", {}) if model_config else {}
        st.metric(
            "Функция потерь",
            training_config.get("loss", "mse").upper(),
        )
        st.write(f"Оптимизатор: {training_config.get('optimizer', 'Adam')}")
        st.caption(
            "Стандартная нормализация: StandardScaler по нормальным обучающим наблюдениям."
        )
    with model_columns[1]:
        st.markdown("**Параметры обнаружения**")
        t1 = float(threshold_config["threshold"]) if threshold_config else None
        t2 = (
            t1 * float(threshold_config["T2_multiplier"])
            if threshold_config
            else None
        )
        st.metric("Основной порог T1", f"{t1:.4f}" if t1 is not None else "—")
        st.metric("Порог выраженной аномалии T2", f"{t2:.4f}" if t2 is not None else "—")
        st.metric(
            "Окон для подтверждения",
            threshold_config["k"] if threshold_config else "—",
        )
        st.caption(
            "Событие подтверждается последовательностью заданного количества окон "
            "с превышением основного порога T1."
        )

    if model_config:
        with st.expander("Параметры обучения", expanded=False):
            st.write(
                f"Эпохи: {training_config.get('epochs_completed', '—')} · "
                f"размер пакета: {training_config.get('batch_size', '—')} · "
                f"перемешивание: {training_config.get('shuffle', '—')}"
            )
            st.write(
                f"Нормальных строк для scaler: {training_config.get('normal_train_rows', '—')} · "
                f"окон train: {training_config.get('normal_train_windows', '—')} · "
                f"окон validation: {training_config.get('normal_validation_windows', '—')}"
            )
            split_config = model_config.get("data_split", {})
            st.write(
                f"Размеры выборок: train {split_config.get('train_rows', '—'):,}, "
                f"validation {split_config.get('validation_rows', '—'):,}, "
                f"test {split_config.get('test_rows', '—'):,}"
                if all(
                    isinstance(split_config.get(key), int)
                    for key in ("train_rows", "validation_rows", "test_rows")
                )
                else "Размеры выборок не сохранены в конфигурации."
            )
            if training_config.get("final_loss") is not None:
                st.write(
                    f"Последний loss: {training_config['final_loss']:.6f} · "
                    f"validation loss: {training_config['final_validation_loss']:.6f}"
                )
            if (PROJECT_ROOT / "reports" / "training_loss.png").is_file():
                st.image(
                    str(PROJECT_ROOT / "reports" / "training_loss.png"),
                    caption="Train и validation loss",
                    width="stretch",
                )

        with st.expander("Техническая информация", expanded=False):
            versions = model_config.get("library_versions", {})
            technical_columns = st.columns(4)
            technical_columns[0].metric("Python", versions.get("python", "—"))
            technical_columns[1].metric("TensorFlow", versions.get("tensorflow", "—"))
            technical_columns[2].metric("NumPy", versions.get("numpy", "—"))
            technical_columns[3].metric("scikit-learn", versions.get("scikit_learn", "—"))
            st.caption(
                f"Время обучения UTC: {model_config.get('trained_at_utc', 'не указано')}"
            )
            st.caption(
                f"Шаг данных при обучении: "
                f"{model_config.get('sampling_interval_seconds', 'не указан')} с"
            )
            st.caption(model_config.get("reproducibility_note", ""))
            st.caption(
                "Сохранённые файлы: "
                + ", ".join(
                    f"{name} — {'доступен' if (MODEL_PATH.parent / name).is_file() else 'отсутствует'}"
                    for name in (
                        "lstm_autoencoder.keras",
                        "scaler.pkl",
                        "threshold.json",
                        "model_config.json",
                    )
                )
            )
            st.caption(
                "Хэши модели, scaler и порога сверяются при загрузке артефактов."
            )
        with st.expander("Список технических признаков", expanded=False):
            st.write(", ".join(
                FEATURE_LABELS.get(feature, feature) for feature in FEATURES
            ))

with st.expander("Журнал анализа", expanded=False):
    if result is None:
        st.caption("Запустите анализ, чтобы увидеть журнал.")
    else:
        for entry in result["log"]:
            st.write(f"- {entry}")