import json
import platform
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from tensorflow.keras.models import load_model

try:
    from .artifacts import validate_artifact_bundle
    from .evaluation import evaluate_event_episodes, extract_true_episodes
    from .event_generator import generate_events
    from .inference import run_inference
    from .preprocessing import FEATURES, prepare_data, split_data
except ImportError:
    from artifacts import validate_artifact_bundle
    from evaluation import evaluate_event_episodes, extract_true_episodes
    from event_generator import generate_events
    from inference import run_inference
    from preprocessing import FEATURES, prepare_data, split_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telemetry.csv"
MODELS_PATH = PROJECT_ROOT / "models"
REPORTS_PATH = PROJECT_ROOT / "reports"
WINDOW_SIZE = 30


def _events_for_data(data, inference, threshold_t1, k, t2_multiplier):
    parts = []
    devices = inference["window_devices"]
    for device_id in devices.drop_duplicates():
        mask = devices.eq(device_id).to_numpy()
        events, _ = generate_events(
            inference["window_timestamps"][mask].reset_index(drop=True),
            inference["anomaly_scores"][mask],
            threshold_t1,
            inference["feature_errors"][mask],
            FEATURES,
            min_consecutive_windows=k,
            window_start_times=inference["window_start_timestamps"][mask].reset_index(
                drop=True
            ),
            t2_multiplier=t2_multiplier,
        )
        if not events.empty:
            events.insert(1, "device_id", str(device_id))
            parts.append(events)
    if not parts:
        empty, _ = generate_events(
            [],
            np.array([], dtype=float),
            threshold_t1,
            np.empty((0, len(FEATURES))),
            FEATURES,
            min_consecutive_windows=k,
            t2_multiplier=t2_multiplier,
        )
        empty.insert(1, "device_id", pd.Series(dtype=str))
        return empty
    result = pd.concat(parts, ignore_index=True)
    result["event_id"] = [
        f"EVT-{index:03d}" for index in range(1, len(result) + 1)
    ]
    return result


def _episode_features(inference, start, end, device_id):
    mask = inference["window_timestamps"].between(start, end)
    mask &= inference["window_devices"].astype(str).eq(str(device_id))
    errors = inference["feature_errors"][mask.to_numpy()]
    if not len(errors):
        return [], None, None
    mean_errors = errors.mean(axis=0)
    total = float(mean_errors.sum())
    percentages = mean_errors / total * 100 if total else np.zeros(len(FEATURES))
    indices = np.argsort(percentages, kind="stable")[::-1][:3]
    top = [
        {
            "feature": FEATURES[index],
            "contribution_pct": float(percentages[index]),
        }
        for index in indices
    ]
    scores = inference["anomaly_scores"][mask.to_numpy()]
    return top, float(scores.max()), float(scores.mean())


def _extract_episodes(data):
    if "is_anomaly" not in data:
        return pd.DataFrame(
            columns=["episode_id", "device_id", "scenario", "start_time", "end_time"]
        )
    labels = pd.to_numeric(data["is_anomaly"], errors="coerce").fillna(0).astype(int)
    if not labels.isin([0, 1]).all():
        raise ValueError("is_anomaly должен содержать только значения 0 и 1")
    scenarios = (
        data["anomaly_scenario"].astype(str).to_numpy()
        if "anomaly_scenario" in data
        else None
    )
    return extract_true_episodes(
        data["timestamp"],
        labels.to_numpy(),
        device_ids=data["device_id"].astype(str).to_numpy()
        if "device_id" in data
        else None,
        scenario_ids=scenarios,
    )


def _plot_score_figure(data, inference, events, threshold_t1, threshold_t2, path):
    figure, axis = plt.subplots(figsize=(16, 6))
    axis.plot(
        inference["window_timestamps"],
        inference["anomaly_scores"],
        color="#38bdf8",
        linewidth=0.8,
        label="Ошибка реконструкции",
    )
    axis.axhline(threshold_t1, color="#f59e0b", linestyle="--", label="T1")
    axis.axhline(threshold_t2, color="#ef4444", linestyle=":", label="T2")
    if "is_anomaly" in data:
        labels = pd.to_numeric(data["is_anomaly"], errors="coerce").fillna(0)
        known_times = data.loc[labels.gt(0), "timestamp"]
        if not known_times.empty:
            scenario = (
                data.loc[labels.gt(0), "anomaly_scenario"]
                if "anomaly_scenario" in data
                else pd.Series("разметка")
            )
            points = pd.DataFrame({"timestamp": known_times, "scenario": scenario})
            runs = points["scenario"].ne(points["scenario"].shift()).cumsum()
            for index, (_, group) in enumerate(points.groupby(runs)):
                axis.axvspan(
                    group["timestamp"].min(),
                    group["timestamp"].max(),
                    color="#6366f1",
                    alpha=0.12,
                    label="Эталонная тестовая разметка" if index == 0 else None,
                )
    for index, event in events.iterrows():
        color = "#ef4444" if event["severity"] == "high" else "#f59e0b"
        axis.axvspan(
            event["start_time"],
            event["end_time"],
            color=color,
            alpha=0.14,
            label=(
                "Обнаруженное событие"
                if index == 0
                else None
            ),
        )
    axis.set(
        xlabel="Время",
        ylabel="Ошибка реконструкции (MSE)",
        title="Ошибка реконструкции на независимой тестовой выборке",
    )
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left", ncol=2)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run_experiment():
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    model_config, threshold_config = validate_artifact_bundle(MODELS_PATH)
    if DATA_PATH.is_file():
        data_path = DATA_PATH
    else:
        raise FileNotFoundError(f"Датасет не найден: {DATA_PATH}")
    raw_data = pd.read_csv(data_path)
    train_raw, validation_raw, test_raw = split_data(raw_data)
    train_data, validation_data, test_data = (
        prepare_data(split) for split in (train_raw, validation_raw, test_raw)
    )
    if "is_anomaly" in raw_data:
        if (
            train_data["is_anomaly"].astype(int).any()
            or validation_data["is_anomaly"].astype(int).any()
        ):
            raise ValueError("Тестовая разметка пересекает train или validation")

    model = load_model(MODELS_PATH / "lstm_autoencoder.keras")
    scaler = joblib.load(MODELS_PATH / "scaler.pkl")
    threshold_t1 = float(threshold_config["threshold"])
    threshold_t2 = float(threshold_config["T2"])
    k = int(threshold_config["k"])
    t2_multiplier = float(threshold_config["T2_multiplier"])

    test_started = time.perf_counter()
    test_inference = run_inference(
        test_data,
        model,
        scaler,
        int(threshold_config["window_size"]),
    )
    test_runtime = time.perf_counter() - test_started
    events = _events_for_data(
        test_data,
        test_inference,
        threshold_t1,
        k,
        t2_multiplier,
    )
    episodes = _extract_episodes(test_data)
    if len(episodes) != 5:
        raise ValueError(
            f"В тестовой разметке ожидались 5 эпизодов, найдено {len(episodes)}"
        )
    labels = pd.to_numeric(test_data["is_anomaly"], errors="coerce").fillna(0).astype(int)
    true_window_labels = np.asarray(
        [
            int(labels.iloc[start:start + WINDOW_SIZE].eq(1).any())
            for start in test_inference["window_starts"]
        ],
        dtype=np.int8,
    )
    predictions = (test_inference["anomaly_scores"] > threshold_t1).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(
        true_window_labels,
        predictions,
        labels=[0, 1],
    ).ravel()
    window_metrics = {
        "true_positive_windows": int(tp),
        "false_positive_windows": int(fp),
        "false_negative_windows": int(fn),
        "true_negative_windows": int(tn),
        "precision": float(precision_score(true_window_labels, predictions, zero_division=0)),
        "recall": float(recall_score(true_window_labels, predictions, zero_division=0)),
        "f1": float(f1_score(true_window_labels, predictions, zero_division=0)),
        "window_count": int(len(predictions)),
        "above_t1_windows": int(predictions.sum()),
    }

    episode_summary, scenario_results, matches = evaluate_event_episodes(
        episodes,
        events,
    )
    match_by_episode = {
        row["episode_id"]: row for row in matches.to_dict(orient="records")
    }
    detected_by_id = events.set_index("event_id", drop=False) if not events.empty else events
    episode_rows = []
    feature_rows = []
    for episode in episodes.to_dict(orient="records"):
        match = match_by_episode.get(episode["episode_id"])
        event = (
            detected_by_id.loc[match["event_id"]]
            if match is not None
            else None
        )
        if isinstance(event, pd.DataFrame):
            event = event.iloc[0]
        top_features, interval_max, interval_mean = _episode_features(
            test_inference,
            episode["start_time"],
            episode["end_time"],
            episode["device_id"],
        )
        for contribution in top_features:
            feature_rows.append(
                {
                    "episode_id": episode["episode_id"],
                    "scenario": episode["scenario"],
                    "event_id": event["event_id"] if event is not None else None,
                    **contribution,
                }
            )
        confirmation = event["confirmation_time"] if event is not None else None
        first_exceedance = event["first_exceedance_time"] if event is not None else None
        episode_rows.append(
            {
                "episode_id": episode["episode_id"],
                "scenario": episode["scenario"],
                "device_id": episode["device_id"],
                "actual_start_time": episode["start_time"],
                "actual_end_time": episode["end_time"],
                "detected": event is not None,
                "event_id": event["event_id"] if event is not None else None,
                "first_threshold_exceedance_time": first_exceedance,
                "confirmation_time": confirmation,
                "detection_delay_seconds": (
                    match["detection_delay_seconds"] if match is not None else None
                ),
                "event_start_time": event["start_time"] if event is not None else None,
                "event_end_time": event["end_time"] if event is not None else None,
                "maximum_reconstruction_error": (
                    interval_max
                ),
                "mean_reconstruction_error": (
                    interval_mean
                ),
                "matched_event_maximum_error": (
                    float(event["max_anomaly_score"]) if event is not None else None
                ),
                "matched_event_mean_error": (
                    float(event["mean_anomaly_score"]) if event is not None else None
                ),
                "severity": event["severity"] if event is not None else None,
                "top_features": top_features,
            }
        )
    episode_details = pd.DataFrame(episode_rows)
    delays = episode_details.loc[
        episode_details["detected"], "detection_delay_seconds"
    ].dropna()
    episode_summary.update(
        mean_detection_delay_seconds=float(delays.mean()) if not delays.empty else None,
        min_detection_delay_seconds=float(delays.min()) if not delays.empty else None,
        max_detection_delay_seconds=float(delays.max()) if not delays.empty else None,
    )
    episode_summary["precision"] = (
        episode_summary["detected_episodes"]
        / (episode_summary["detected_episodes"] + episode_summary["false_events"])
        if episode_summary["detected_episodes"] + episode_summary["false_events"]
        else 0.0
    )
    episode_summary["recall"] = (
        episode_summary["detected_episodes"] / episode_summary["true_episodes"]
        if episode_summary["true_episodes"]
        else 0.0
    )
    precision = episode_summary["precision"]
    recall = episode_summary["recall"]
    episode_summary["f1"] = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    test_score_rows = pd.DataFrame(
        {
            "timestamp": test_inference["window_timestamps"],
            "device_id": test_inference["window_devices"],
            "anomaly_score": test_inference["anomaly_scores"],
            "above_T1": predictions,
            "true_anomaly_window": true_window_labels,
        }
    )
    test_score_rows.to_csv(REPORTS_PATH / "test_window_scores.csv", index=False)
    episode_details.to_csv(REPORTS_PATH / "test_episodes.csv", index=False)
    episodes.to_csv(REPORTS_PATH / "reference_episodes.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(
        REPORTS_PATH / "episode_feature_contributions.csv",
        index=False,
    )
    scenario_results.to_csv(REPORTS_PATH / "scenario_metrics.csv", index=False)
    events.to_csv(REPORTS_PATH / "test_detected_events.csv", index=False)

    full_started = time.perf_counter()
    full_data = prepare_data(raw_data)
    full_inference = run_inference(
        full_data,
        model,
        scaler,
        int(threshold_config["window_size"]),
    )
    full_events = _events_for_data(
        full_data,
        full_inference,
        threshold_t1,
        k,
        t2_multiplier,
    )
    full_runtime = time.perf_counter() - full_started
    full_events.to_csv(REPORTS_PATH / "full_dataset_events.csv", index=False)

    repeat_inference = run_inference(
        test_data,
        model,
        scaler,
        int(threshold_config["window_size"]),
    )
    reproducibility_difference = float(
        np.max(
            np.abs(
                test_inference["anomaly_scores"]
                - repeat_inference["anomaly_scores"]
            )
        )
    )

    if "is_anomaly" in full_data:
        normal_full = full_data.loc[
            pd.to_numeric(full_data["is_anomaly"], errors="coerce").fillna(0).eq(0)
        ]
    else:
        normal_full = train_data
    sample_day = normal_full.head(1440) if len(normal_full) >= 1440 else normal_full
    figure, axis = plt.subplots(figsize=(14, 4))
    axis.plot(sample_day["timestamp"], sample_day["cpu"], color="#2dd4bf", linewidth=1)
    axis.set(
        xlabel="Время",
        ylabel="CPU, %",
        title="Пример суточной динамики CPU на нормальном фрагменте датасета",
    )
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    axis.grid(alpha=0.2)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(REPORTS_PATH / "normal_day.png", dpi=160)
    plt.close(figure)
    normal_context = normal_full.copy()
    normal_context["timestamp"] = pd.to_datetime(normal_context["timestamp"])
    normal_context["weekend"] = normal_context["timestamp"].dt.dayofweek >= 5
    normal_context["hour"] = normal_context["timestamp"].dt.hour
    weekday_weekend_means = normal_context.groupby("weekend")[
        ["cpu", "traffic_in", "traffic_out"]
    ].mean()
    hourly_cpu = normal_context.groupby("hour")["cpu"].mean()

    feature_contributions = pd.DataFrame(feature_rows)
    if not feature_contributions.empty:
        figure, axis = plt.subplots(figsize=(13, 6))
        pivot = feature_contributions.pivot_table(
            index="feature",
            columns="scenario",
            values="contribution_pct",
            aggfunc="first",
            fill_value=0,
        )
        pivot.plot(kind="bar", ax=axis, color=plt.cm.Set2.colors[:len(pivot.columns)])
        axis.set(
            xlabel="Технический признак",
            ylabel="Вклад в ошибку реконструкции, %",
            title="TOP-3 вкладов признаков по тестовым эпизодам",
        )
        axis.grid(axis="y", alpha=0.2)
        axis.legend(title="Сценарий", bbox_to_anchor=(1.02, 1), loc="upper left")
        figure.tight_layout()
        figure.savefig(
            REPORTS_PATH / "episode_feature_contributions.png",
            dpi=160,
        )
        plt.close(figure)

    _plot_score_figure(
        test_data,
        test_inference,
        events,
        threshold_t1,
        threshold_t2,
        REPORTS_PATH / "test_anomaly_scores.png",
    )

    with (REPORTS_PATH / "training_history.json").open("r", encoding="utf-8") as file:
        history = json.load(file)
    threshold_count = int((test_inference["anomaly_scores"] > threshold_t1).sum())
    t2_count = int((test_inference["anomaly_scores"] > threshold_t2).sum())
    report_metrics = {
        "dataset": {
            "filename": data_path.name,
            "rows": len(raw_data),
            "features": FEATURES,
            "start": raw_data["timestamp"].min(),
            "end": raw_data["timestamp"].max(),
            "missing_values": int(raw_data.isna().sum().sum()),
            "duplicate_rows": int(raw_data.duplicated().sum()),
            "dtypes": {column: str(dtype) for column, dtype in raw_data.dtypes.items()},
            "duplicate_device_timestamps": (
                int(raw_data.duplicated(["device_id", "timestamp"]).sum())
                if "device_id" in raw_data
                else int(raw_data["timestamp"].duplicated().sum())
            ),
            "anomaly_row_count": int(
                pd.to_numeric(raw_data["is_anomaly"], errors="coerce").fillna(0).sum()
            )
            if "is_anomaly" in raw_data
            else None,
            "scenario_row_counts": (
                raw_data.loc[
                    pd.to_numeric(raw_data["is_anomaly"], errors="coerce")
                    .fillna(0)
                    .gt(0),
                    "anomaly_scenario",
                ]
                .value_counts()
                .to_dict()
                if {"is_anomaly", "anomaly_scenario"}.issubset(raw_data.columns)
                else {}
            ),
            "feature_ranges": {
                feature: {
                    "min": float(raw_data[feature].min()),
                    "max": float(raw_data[feature].max()),
                }
                for feature in FEATURES
            },
            "normal_context": {
                "normal_rows": len(normal_context),
                "hourly_cpu_mean_min": float(hourly_cpu.min()),
                "hourly_cpu_mean_max": float(hourly_cpu.max()),
                "weekday_means": (
                    weekday_weekend_means.loc[False].to_dict()
                    if False in weekday_weekend_means.index
                    else {}
                ),
                "weekend_means": (
                    weekday_weekend_means.loc[True].to_dict()
                    if True in weekday_weekend_means.index
                    else {}
                ),
            },
        },
        "split": model_config["data_split"],
        "training": model_config["training"],
        "loss_history": history,
        "thresholds": {"T1": threshold_t1, "T2": threshold_t2, "k": k},
        "test": {
            "runtime_seconds": test_runtime,
            "windows": len(test_inference["windows"]),
            "excluded_windows": max(
                0,
                len(test_data) - WINDOW_SIZE + 1 - len(test_inference["windows"]),
            ),
            "mean_anomaly_score": float(np.mean(test_inference["anomaly_scores"])),
            "max_anomaly_score": float(np.max(test_inference["anomaly_scores"])),
            "windows_above_T1": threshold_count,
            "windows_above_T2": t2_count,
            "detected_events": len(events),
            "window_metrics": window_metrics,
            "episode_metrics": episode_summary,
            "episodes": episode_rows,
            "scenario_metrics": scenario_results.to_dict(orient="records"),
        },
        "full_dataset": {
            "runtime_seconds": full_runtime,
            "windows": len(full_inference["windows"]),
            "excluded_windows": max(
                0,
                len(full_data) - WINDOW_SIZE + 1 - len(full_inference["windows"]),
            ),
            "mean_anomaly_score": float(np.mean(full_inference["anomaly_scores"])),
            "max_anomaly_score": float(np.max(full_inference["anomaly_scores"])),
            "detected_events": len(full_events),
        },
        "reproducibility": {
            "max_absolute_score_difference_on_repeat": reproducibility_difference,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "tensorflow": tf.__version__,
            "keras": getattr(tf.keras, "__version__", tf.__version__),
        },
        "event_matching": (
            "One-to-one matching of detected and reference episodes on the same "
            "device, requiring temporal interval overlap; candidate pairs are "
            "ranked by overlap duration. Delay is max(0, confirmation time minus "
            "reference start)."
        ),
        "historical_comparison": (
            "The prior 3000-row dataset and matching source artifacts were not "
            "available in the workspace; no Git repository was present. The "
            "available test_telemetry.csv was identical to telemetry.csv (20160 "
            "rows), while the prior model_config contained hashes that did not "
            "match the available pre-training artifacts. The earlier 7-vs-6 "
            "event and score discrepancy cannot be causally reconstructed."
        ),
    }
    (REPORTS_PATH / "experiment_metrics.json").write_text(
        json.dumps(report_metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    _write_report(report_metrics)
    print(json.dumps({
        "T1": threshold_t1,
        "T2": threshold_t2,
        "test_window_metrics": window_metrics,
        "test_episode_metrics": episode_summary,
        "test_events": len(events),
        "full_dataset_events": len(full_events),
        "repeat_inference_max_abs_difference": reproducibility_difference,
        "reports": str(REPORTS_PATH),
    }, ensure_ascii=False, indent=2))
    return report_metrics


def _write_report(metrics):
    dataset = metrics["dataset"]
    train = metrics["training"]
    test = metrics["test"]
    episodes = test["episodes"]
    lines = [
        "# Отчёт об эксперименте на telemetry.csv",
        "",
        "## Данные",
        "",
        f"- Набор: синтетическая телеметрия корпоративного сетевого шлюза `{dataset['filename']}`.",
        f"- Наблюдений: {dataset['rows']}; период: {dataset['start']} — {dataset['end']}.",
        "- Интервал по исходным временным меткам: 1 минута; в датасете присутствуют суточная/недельная изменчивость и пять размеченных аномальных сценариев.",
        f"- Пропуски: {dataset['missing_values']}; дубли строк: {dataset['duplicate_rows']}; дубли timestamp устройства: {dataset['duplicate_device_timestamps']}.",
        f"- Признаки модели: {', '.join(dataset['features'])}.",
        "- Число размеченных точек по сценариям: "
        + ", ".join(
            f"{scenario}: {count}"
            for scenario, count in dataset["scenario_row_counts"].items()
        )
        + ".",
        (
            "- Нормальная часть содержит "
            f"{dataset['normal_context']['normal_rows']} строк; средние CPU по часу "
            f"варьируют от {dataset['normal_context']['hourly_cpu_mean_min']:.2f} "
            f"до {dataset['normal_context']['hourly_cpu_mean_max']:.2f}. "
            f"Средние CPU в будни/выходные: "
            f"{dataset['normal_context']['weekday_means'].get('cpu', float('nan')):.2f}/"
            f"{dataset['normal_context']['weekend_means'].get('cpu', float('nan')):.2f}; "
            "это агрегаты по меткам нормальных наблюдений."
        ),
        "- `timestamp`, `device_id`, `anomaly_scenario` и `is_anomaly` не входят во вход нейросети; разметка используется только для исключения аномальных окон из train/validation и для оценки.",
        "- Обновлённые версии `generate_test_data.py` и `true_episodes.csv` среди исходных файлов не найдены. Эталонные интервалы получены непосредственно из `is_anomaly` и `anomaly_scenario`, без синтеза разметки.",
        "",
        "| Признак | Тип CSV | Минимум | Максимум |",
        "|---|---|---:|---:|",
        *[
            f"| {feature} | {dataset['dtypes'][feature]} | "
            f"{dataset['feature_ranges'][feature]['min']:.3f} | "
            f"{dataset['feature_ranges'][feature]['max']:.3f} |"
            for feature in dataset["features"]
        ],
        "",
        "",
        "## Разбиение по времени",
        "",
        f"- Train: {metrics['split']['train_rows']} строк, {train['normal_train_windows']} нормальных окон.",
        f"- Validation: {metrics['split']['validation_rows']} строк, {train['normal_validation_windows']} нормальных окон.",
        f"- Test: {metrics['split']['test_rows']} строк, {test['windows']} окон.",
        f"- Исключено окон в тесте: {test['excluded_windows']}. Окна формировались отдельно внутри каждого split, поэтому границы выборок не пересекаются.",
        "",
        "## Модель и обучение",
        "",
        "- Архитектура: Input (30 × 13) → LSTM (64) → RepeatVector (30) → LSTM (64, return_sequences=True) → TimeDistributed(Dense(13)).",
        f"- Adam, MSE; эпох: {train['epochs_completed']}; batch size: {train['batch_size']}; shuffle: {train['shuffle']}; seed: {train['seed']}.",
        f"- Последняя train loss: {train['final_loss']:.6f}; validation loss на нормальных validation-окнах: {train['final_validation_loss']:.6f}. История и график в `training_history.json` и `training_loss.png`.",
        f"- StandardScaler обучен только на {train['normal_train_rows']} нормальных строках train.",
        f"- Пороги: T1 = {metrics['thresholds']['T1']:.8f} (99-й процентиль ошибок на нормальной validation), T2 = {metrics['thresholds']['T2']:.8f} (2 × T1), k = {metrics['thresholds']['k']}.",
        "",
        "## Независимая оценка на тесте",
        "",
        f"- Окна: обнаружено выше T1 {test['window_metrics']['above_t1_windows']}; средняя ошибка {test['mean_anomaly_score']:.6f}; максимальная {test['max_anomaly_score']:.6f}.",
        f"- Оконная метрика: precision {test['window_metrics']['precision']:.4f}, recall {test['window_metrics']['recall']:.4f}, F1 {test['window_metrics']['f1']:.4f}; TP={test['window_metrics']['true_positive_windows']}, FP={test['window_metrics']['false_positive_windows']}, FN={test['window_metrics']['false_negative_windows']}, TN={test['window_metrics']['true_negative_windows']}.",
        f"- Эпизоды: {test['episode_metrics']['detected_episodes']} из {test['episode_metrics']['true_episodes']} обнаружено; пропущено {test['episode_metrics']['missed_episodes']}; ложных событий {test['episode_metrics']['false_events']}.",
        f"- Эпизодная precision {test['episode_metrics']['precision']:.4f}, recall {test['episode_metrics']['recall']:.4f}, F1 {test['episode_metrics']['f1']:.4f}.",
        f"- Задержка подтверждения, секунд: средняя {test['episode_metrics']['mean_detection_delay_seconds']}; минимум {test['episode_metrics']['min_detection_delay_seconds']}; максимум {test['episode_metrics']['max_detection_delay_seconds']}.",
        "- Правило сопоставления: один-к-одному на одном устройстве при пересечении временных интервалов; при нескольких кандидатах выбирается максимальная длительность пересечения. Задержка считается от начала эталонного эпизода до подтверждения и ограничивается снизу нулём.",
        "",
        "| Сценарий | Фактический интервал | Обнаружен | Первое превышение | Подтверждение | Задержка, с | Max MSE | Mean MSE | Выраженность | TOP-3 вкладов |",
        "|---|---|---:|---|---|---:|---:|---:|---|---|",
    ]
    for episode in episodes:
        top = ", ".join(
            f"{item['feature']} ({item['contribution_pct']:.1f}%)"
            for item in episode["top_features"]
        )
        lines.append(
            f"| {episode['scenario']} | {episode['actual_start_time']} — {episode['actual_end_time']} "
            f"| {'Да' if episode['detected'] else 'Нет'} | {episode['first_threshold_exceedance_time']} "
            f"| {episode['confirmation_time']} | {episode['detection_delay_seconds']} "
            f"| {episode['maximum_reconstruction_error']} | {episode['mean_reconstruction_error']} "
            f"| {episode['severity']} | {top} |"
        )
    full = metrics["full_dataset"]
    lines.extend(
        [
            "",
            "## Анализ полного набора",
            "",
            f"- Отдельный проход по всем {dataset['rows']} строкам: {full['windows']} окон, {full['excluded_windows']} исключено, {full['detected_events']} событий.",
            f"- Время обработки: {full['runtime_seconds']:.3f} с; средняя ошибка {full['mean_anomaly_score']:.6f}; максимальная {full['max_anomaly_score']:.6f}. Эти показатели не являются независимой тестовой оценкой.",
            "",
            "## Ограничения",
            "",
            "- Датасет синтетический; выявление сценариев на нём не подтверждает качество для реальной корпоративной телеметрии.",
            "- Оконные метрики используют метку окна как положительную, если в нём есть хотя бы одна размеченная аномальная точка; это отдельный уровень оценки от эпизодного сопоставления.",
            "- Эпизодные метрики зависят от заданного правила временного перекрытия и порога T1/k; результат может включать пропуски и ложные события.",
            "- Историческое расхождение старых результатов (7/6 событий и максимум ошибки) точно восстановить нельзя: исходного 3000-строчного набора и совпадающих ему артефактов в рабочем пространстве не оказалось; Git-репозиторий отсутствует. Доступный `test_telemetry.csv` совпал с новым набором на 20 160 строк, а сохранённые в старой конфигурации хэши не совпадали с доступными артефактами.",
            "",
            "## Изменённые программные файлы",
            "",
            "- `app.py`, `src/train_model.py`, `src/run_experiment.py`, `src/detect_anomalies.py`, `src/explore_data.py`, `src/test_preprocessing.py`, `src/generate_test_data.py`, `train.py`, `README.md`.",
            "",
            "## Артефакты и проверяемость",
            "",
            "- Машиночитаемые результаты: `experiment_metrics.json`, `reference_episodes.csv`, `test_episodes.csv`, `test_window_scores.csv`, `episode_feature_contributions.csv`, `scenario_metrics.csv`, `test_detected_events.csv`, `full_dataset_events.csv`.",
            "- Графики: `training_loss.png`, `normal_day.png`, `test_anomaly_scores.png`, `episode_feature_contributions.png` (если есть отклонения).",
            f"- Повторный inference на тесте: максимальная абсолютная разница score {metrics['reproducibility']['max_absolute_score_difference_on_repeat']:.12g}.",
            f"- Среда: Python {metrics['environment']['python']}, NumPy {metrics['environment']['numpy']}, pandas {metrics['environment']['pandas']}, scikit-learn {metrics['environment']['scikit_learn']}, TensorFlow {metrics['environment']['tensorflow']}.",
            "",
        ]
    )
    (REPORTS_PATH / "experiment_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    run_experiment()


if __name__ == "__main__":
    main()
