import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.models import load_model

try:
    from .event_generator import generate_events
    from .inference import run_inference
    from .preprocessing import FEATURES, prepare_data, split_data
    from .windowing import create_label_windows
except ImportError:
    from event_generator import generate_events
    from inference import run_inference
    from preprocessing import FEATURES, prepare_data, split_data
    from windowing import create_label_windows


WINDOW_SIZE = 30


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "telemetry.csv"
    model_path = project_root / "models" / "lstm_autoencoder.keras"
    scaler_path = project_root / "models" / "scaler.pkl"
    threshold_path = project_root / "models" / "threshold.json"

    data = pd.read_csv(data_path)
    _, _, test_data = split_data(data)
    test_data = prepare_data(test_data)

    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    with threshold_path.open("r", encoding="utf-8") as threshold_file:
        threshold_data = json.load(threshold_file)

    threshold = float(threshold_data["threshold"])
    if threshold_data["window_size"] != WINDOW_SIZE:
        raise ValueError("Размер окна не совпадает с сохраненным порогом")

    inference = run_inference(test_data, model, scaler, WINDOW_SIZE)
    test_windows = inference["windows"]
    anomaly_scores = inference["anomaly_scores"]
    feature_errors = inference["feature_errors"]
    window_timestamps = inference["window_timestamps"]

    print("Количество test-окон:", test_windows.shape)
    events, threshold_t2 = generate_events(
        window_timestamps,
        anomaly_scores,
        threshold,
        feature_errors,
        FEATURES,
        min_consecutive_windows=3,
    )

    print("\nПорог выраженной аномалии T2 (2 x T1):", threshold_t2)
    print("Длительность события указана в минутах между первым и последним окном.")

    if events.empty:
        print("События не сформированы.")
    else:
        print("\nВклад признака в ошибку реконструкции события (не причина атаки):")
        display_columns = [
            "event_id",
            "start_time",
            "end_time",
            "max_anomaly_score",
            "severity",
            "top_feature_1",
            "top_feature_1_pct",
            "top_feature_2",
            "top_feature_2_pct",
            "top_feature_3",
            "top_feature_3_pct",
        ]
        print(events[display_columns].to_string(index=False))

    processed_folder = project_root / "reports"
    processed_folder.mkdir(parents=True, exist_ok=True)
    events_path = processed_folder / "test_detected_events.csv"
    events.to_csv(events_path, index=False)
    print(f"\nСобытия сохранены: {events_path}")

    print("\nПорог:", threshold)
    print("Минимальный anomaly score:", anomaly_scores.min())
    print("Средний anomaly score:", anomaly_scores.mean())
    print("Максимальный anomaly score:", anomaly_scores.max())

    true_labels = create_label_windows(
        test_data["is_anomaly"].to_numpy(),
        WINDOW_SIZE,
        indices=inference["window_starts"],
    )
    predicted_labels = (anomaly_scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        true_labels,
        predicted_labels,
    ).ravel()
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, zero_division=0)

    print("\nРезультаты обнаружения:")
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("TN:", tn)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    plt.figure(figsize=(14, 6))
    plt.plot(window_timestamps, anomaly_scores, label="Anomaly score")
    plt.axhline(y=threshold, linestyle="--", label="Threshold")
    plt.xlabel("Время")
    plt.ylabel("Anomaly score")
    plt.title("Показатель аномальности во времени")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
