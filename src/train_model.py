import hashlib
import json
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf

try:
    from .artifacts import commit_artifact_bundle, validate_artifact_bundle
    from .model import build_lstm_autoencoder
    from .preprocessing import (
        FEATURES,
        fit_scaler,
        prepare_data,
        scale_data,
        split_data,
    )
    from .windowing import create_label_windows, create_window_indices, create_windows
except ImportError:
    from artifacts import commit_artifact_bundle, validate_artifact_bundle
    from model import build_lstm_autoencoder
    from preprocessing import (
        FEATURES,
        fit_scaler,
        prepare_data,
        scale_data,
        split_data,
    )
    from windowing import create_label_windows, create_window_indices, create_windows


WINDOW_SIZE = 30
EPOCHS = 20
BATCH_SIZE = 32
SEED = 42


def _window_data(data, scaled, window_size):
    valid_rows = np.isfinite(scaled).all(axis=1)
    starts = create_window_indices(
        len(data),
        window_size,
        timestamps=data["timestamp"],
        device_ids=data["device_id"] if "device_id" in data else None,
        valid_rows=valid_rows,
    )
    windows = create_windows(scaled, window_size, indices=starts)
    labels = (
        data["is_anomaly"].to_numpy()
        if "is_anomaly" in data
        else np.zeros(len(data), dtype=np.int8)
    )
    window_labels = create_label_windows(labels, window_size, indices=starts)
    return starts, windows, window_labels


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_model(data_path=None, models_folder=None, reports_folder=None):
    project_root = Path(__file__).resolve().parent.parent
    data_path = Path(data_path or project_root / "data" / "raw" / "telemetry.csv")
    models_folder = Path(models_folder or project_root / "models")
    reports_folder = Path(reports_folder or project_root / "reports")

    raw_data = pd.read_csv(data_path)
    required = {"timestamp", *FEATURES}
    missing = sorted(required - set(raw_data.columns))
    if missing:
        raise ValueError("В датасете отсутствуют обязательные столбцы: " + ", ".join(missing))

    train_data, validation_data, test_data = split_data(raw_data)
    train_data = prepare_data(train_data)
    validation_data = prepare_data(validation_data)
    test_data = prepare_data(test_data)

    for split_name, split in (
        ("обучающей", train_data),
        ("валидационной", validation_data),
    ):
        if (
            "is_anomaly" in split
            and split["is_anomaly"].fillna(0).astype(int).any()
        ):
            raise ValueError(
                f"Размеченные аномалии попали в {split_name} выборку; "
                "проверьте хронологическое разбиение"
            )
    if "is_anomaly" in raw_data and not test_data["is_anomaly"].fillna(0).astype(int).any():
        raise ValueError("Размеченные аномалии не попали в тестовую выборку")

    normal_train = (
        train_data.loc[train_data["is_anomaly"].eq(0)]
        if "is_anomaly" in train_data
        else train_data
    )
    scaler = fit_scaler(normal_train)
    scaled_train = scale_data(train_data, scaler)
    scaled_validation = scale_data(validation_data, scaler)

    _, all_train_windows, train_labels = _window_data(
        train_data,
        scaled_train,
        WINDOW_SIZE,
    )
    _, all_validation_windows, validation_labels = _window_data(
        validation_data,
        scaled_validation,
        WINDOW_SIZE,
    )
    train_windows = all_train_windows[train_labels == 0]
    validation_windows = all_validation_windows[validation_labels == 0]
    if len(train_windows) == 0 or len(validation_windows) == 0:
        raise ValueError("Недостаточно нормальных окон train/validation")

    tf.keras.utils.set_random_seed(SEED)
    model = build_lstm_autoencoder(WINDOW_SIZE, len(FEATURES))
    history = model.fit(
        train_windows,
        train_windows,
        validation_data=(validation_windows, validation_windows),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        verbose=2,
    )

    validation_reconstruction = model.predict(validation_windows, verbose=0)
    validation_scores = np.mean(
        np.square(validation_windows - validation_reconstruction),
        axis=(1, 2),
    )
    threshold_t1 = float(np.quantile(validation_scores, 0.99))
    threshold_t2 = threshold_t1 * 2.0
    trained_at = datetime.now(timezone.utc).isoformat()
    train_end = train_data["timestamp"].max()
    validation_start = validation_data["timestamp"].min()
    validation_end = validation_data["timestamp"].max()
    test_start = test_data["timestamp"].min()
    test_end = test_data["timestamp"].max()

    models_folder.mkdir(parents=True, exist_ok=True)
    reports_folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".new-model-",
        dir=models_folder,
    ) as temporary:
        stage = Path(temporary)
        model_path = stage / "lstm_autoencoder.keras"
        scaler_path = stage / "scaler.pkl"
        threshold_path = stage / "threshold.json"
        config_path = stage / "model_config.json"
        model.save(model_path)
        joblib.dump(scaler, scaler_path)
        threshold_config = {
            "threshold": threshold_t1,
            "quantile": 0.99,
            "window_size": WINDOW_SIZE,
            "features": FEATURES,
            "T2_rule": "experimental_multiplier",
            "T2_multiplier": 2.0,
            "T2": threshold_t2,
            "k": 3,
        }
        threshold_path.write_text(
            json.dumps(threshold_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        config = {
            "model_type": "LSTM autoencoder",
            "model_version": "2.0",
            "window_size": WINDOW_SIZE,
            "features": FEATURES,
            "input_shape": [WINDOW_SIZE, len(FEATURES)],
            "architecture": {
                "encoder": "LSTM(64)",
                "repeat": f"RepeatVector({WINDOW_SIZE})",
                "decoder": "LSTM(64, return_sequences=True)",
                "output": f"TimeDistributed(Dense({len(FEATURES)}))",
            },
            "normalization": "StandardScaler fitted only on normal training observations",
            "data_split": {
                "train_fraction": 0.6,
                "validation_fraction": 0.1,
                "test_fraction": 0.3,
                "ordering": "chronological within each device; no shuffling",
                "train_rows": len(train_data),
                "validation_rows": len(validation_data),
                "test_rows": len(test_data),
                "train_start": train_data["timestamp"].min().isoformat(),
                "train_end": train_end.isoformat(),
                "validation_start": validation_start.isoformat(),
                "validation_end": validation_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
            },
            "training": {
                "epochs_requested": EPOCHS,
                "epochs_completed": len(history.history["loss"]),
                "batch_size": BATCH_SIZE,
                "optimizer": "Adam",
                "loss": "mse",
                "shuffle": False,
                "seed": SEED,
                "early_stopping_enabled": False,
                "normal_train_rows": len(normal_train),
                "valid_train_windows": len(all_train_windows),
                "normal_train_windows": len(train_windows),
                "valid_validation_windows": len(all_validation_windows),
                "normal_validation_windows": len(validation_windows),
                "final_loss": float(history.history["loss"][-1]),
                "final_validation_loss": float(history.history["val_loss"][-1]),
            },
            "anomaly_score": "mean squared reconstruction error (MSE)",
            "threshold": {
                "method": "99th percentile of normal validation-window MSE",
                "quantile": 0.99,
                "T1": threshold_t1,
                "T2_rule": "experimental_multiplier",
                "T2_multiplier": 2.0,
                "T2": threshold_t2,
                "k": 3,
            },
            "sampling_interval_seconds": 60.0,
            "dataset": {
                "filename": data_path.name,
                "sha256": _sha256(data_path),
                "rows": len(raw_data),
                "columns": raw_data.columns.tolist(),
            },
            "training_devices": sorted(
                train_data["device_id"].astype(str).unique().tolist()
            )
            if "device_id" in train_data
            else ["device_01"],
            "trained_at_utc": trained_at,
            "library_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "tensorflow": tf.__version__,
                "keras": getattr(tf.keras, "__version__", tf.__version__),
                "joblib": joblib.__version__,
            },
            "artifact_hashes": {},
            "reproducibility_note": (
                "Fixed random seeds are set; bitwise reproducibility is not "
                "guaranteed across hardware and library versions."
            ),
        }
        config["artifact_hashes"] = {
            name: _sha256(stage / name)
            for name in (
                "lstm_autoencoder.keras",
                "scaler.pkl",
                "threshold.json",
            )
        }
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        validate_artifact_bundle(stage)
        commit_artifact_bundle(stage, models_folder)

    history_path = reports_folder / "training_history.json"
    history_path.write_text(
        json.dumps(
            {
                "epoch": list(range(1, len(history.history["loss"]) + 1)),
                "loss": [float(value) for value in history.history["loss"]],
                "val_loss": [float(value) for value in history.history["val_loss"]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(history.history["loss"], label="Train loss", color="#38bdf8")
    axis.plot(history.history["val_loss"], label="Validation loss", color="#f59e0b")
    axis.set(xlabel="Эпоха", ylabel="MSE", title="Функция потерь LSTM-автоэнкодера")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(reports_folder / "training_loss.png", dpi=160)
    plt.close(figure)

    print(f"Датасет: {data_path}")
    print(
        f"Строк train/validation/test: "
        f"{len(train_data)}/{len(validation_data)}/{len(test_data)}"
    )
    print(
        f"Нормальных окон train/validation: "
        f"{len(train_windows)}/{len(validation_windows)}"
    )
    print(f"T1={threshold_t1:.8f}; T2={threshold_t2:.8f}; k=3")
    print(f"Артефакты сохранены в {models_folder}")
    print(f"История обучения сохранена в {history_path}")
    return config


def main():
    train_model()


if __name__ == "__main__":
    main()
