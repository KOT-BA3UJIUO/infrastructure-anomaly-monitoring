import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path


ARTIFACT_NAMES = (
    "lstm_autoencoder.keras",
    "scaler.pkl",
    "threshold.json",
    "model_config.json",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact_bundle(models_folder):
    models_folder = Path(models_folder)
    config_path = models_folder / "model_config.json"
    threshold_path = models_folder / "threshold.json"
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)
        with threshold_path.open("r", encoding="utf-8") as file:
            threshold = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Не удалось прочитать конфигурацию артефактов: {error}") from error
    if not isinstance(config, dict) or not isinstance(threshold, dict):
        raise ValueError("model_config.json и threshold.json должны быть JSON-объектами")

    hashes = config.get("artifact_hashes")
    if not isinstance(hashes, dict):
        raise ValueError(
            "model_config.json не содержит хэши комплекта; "
            "запустите src/train_model.py для обновления артефактов"
        )
    for name in ARTIFACT_NAMES[:3]:
        path = models_folder / name
        expected = hashes.get(name)
        if not path.is_file() or not isinstance(expected, str):
            raise ValueError(f"В комплекте артефактов отсутствует {name}")
        if sha256_file(path) != expected:
            raise ValueError(f"{name} не соответствует текущей конфигурации модели")
    if config.get("features") != threshold.get("features"):
        raise ValueError("Список признаков threshold.json и model_config.json различается")
    if config.get("window_size") != threshold.get("window_size"):
        raise ValueError("Размер окна threshold.json и model_config.json различается")
    config_threshold = config.get("threshold")
    if not isinstance(config_threshold, dict):
        raise ValueError("model_config.json не содержит параметры порогов")
    for config_key, threshold_key in (
        ("T1", "threshold"),
        ("quantile", "quantile"),
        ("T2_multiplier", "T2_multiplier"),
        ("T2", "T2"),
    ):
        try:
            config_value = float(config_threshold[config_key])
            threshold_value = float(threshold[threshold_key])
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise ValueError("Параметры порогов в артефактах неполные") from error
        if (
            not math.isfinite(config_value)
            or not math.isfinite(threshold_value)
            or not math.isclose(config_value, threshold_value, rel_tol=1e-12)
        ):
            raise ValueError(
                f"{config_key} в threshold.json и model_config.json различается"
            )
    if config_threshold.get("k") != threshold.get("k"):
        raise ValueError("k в threshold.json и model_config.json различается")
    return config, threshold


def commit_artifact_bundle(staging_folder, models_folder):
    """Replaces the four model files and restores the previous set on failure."""
    staging_folder = Path(staging_folder)
    models_folder = Path(models_folder)
    models_folder.mkdir(parents=True, exist_ok=True)

    missing = [
        name for name in ARTIFACT_NAMES
        if not (staging_folder / name).is_file()
    ]
    if missing:
        raise ValueError("В подготовленном комплекте отсутствуют: " + ", ".join(missing))

    backup_folder = Path(
        tempfile.mkdtemp(prefix=".model-backup-", dir=models_folder)
    )
    existed_before = {}
    keep_backup = False
    try:
        for name in ARTIFACT_NAMES:
            target = models_folder / name
            existed_before[name] = target.exists()
            if target.exists():
                shutil.copy2(target, backup_folder / name)

        try:
            for name in ARTIFACT_NAMES:
                os.replace(staging_folder / name, models_folder / name)
        except Exception:
            try:
                for name in ARTIFACT_NAMES:
                    target = models_folder / name
                    backup = backup_folder / name
                    if existed_before[name]:
                        if backup.exists():
                            os.replace(backup, target)
                    elif target.exists():
                        target.unlink()
            except OSError as rollback_error:
                keep_backup = True
                raise RuntimeError(
                    "Не удалось восстановить старый комплект; резервная копия "
                    f"оставлена в {backup_folder}"
                ) from rollback_error
            raise
    finally:
        if not keep_backup:
            shutil.rmtree(backup_folder, ignore_errors=True)
