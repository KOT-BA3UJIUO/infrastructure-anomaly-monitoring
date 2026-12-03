import json


def serialize_event_exports(events, metadata):
    """Создает CSV и JSON события с метаданными одного анализа."""
    events_with_metadata = events.copy()
    for key, value in metadata.items():
        events_with_metadata[key] = value
    csv_safe = events_with_metadata.copy()
    for column in csv_safe.select_dtypes(include=["object", "string"]).columns:
        csv_safe[column] = csv_safe[column].map(
            lambda value: (
                "'" + value
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@"))
                else value
            )
        )
    csv_bytes = csv_safe.to_csv(index=False).encode("utf-8-sig")
    event_records = json.loads(
        events.to_json(
            orient="records",
            force_ascii=False,
            date_format="iso",
        )
    )
    json_text = json.dumps(
        {"metadata": metadata, "events": event_records},
        ensure_ascii=False,
        indent=2,
    )
    return csv_bytes, json_text
