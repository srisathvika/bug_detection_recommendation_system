from __future__ import annotations

import random
from typing import Any

import pandas as pd


def stream_huggingface_dataset(
    dataset_id: str,
    split: str = "train",
    max_records: int = 10_000,
    code_column: str = "code",
    label_column: str = "label",
    language_column: str | None = "programming_language",
    safe_label_value: Any = 1,
    defective_label_value: Any = 0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Reservoir-sample a bounded, multilingual subset from a streamed HF split."""
    if max_records < 1:
        raise ValueError("max_records must be at least 1")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install with: pip install -e '.[huggingface]'") from exc

    stream = load_dataset(dataset_id, split=split, streaming=True)
    rng = random.Random(random_state)
    reservoir: list[dict[str, Any]] = []
    eligible_seen = 0

    for row in stream:
        code, label = row.get(code_column), row.get(label_column)
        if code is None or label is None:
            continue
        if label == defective_label_value:
            project_label = 1  # 1 = defective/vulnerable in this project
        elif label == safe_label_value:
            project_label = 0  # 0 = non-defective/safe in this project
        else:
            continue

        language = str(row.get(language_column, "unknown") if language_column else "unknown").strip()
        if not language or language.lower() == "none":
            language = "unknown"
        item = {
            "source_code": str(code),
            "label": project_label,
            "description": str(row.get("description", "") or ""),
            "error_log": "",
            "test_results": "",
            "language": language.lower(),
        }
        eligible_seen += 1
        if len(reservoir) < max_records:
            reservoir.append(item)
        else:
            index = rng.randrange(eligible_seen)
            if index < max_records:
                reservoir[index] = item

    if not reservoir:
        raise ValueError("No usable records streamed. Verify dataset schema and label mapping.")
    frame = pd.DataFrame(reservoir)
    frame.attrs["eligible_records_seen"] = eligible_seen
    frame.attrs["sampling_method"] = "reservoir sampling"
    return frame
