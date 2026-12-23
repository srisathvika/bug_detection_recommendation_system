#!/usr/bin/env python3
"""Synchronise the saved evaluation JSON with the existing model comparison CSV.

Run this script from the Bug_Project_Four_Agents project root:
    python fix_evaluation_metrics.py

This does not retrain the model or download data. It reuses the metrics already
saved in outputs/model_comparison.csv and the tuned metrics in training_metrics.json.
"""

from __future__ import annotations

import ast
import csv
import json
import shutil
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "models" / "training_metrics.json"
COMPARISON_PATH = ROOT / "outputs" / "model_comparison.csv"
PARAMETERS_PATH = ROOT / "models" / "best_parameters.json"


def parse_python_literal(value: str, field_name: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Could not parse {field_name} from model_comparison.csv") from exc


def row_to_metrics(row: dict[str, str]) -> dict[str, Any]:
    metric_names = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    )
    result: dict[str, Any] = {name: float(row[name]) for name in metric_names}
    result["confusion_matrix"] = parse_python_literal(
        row["confusion_matrix"], "confusion_matrix"
    )
    result["classification_report"] = parse_python_literal(
        row["classification_report"], "classification_report"
    )
    return result


def main() -> None:
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(f"Missing file: {METRICS_PATH}")
    if not COMPARISON_PATH.is_file():
        raise FileNotFoundError(f"Missing file: {COMPARISON_PATH}")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    with COMPARISON_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_name = {row.get("model", "").strip(): row for row in rows}
    required_names = ("Baseline Random Forest", "Tuned Random Forest")
    missing = [name for name in required_names if name not in by_name]
    if missing:
        raise ValueError(
            "model_comparison.csv is missing expected rows: " + ", ".join(missing)
        )

    # Keep the flat tuned metrics already stored in the JSON as the source of
    # truth, while adding the nested structure expected by the Streamlit tab.
    tuned_from_csv = row_to_metrics(by_name["Tuned Random Forest"])
    tuned_from_json = {
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": tuned_from_csv["roc_auc"],
        "average_precision": tuned_from_csv["average_precision"],
        "confusion_matrix": metrics.get("confusion_matrix"),
        "classification_report": metrics.get("classification_report"),
    }

    # Validate that the tuned results in the JSON and comparison CSV agree.
    for key in ("accuracy", "precision", "recall", "f1"):
        if tuned_from_json[key] is None:
            raise ValueError(f"training_metrics.json is missing '{key}'")
        if abs(float(tuned_from_json[key]) - tuned_from_csv[key]) > 1e-10:
            raise ValueError(
                f"Mismatch for tuned {key}: JSON={tuned_from_json[key]}, "
                f"CSV={tuned_from_csv[key]}"
            )

    backup_path = METRICS_PATH.with_suffix(".json.bak")
    shutil.copy2(METRICS_PATH, backup_path)

    metrics["baseline_test_metrics"] = row_to_metrics(by_name["Baseline Random Forest"])
    metrics["tuned_test_metrics"] = tuned_from_json

    # Include the saved selected parameters when that artefact is available.
    if PARAMETERS_PATH.is_file():
        metrics["tuning"] = {
            "method": "RandomizedSearchCV",
            "best_parameters": json.loads(PARAMETERS_PATH.read_text(encoding="utf-8")),
            "note": "Selected parameters loaded from models/best_parameters.json.",
        }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Evaluation metrics updated successfully.")
    print(f"Backup created: {backup_path.relative_to(ROOT)}")
    print("The model was not retrained; existing evaluation outputs were reused.")
    print("Restart Streamlit and open the Model evaluation tab to verify the results.")


if __name__ == "__main__":
    main()
