from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
from bugfix_agent.ml.train import DEFAULT_DATASET, DEFAULT_MODEL, load_model, train_and_evaluate
from bugfix_agent.orchestration.workflow import BugDetectionWorkflow

def ensure_model() -> tuple[Any, dict[str, Any] | None]:
    training_summary = None
    if not Path(DEFAULT_MODEL).exists():
        summary = train_and_evaluate(DEFAULT_DATASET, DEFAULT_MODEL)
        training_summary = summary.__dict__
    return load_model(DEFAULT_MODEL), training_summary

def run_single_issue(workflow: BugDetectionWorkflow, record: dict[str, Any]) -> dict[str, Any]:
    return workflow.run(record)

def run_batch(workflow: BugDetectionWorkflow, frame: pd.DataFrame) -> list[dict[str, Any]]:
    if "source_code" not in frame.columns:
        raise ValueError("CSV must contain a source_code column.")
    records = frame.fillna("").to_dict(orient="records")
    if not records:
        raise ValueError("The uploaded CSV contains no records.")
    return [workflow.run(record) for record in records]

def flatten_result(result: dict[str, Any]) -> dict[str, Any]:
    prepared = result.get("prepared_record", {})
    prediction = result.get("prediction", {})
    root = result.get("root_cause_report", {})
    fix = result.get("fix_report", {})
    return {
        "issue_id": prepared.get("issue_id", ""),
        "status": result.get("status", "unknown"),
        "predicted_category": prediction.get("predicted_category", ""),
        "bug_probability": prediction.get("bug_probability"),
        "prediction_confidence": prediction.get("prediction_confidence"),
        "root_cause_hypothesis": " | ".join(root.get("root_cause_hypotheses", [])),
        "recommendations": " | ".join(fix.get("recommendations", [])),
        "syntax_validation": fix.get("syntax_validation", {}).get("status", ""),
        "test_validation": fix.get("test_validation", {}).get("status", ""),
        "human_review_required": fix.get("human_review_required", True),
        "patch_applied": fix.get("patch_applied", False),
    }
