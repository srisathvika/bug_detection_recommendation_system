from __future__ import annotations
from typing import Any, TypedDict
class WorkflowState(TypedDict, total=False):
    record: dict[str, Any]
    prepared_record: dict[str, Any]
    prediction: dict[str, Any]
    root_cause_report: dict[str, Any]
    fix_report: dict[str, Any]
    trace: list[dict[str, Any]]
    status: str
    error: str
