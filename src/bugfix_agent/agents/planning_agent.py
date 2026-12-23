from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

from bugfix_agent.agents.multilingual_parser import SUPPORTED_LANGUAGES, normalise_language


class PlanningAgent:
    """Validates, normalises and coordinates the information for one bug report."""

    REQUIRED_FIELDS = ("source_code",)
    OPTIONAL_TEXT_FIELDS = (
        "description", "error_log", "test_results", "expected_behavior",
        "actual_behavior", "historical_fix", "language",
    )

    def prepare(self, raw_record: Mapping[str, Any]) -> dict[str, Any]:
        missing = [field for field in self.REQUIRED_FIELDS if not str(raw_record.get(field, "") or "").strip()]
        if missing:
            raise ValueError(f"Missing required field(s): {', '.join(missing)}")

        record: dict[str, Any] = {
            "issue_id": str(raw_record.get("issue_id") or "ISSUE-UNSPECIFIED").strip(),
            "source_code": str(raw_record.get("source_code") or ""),
        }
        for field in self.OPTIONAL_TEXT_FIELDS:
            value = raw_record.get(field, "")
            record[field] = "" if value is None else str(value)
        record["language"] = normalise_language(record["language"])
        record["submitted_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["input_validation"] = {
            "valid": True,
            "required_fields": list(self.REQUIRED_FIELDS),
            "source_code_characters": len(record["source_code"]),
            "language_supported_for_ast": record["language"] in SUPPORTED_LANGUAGES,
        }
        if record["language"] not in SUPPORTED_LANGUAGES:
            record["input_validation"]["notice"] = (
                f"No language parser is configured for {record['language']}; diagnostic text will still be reviewed."
            )
        return record
