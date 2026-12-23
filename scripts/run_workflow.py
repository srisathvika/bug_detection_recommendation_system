from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from bugfix_agent.orchestration.workflow import BugDetectionWorkflow
from bugfix_agent.service import ensure_model, run_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-agent bug-detection workflow on a CSV.")
    parser.add_argument("csv_path", nargs="?", default="data/example_issues.csv")
    parser.add_argument("--output", default="outputs/workflow_results.json")
    args = parser.parse_args()

    model, _ = ensure_model()
    workflow = BugDetectionWorkflow(model)
    frame = pd.read_csv(args.csv_path).fillna("")
    results = run_batch(workflow, frame)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Processed {len(results)} issue(s).")
    print(f"Saved full workflow traces to {output}")
    for item in results:
        prepared = item.get("prepared_record", {})
        prediction = item.get("prediction", {})
        print(f"{prepared.get('issue_id', 'unknown')}: {prediction.get('predicted_category', item.get('status'))} | bug probability={prediction.get('bug_probability', 0):.3f}")


if __name__ == "__main__":
    main()
