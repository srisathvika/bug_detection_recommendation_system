import pytest
pytest.importorskip("langgraph")

from bugfix_agent.ml.train import DEFAULT_DATASET, train_and_evaluate
from bugfix_agent.orchestration.workflow import BugDetectionWorkflow

def test_langgraph_workflow_runs_all_four_agents(tmp_path):
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    summary = train_and_evaluate(DEFAULT_DATASET, model_path, metrics_path)
    assert summary.train_rows + summary.validation_rows + summary.test_rows == summary.rows
    workflow = BugDetectionWorkflow(__import__("joblib").load(model_path))
    result = workflow.run({
        "issue_id": "TEST-1",
        "description": "division by zero",
        "source_code": "def divide(a, b):\\n    return a / b\\n",
        "error_log": "ZeroDivisionError: division by zero",
        "language": "python",
    })
    assert result["status"] == "completed"
    assert result["prepared_record"]["issue_id"] == "TEST-1"
    assert all(key in result for key in ["prediction", "root_cause_report", "fix_report"])
    agent_names = [item["component"] for item in result["trace"]]
    assert len(agent_names) == 4
    assert "Agent 1" in agent_names[0]
    assert "Agent 2" in agent_names[1]
    assert "Agent 3" in agent_names[2]
    assert "Agent 4" in agent_names[3]
