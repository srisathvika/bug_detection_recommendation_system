import pytest

from bugfix_agent.agents.planning_agent import PlanningAgent


def test_planning_agent_normalises_issue():
    record = PlanningAgent().prepare({"issue_id": "BUG-1", "source_code": "print('hi')", "language": "Python"})
    assert record["issue_id"] == "BUG-1"
    assert record["language"] == "python"
    assert record["input_validation"]["valid"] is True


def test_planning_agent_requires_source_code():
    with pytest.raises(ValueError):
        PlanningAgent().prepare({"description": "missing code"})
