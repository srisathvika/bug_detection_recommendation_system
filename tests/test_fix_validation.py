from bugfix_agent.agents.fix_validation_agent import FixValidationAgent

def test_fix_agent_recommends_and_requires_review():
    report = FixValidationAgent().analyse(
        {"source_code": "def f(x=[]): return x", "test_results": ""},
        {"predicted_label": 1},
        {"root_cause_hypotheses": ["Function f has a mutable default argument."]}
    )
    assert report["recommendations"]
    assert report["patch_applied"] is False
    assert report["human_review_required"] is True
    assert report["test_validation"]["status"] == "not_run"

def test_fix_agent_does_not_execute_supplied_tests():
    report = FixValidationAgent().analyse(
        {"source_code": "x = 1", "test_results": "2 failed"},
        {"predicted_label": 0},
        {"root_cause_hypotheses": []}
    )
    assert report["test_validation"]["status"] == "provided_results_to_review"
