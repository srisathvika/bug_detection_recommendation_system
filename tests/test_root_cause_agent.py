from bugfix_agent.agents.root_cause_agent import RootCauseAnalysisAgent

def test_root_cause_detects_mutable_default(monkeypatch):
    class Node:
        type = "default_parameter"
        text = b"items=[]"
        start_point = (0, 10)
        children = []
    class Root:
        type = "module"
        text = b""
        start_point = (0, 0)
        has_error = False
        children = [Node()]
    class Tree:
        root_node = Root()
    monkeypatch.setattr("bugfix_agent.agents.root_cause_agent.parse_source", lambda code, language: (Tree(), None))
    result = RootCauseAnalysisAgent().analyse(
        {"source_code": "def add(x, items=[]):\n    items.append(x)\n    return items", "error_log": ""},
        {"predicted_label": 1}
    )
    assert any("mutable default" in item.lower() for item in result["root_cause_hypotheses"])
    assert result["suspected_locations"]

def test_root_cause_uses_error_log():
    result = RootCauseAnalysisAgent().analyse(
        {"source_code": "x = 1", "error_log": "ZeroDivisionError"},
        {"predicted_label": 1}
    )
    assert any("zero denominator" in item.lower() for item in result["root_cause_hypotheses"])

def test_non_python_uses_multilingual_parser_when_available(monkeypatch):
    class Root:
        type = "program"
        text = b""
        start_point = (0, 0)
        has_error = False
        children = []
    class Tree:
        root_node = Root()
    monkeypatch.setattr("bugfix_agent.agents.root_cause_agent.parse_source", lambda code, language: (Tree(), None))
    result = RootCauseAnalysisAgent().analyse(
        {"source_code": "function f() { return 1; }", "error_log": "", "language": "javascript"},
        {"predicted_label": 1}
    )
    assert result["syntax_analysis"]["language"] == "javascript"
    assert "Tree-sitter syntax-tree analysis" in result["analysis_notice"]
