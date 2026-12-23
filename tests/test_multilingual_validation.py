from bugfix_agent.agents.fix_validation_agent import FixValidationAgent


def test_multilingual_syntax_validation_passes_when_parser_returns_clean_tree(monkeypatch):
    class Root:
        has_error = False
    class Tree:
        root_node = Root()
    monkeypatch.setattr(
        "bugfix_agent.agents.fix_validation_agent.parse_source",
        lambda code, language: (Tree(), None),
    )
    result = FixValidationAgent().analyse(
        {"source_code": "function f() { return 1; }", "language": "javascript", "test_results": ""},
        {"predicted_label": 1},
        {"root_cause_hypotheses": []},
    )
    assert result["syntax_validation"]["status"] == "passed"
    assert result["syntax_validation"]["language"] == "javascript"


def test_language_aliases_are_normalised():
    from bugfix_agent.agents.multilingual_parser import normalise_language
    assert normalise_language("js") == "javascript"
    assert normalise_language("C++") == "cpp"
    assert normalise_language("TS") == "typescript"
