from bugfix_agent.ml.features import extract_code_features


def test_extracts_python_ast_and_basic_metrics():
    record = {"source_code": "def f(x=[]):\n    try:\n        return eval('1')\n    except:\n        return 0\n", "description": "example", "language": "python"}
    features = extract_code_features(record)
    assert features["function_count"] == 1
    assert features["bare_except_count"] == 1
    assert features["eval_exec_calls"] == 1
    assert features["mutable_default_args"] == 1
    assert features["syntax_error"] == 0
    assert features["python_ast_supported"] == 1


def test_detects_python_syntax_error():
    features = extract_code_features({"source_code": "def f(:\n pass", "language": "python"})
    assert features["syntax_error"] == 1


def test_non_python_keeps_language_but_skips_python_ast():
    features = extract_code_features({"source_code": "function f() { return 1; }", "language": "javascript"})
    assert features["language"] == "javascript"
    assert features["python_ast_supported"] == 0
    assert features["function_count"] == 0
    assert features["syntax_error"] == 0
