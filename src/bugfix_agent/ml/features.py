from __future__ import annotations

import ast
import re
from typing import Any, Mapping

import pandas as pd

NUMERIC_FEATURES = [
    "code_chars", "code_lines", "code_tokens", "comment_ratio", "function_count",
    "class_count", "if_count", "loop_count", "try_count", "except_count",
    "bare_except_count", "assert_count", "return_count", "eval_exec_calls",
    "mutable_default_args", "todo_count", "long_line_count", "syntax_error",
    "python_ast_supported", "description_chars", "error_log_present", "test_failure_present",
]


def _as_text(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)


def extract_code_features(record: Mapping[str, Any]) -> dict[str, Any]:
    """Extract language-neutral lexical features and Python-only AST features."""
    code = _as_text(record.get("source_code"))
    description = _as_text(record.get("description"))
    error_log = _as_text(record.get("error_log"))
    expected = _as_text(record.get("expected_behavior"))
    actual = _as_text(record.get("actual_behavior"))
    tests = _as_text(record.get("test_results"))
    language = _as_text(record.get("language") or "python").strip().lower() or "unknown"

    lines = code.splitlines() or [""]
    nonempty = [line for line in lines if line.strip()]
    # Generic comment approximation; language-specific parsers are not claimed here.
    comments = [line for line in lines if line.lstrip().startswith(("#", "//", "/*", "*", "<!--"))]
    tokens = re.findall(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+|[^\s]", code)

    syntax_error = 0
    python_ast_supported = int(language in {"python", "py"})
    function_count = class_count = if_count = loop_count = try_count = 0
    except_count = bare_except_count = assert_count = return_count = 0
    eval_exec_calls = mutable_default_args = 0

    if python_ast_supported:
        tree: ast.AST | None = None
        try:
            tree = ast.parse(code or "pass\n")
        except SyntaxError:
            syntax_error = 1
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    function_count += 1
                    defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
                    mutable_default_args += sum(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in defaults)
                elif isinstance(node, ast.ClassDef):
                    class_count += 1
                elif isinstance(node, ast.If):
                    if_count += 1
                elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                    loop_count += 1
                elif isinstance(node, ast.Try):
                    try_count += 1
                elif isinstance(node, ast.ExceptHandler):
                    except_count += 1
                    bare_except_count += int(node.type is None)
                elif isinstance(node, ast.Assert):
                    assert_count += 1
                elif isinstance(node, ast.Return):
                    return_count += 1
                elif isinstance(node, ast.Call):
                    name = node.func.id if isinstance(node.func, ast.Name) else ""
                    eval_exec_calls += int(name in {"eval", "exec"})

    context_parts = [f"language_{language}", description, error_log, expected, actual, tests, code]
    text_context = "\n".join(part for part in context_parts if part.strip())
    return {
        "text_context": text_context,
        "language": language,
        "code_chars": len(code),
        "code_lines": len(nonempty),
        "code_tokens": len(tokens),
        "comment_ratio": len(comments) / max(len(nonempty), 1),
        "function_count": function_count,
        "class_count": class_count,
        "if_count": if_count,
        "loop_count": loop_count,
        "try_count": try_count,
        "except_count": except_count,
        "bare_except_count": bare_except_count,
        "assert_count": assert_count,
        "return_count": return_count,
        "eval_exec_calls": eval_exec_calls,
        "mutable_default_args": mutable_default_args,
        "todo_count": len(re.findall(r"\b(TODO|FIXME|XXX)\b", code, flags=re.I)),
        "long_line_count": sum(len(line) > 120 for line in lines),
        "syntax_error": syntax_error,
        "python_ast_supported": python_ast_supported,
        "description_chars": len(description),
        "error_log_present": int(bool(error_log.strip())),
        "test_failure_present": int(bool(re.search(r"\b(failed|failure|error|assertionerror)\b", tests, re.I))),
    }


def build_feature_frame(records: list[Mapping[str, Any]]) -> pd.DataFrame:
    rows = [extract_code_features(record) for record in records]
    if not rows:
        raise ValueError("At least one issue record is required.")
    return pd.DataFrame(rows, columns=["text_context", "language", *NUMERIC_FEATURES])
