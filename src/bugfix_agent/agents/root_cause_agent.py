from __future__ import annotations

import re
from typing import Any, Mapping

from bugfix_agent.agents.multilingual_parser import (
    SUPPORTED_LANGUAGES,
    normalise_language,
    parse_source,
    walk_nodes,
)

ERROR_HINTS = [
    (r"ZeroDivisionError|division by zero", "A division operation may receive a zero denominator."),
    (r"NameError|undefined variable|is not defined", "A name may be referenced before it is defined or imported."),
    (r"KeyError", "A dictionary or map key may be absent from the mapping."),
    (r"IndexError|out of bounds", "A sequence index may be outside its valid range."),
    (r"TypeError|type mismatch", "An operation may receive an incompatible object type."),
    (r"AttributeError|null pointer|null reference|nil pointer", "The code may access a missing or null object reference."),
    (r"AssertionError|assertion failed", "A test assertion evaluated to false."),
    (r"ImportError|ModuleNotFoundError", "A dependency or imported module may be unavailable."),
    (r"FileNotFoundError|no such file", "A required file may not exist at the referenced path."),
]

# Deliberately conservative heuristics. These identify review candidates, not proven vulnerabilities.
SECURITY_RULES = [
    ("SQL-CONCAT", re.compile(r"(?is)(?:SELECT|INSERT|UPDATE|DELETE).{0,240}(?:\+|\.\s*\$|\$\{|%s|\{\})"),
     "SQL text may be assembled using dynamic input; review parameterised queries."),
    ("DYNAMIC-EVAL", re.compile(r"\b(?:eval|exec|Function)\s*\("),
     "Dynamic code execution was found; verify that untrusted input cannot reach it."),
    ("COMMAND-EXEC", re.compile(r"\b(?:system|popen|exec|execSync|spawn|shell_exec|passthru)\s*\("),
     "A command-execution API was found; review argument handling and avoid shell interpolation."),
    ("UNSAFE-DESERIALISATION", re.compile(r"\b(?:pickle\.loads?|unserialize|ObjectInputStream|yaml\.load)\s*\("),
     "A deserialisation API may process untrusted data; verify safe loader and trust boundaries."),
    ("HARDCODED-SECRET", re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|token)\b\s*[:=]\s*['\"][^'\"]{6,}['\"]"),
     "A possible hard-coded secret was found; move credentials to a secure secret store."),
]

class RootCauseAnalysisAgent:
    """Multilingual syntax-tree inspection plus conservative security/error heuristics."""

    def analyse(self, record: Mapping[str, Any], prediction: Mapping[str, Any]) -> dict[str, Any]:
        code = str(record.get("source_code", ""))
        error_log = str(record.get("error_log", ""))
        language = normalise_language(str(record.get("language", "python")))
        hypotheses: list[str] = []
        locations: list[dict[str, Any]] = []
        for pattern, explanation in ERROR_HINTS:
            if re.search(pattern, error_log, flags=re.I):
                hypotheses.append(explanation)

        tree, parser_error = parse_source(code or " ", language)
        syntax_status = "unavailable"
        ast_node_count = 0
        if tree is not None:
            root = tree.root_node
            syntax_status = "failed" if root.has_error else "passed"
            nodes = list(walk_nodes(root))
            ast_node_count = len(nodes)
            if root.has_error:
                error_nodes = [n for n in nodes if n.type == "ERROR" or getattr(n, "is_missing", False)]
                if error_nodes:
                    for node in error_nodes[:10]:
                        locations.append({"line": node.start_point[0] + 1, "column": node.start_point[1] + 1,
                                          "rule": "TREE-SITTER-SYNTAX"})
                hypotheses.append(f"{language} syntax parsing reported one or more error or missing nodes.")

            # AST node kinds provide structural evidence; source-level rules are only
            # reported when the parser successfully produced a tree.
            for node in nodes:
                node_text = node.text.decode("utf-8", errors="replace") if getattr(node, "text", None) else ""
                if node.type in {"call", "call_expression", "method_invocation", "function_call_expression"}:
                    for rule_id, pattern, explanation in SECURITY_RULES:
                        if pattern.search(node_text):
                            hypotheses.append(explanation)
                            locations.append({"line": node.start_point[0] + 1,
                                              "column": node.start_point[1] + 1, "rule": rule_id})
                # Python-specific structural rules use Tree-sitter node names.
                if language == "python" and node.type == "except_clause" and not node_text.strip().startswith("except "):
                    hypotheses.append("A bare except handler may hide the original failure.")
                    locations.append({"line": node.start_point[0] + 1, "rule": "PY-BARE-EXCEPT"})
                if language == "python" and node.type == "default_parameter" and re.search(r"=\s*(?:\[\]|\{\}|set\(\))", node_text):
                    hypotheses.append("A function may use a mutable default argument.")
                    locations.append({"line": node.start_point[0] + 1, "rule": "PY-MUTABLE-DEFAULT"})
        else:
            if parser_error:
                hypotheses.append(parser_error)

        # Some security patterns are not represented by a single call node (e.g. SQL
        # assembled across multiple statements), so scan source only after successful parse.
        if tree is not None and syntax_status == "passed":
            for rule_id, pattern, explanation in SECURITY_RULES:
                match = pattern.search(code)
                if match and explanation not in hypotheses:
                    hypotheses.append(explanation)
                    line = code.count("\n", 0, match.start()) + 1
                    locations.append({"line": line, "rule": rule_id})

        if not hypotheses:
            hypotheses.append("No configured rule was triggered; reproduce the issue and inspect the failing execution path.")

        return {
            "root_cause_hypotheses": list(dict.fromkeys(hypotheses)),
            "suspected_locations": locations,
            "syntax_analysis": {"status": syntax_status, "language": language,
                                "ast_node_count": ast_node_count, "parser_error": parser_error},
            "evidence_sources": {"error_log_supplied": bool(error_log.strip()),
                                 "source_code_supplied": bool(code.strip()),
                                 "ml_predicted_defect": int(prediction.get("predicted_label", 0)) == 1},
            "analysis_notice": (
                "Tree-sitter syntax-tree analysis is enabled for the nine configured languages. "
                "Security rules are heuristic review aids, not proof of a vulnerability."
                if language in SUPPORTED_LANGUAGES and tree is not None else
                "Language-specific parsing was unavailable; only supplied diagnostic text was considered."
            ),
        }
