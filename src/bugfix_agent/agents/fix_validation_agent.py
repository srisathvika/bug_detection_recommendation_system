from __future__ import annotations

from typing import Any, Mapping

from bugfix_agent.agents.multilingual_parser import normalise_language, parse_source

class FixValidationAgent:
    """Recommends corrective actions and performs non-executing syntax validation."""

    def analyse(self, record: Mapping[str, Any], prediction: Mapping[str, Any],
                root_cause: Mapping[str, Any]) -> dict[str, Any]:
        code = str(record.get("source_code", ""))
        language = normalise_language(str(record.get("language", "python")))
        recommendations, patch_examples, findings = [], [], []
        tree, parser_error = parse_source(code or " ", language)
        if tree is None:
            syntax = {"status": "unavailable", "language": language,
                      "message": parser_error or f"No parser is configured for {language}."}
        elif tree.root_node.has_error:
            syntax = {"status": "failed", "language": language,
                      "message": f"Tree-sitter detected syntax errors or missing syntax nodes in {language} code."}
            findings.append({"severity": "high", "detail": syntax["message"]})
            recommendations.append("Review the reported syntax-error locations and correct the code before running tests.")
        else:
            syntax = {"status": "passed", "language": language,
                      "message": f"Tree-sitter parsed the {language} source without syntax-error nodes."}

        for hypothesis in root_cause.get("root_cause_hypotheses", []):
            lower = hypothesis.lower()
            if "zero denominator" in lower:
                recommendations.append("Check the denominator before division and define behaviour when it is zero.")
                patch_examples.append("Example: if denominator == 0: raise ValueError('denominator must be non-zero')")
            elif "mutable default" in lower:
                recommendations.append("Replace mutable defaults with None and initialise a new object inside the function.")
            elif "bare except" in lower:
                recommendations.append("Catch only expected exception types and preserve unexpected exceptions for diagnosis.")
            elif "dynamic code execution" in lower or "dynamic execution" in lower:
                recommendations.append("Avoid evaluating untrusted input; use explicit parsing and an allow-listed operation map.")
            elif "sql text may be assembled" in lower:
                recommendations.append("Use parameterised queries rather than concatenating untrusted values into SQL statements.")
            elif "command-execution api" in lower:
                recommendations.append("Avoid shell=True and pass command arguments as a structured argument list where possible.")
            elif "deserialisation api" in lower:
                recommendations.append("Use a safe data format/loader and never deserialize untrusted objects without validation.")
            elif "hard-coded secret" in lower:
                recommendations.append("Rotate exposed credentials and load secrets from a protected environment or secret manager.")
            elif "syntax parsing reported" in lower:
                recommendations.append("Correct syntax errors before reviewing runtime behaviour or accepting a fix.")

        if int(prediction.get("predicted_label", 0)) == 1:
            recommendations.insert(0, "Prioritise this issue because the ML model predicts a potential defect.")
        else:
            recommendations.insert(0, "The ML model did not predict a defect; this does not prove the code is defect-free.")
        if len(recommendations) == 1:
            recommendations.append("Create a minimal failing test, inspect the relevant code path and review the root-cause hypotheses.")

        supplied_tests = str(record.get("test_results", "")).strip()
        validation = {"status": "provided_results_to_review" if supplied_tests else "not_run",
                      "message": "Developer-supplied test output received; tests were not executed by this application."
                      if supplied_tests else "Tests were not executed. Run the language's test suite manually and enter the result for review.",
                      "supplied_test_output": supplied_tests}
        return {"recommendations": recommendations, "patch_examples": patch_examples,
                "static_findings": findings, "syntax_validation": syntax,
                "test_validation": validation, "human_review_required": True,
                "patch_applied": False,
                "safety_note": "No source file is modified and no uploaded code or test command is executed."}
