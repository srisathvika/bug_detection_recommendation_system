from __future__ import annotations

from typing import Any

LANGUAGE_ALIASES = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "javascript": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "tsx": "tsx",
    "typescript": "typescript",
    "java": "java",
    "c": "c",
    "h": "c",
    "c++": "cpp",
    "cpp": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "php": "php",
    "rb": "ruby",
    "ruby": "ruby",
    "go": "go",
    "golang": "go",
}

SUPPORTED_LANGUAGES = ("python", "javascript", "typescript", "java", "c", "cpp", "php", "ruby", "go")


def normalise_language(language: str | None) -> str:
    value = (language or "python").strip().lower()
    return LANGUAGE_ALIASES.get(value, value)


def parse_source(source_code: str, language: str) -> tuple[Any | None, str | None]:
    """Parse source using the Tree-sitter grammars from tree-sitter-language-pack.

    Returns (tree, None) on success or (None, explanatory_error) when the grammar
    package/grammar is unavailable. A returned tree may still contain syntax errors;
    callers should inspect root_node.has_error.
    """
    language = normalise_language(language)
    if language not in SUPPORTED_LANGUAGES:
        return None, f"No Tree-sitter grammar is configured for '{language}'."
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        return None, (
            "Tree-sitter support is not installed. Install project dependencies with "
            "`python -m pip install -e \".[dev,huggingface]\"`."
        )
    try:
        parser = get_parser(language)
        tree = parser.parse(source_code.encode("utf-8"))
        return tree, None
    except Exception as exc:  # grammar/package errors should be reported, not crash the workflow
        return None, f"Could not initialise the {language} parser: {exc}"


def walk_nodes(root: Any):
    """Yield every Tree-sitter node in depth-first order."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(getattr(node, "children", [])))
