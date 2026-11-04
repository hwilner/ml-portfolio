#!/usr/bin/env python3
"""Check that the counts quoted in the documentation match the repository.

The README, SKILLS.md, BUGFIXES.md and RETROSPECTIVE.md all quote how many
tests and doctests the repository has. Those numbers are the reader's only
evidence that the claims are current, and they drift every time a test is
added: a document that says "48 behavioural tests" keeps saying it long
after the fifty-ninth exists.

This tool derives the counts from the repository itself and compares them
with every number the documents quote, so a stale count fails the build
instead of quietly misleading a reader.

Counts are defined as follows, and the definitions are the ones the
documents already use:

* **behavioural tests** - functions named ``test_*`` under ``tests/``.
* **package doctests** - ``>>>`` example lines under ``src/ml_from_scratch/``.
* **module doctests** - modules under ``src/`` whose own docstring carries a
  ``>>>`` example.
* **fetch-script doctests** - ``>>>`` example lines in ``scripts/fetch_data.py``.

Usage:
    python tools/check_doc_test_count.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Each pattern finds a quoted count in a line of prose, and names the count
# it must equal. The patterns are deliberately specific: "48 behavioural
# tests" and "48 package tests" must not be confused with "48 tests", and
# "2 fetch-script doctests" must not be read as a bare doctest count.
PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(\d+) behavioural tests"), "behavioural tests"),
    (re.compile(r"(\d+) package tests"), "behavioural tests"),
    (re.compile(r"(\d+) tests\b"), "behavioural tests"),
    (re.compile(r"(\d+) doctests\b"), "package doctests"),
    (re.compile(r"(\d+) module doctests"), "module doctests"),
    (re.compile(r"(\d+) fetch-script doctests"), "fetch-script doctests"),
)

# A bare "N doctests" means the package's doctests, except on a line that
# names the fetch script and does not already quote a fetch-script count,
# where it means the fetch script's. Both counts appear in the same
# documents, and one line quotes both, so the line has to be read.
FETCH_SCRIPT_MARKERS = ("fetch_data", "fetch-script")
FETCH_SCRIPT_COUNT = re.compile(r"\d+ fetch-script doctests")


def count_behavioural_tests() -> int:
    """Count the test functions under ``tests/``.

    Returns:
        int: Number of functions whose name starts with ``test_``.
    """
    total = 0
    for path in sorted((ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                total += 1
    return total


def count_example_lines(path: Path) -> int:
    """Count the ``>>>`` example lines in one file.

    Args:
        path: File to inspect.

    Returns:
        int: Number of lines containing the ``>>>`` prompt.
    """
    return path.read_text(encoding="utf-8").count(">>>")


def count_package_doctests() -> int:
    """Count the ``>>>`` example lines under ``src/ml_from_scratch/``.

    Returns:
        int: Number of doctest example lines in the package.
    """
    total = 0
    for path in sorted((ROOT / "src" / "ml_from_scratch").rglob("*.py")):
        total += count_example_lines(path)
    return total


def count_module_doctests() -> int:
    """Count the modules under ``src/`` that carry a module-level example.

    Returns:
        int: Number of modules whose own docstring contains a ``>>>`` prompt.
    """
    total = 0
    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstring = ast.get_docstring(tree)
        if docstring and ">>>" in docstring:
            total += 1
    return total


def count_fetch_doctests() -> int:
    """Count the ``>>>`` example lines in ``scripts/fetch_data.py``.

    Returns:
        int: Number of doctest example lines in the fetch script.
    """
    return count_example_lines(ROOT / "scripts" / "fetch_data.py")


def markdown_files() -> list[Path]:
    """List the Markdown documents in the repository.

    Returns:
        list[Path]: Sorted paths of every ``.md`` file outside ``.git``.
    """
    return sorted(
        path
        for path in ROOT.rglob("*.md")
        if ".git" not in path.parts and "node_modules" not in path.parts
    )


def find_mismatches(expected: dict[str, int]) -> list[str]:
    """Compare every quoted count in the documents with the repository.

    Args:
        expected: Mapping from count name to the value the repository holds.

    Returns:
        list[str]: One message per stale count, empty when all are current.
    """
    problems: list[str] = []
    for path in markdown_files():
        relative = path.relative_to(ROOT)
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            about_fetch_script = any(m in line for m in FETCH_SCRIPT_MARKERS) and not (
                FETCH_SCRIPT_COUNT.search(line)
            )
            for pattern, kind in PATTERNS:
                if kind == "package doctests" and about_fetch_script:
                    kind = "fetch-script doctests"
                for match in pattern.finditer(line):
                    quoted = int(match.group(1))
                    if quoted != expected[kind]:
                        problems.append(
                            f"{relative}:{line_number}: quotes {quoted} {kind}, "
                            f"but the repository has {expected[kind]}"
                        )
    return problems


def main() -> int:
    """Check the documented counts against the repository.

    Returns:
        int: ``0`` when every quoted count is current, ``1`` otherwise.
    """
    expected = {
        "behavioural tests": count_behavioural_tests(),
        "package doctests": count_package_doctests(),
        "module doctests": count_module_doctests(),
        "fetch-script doctests": count_fetch_doctests(),
    }

    problems = find_mismatches(expected)

    print("counts in the repository:")
    for kind, value in expected.items():
        print(f"  {value:>4}  {kind}")

    if problems:
        print(f"\n{len(problems)} stale count(s) in the documentation:")
        for problem in problems:
            print(f"  {problem}")
        return 1

    print("\nevery count quoted in the documentation is current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
