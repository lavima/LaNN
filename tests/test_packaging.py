"""Consistency checks between the package metadata (pyproject.toml) and the code.

The checks parse the source with ``ast`` and never import it, so they also
catch problems that only show up on a fresh install or an older Python.
"""
import ast
import re
import sys
import tomllib
import warnings
from pathlib import Path

from helpers import known_bug

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "lann"
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())

# import name -> distribution name on PyPI
DISTRIBUTION = {"ale_py": "ale-py"}


def third_party_imports():
    """Top-level third-party modules imported anywhere in the lann package."""
    names = set()
    for path in PACKAGE.glob("*.py"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return {n for n in names if n not in sys.stdlib_module_names and n != "lann"}


def declared_dependencies():
    return {re.split(r"[\[<>=!~; ]", d, maxsplit=1)[0].lower() for d in PYPROJECT["project"]["dependencies"]}


def test_every_module_parses():
    """Every source file is valid Python on the running interpreter."""
    for path in PACKAGE.glob("*.py"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # covered by the next test
            ast.parse(path.read_text(), filename=str(path))


@known_bug("BUG-20", r"initializers.py docstring contains invalid escape sequences ('\m')")
def test_no_syntax_warnings():
    """Compiling the sources must not emit SyntaxWarning. Invalid escape
    sequences such as '\\m' in a non-raw docstring warn in Python 3.12+ and
    are planned to become a SyntaxError."""
    for path in sorted(PACKAGE.glob("*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            compile(path.read_text(), str(path), "exec")


def test_core_dependencies_declared():
    """jax and numpy (used by every module) are declared."""
    assert {"jax", "numpy"} <= declared_dependencies()


@known_bug("BUG-19a", "optax, gymnasium, ale-py and kagglehub are imported but not declared as dependencies")
def test_all_imported_packages_declared():
    """Every third-party package imported by lann must be installable through
    pyproject's dependencies (optional extras would also be acceptable)."""
    declared = declared_dependencies()
    for extra in PYPROJECT["project"].get("optional-dependencies", {}).values():
        declared |= {re.split(r"[\[<>=!~; ]", d, maxsplit=1)[0].lower() for d in extra}
    missing = {DISTRIBUTION.get(n, n) for n in third_party_imports()} - declared
    assert not missing, f"undeclared dependencies: {sorted(missing)}"


@known_bug("BUG-19b", "requires-python >=3.8 but the code uses 3.10/3.12-only syntax")
def test_requires_python_matches_syntax():
    """trainer.py nests the same quote type inside an f-string (PEP 701,
    Python 3.12), and several modules evaluate `X | None` annotations at
    runtime (Python 3.10). requires-python must not claim support for older
    versions."""
    spec = PYPROJECT["project"]["requires-python"]
    lower = tuple(int(p) for p in re.search(r">=\s*(\d+)\.(\d+)", spec).groups())
    assert lower >= (3, 12), f"requires-python is '{spec}'"
