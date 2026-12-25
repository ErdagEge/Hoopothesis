"""Keep the layers separate, so models and interfaces can be swapped independently."""

import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "src" / "hoopothesis"
INTERFACE = {"streamlit", "plotly", "dash", "fastapi"}
OUTSIDE_WORLD = {"httpx", "requests", "urllib", "pathlib", "os"}

LATER = ("models", "evaluate", "sim", "forecast")

# What each package may not import. Add new packages here as they arrive.
FORBIDDEN = {
    "data": INTERFACE | {f"hoopothesis.{name}" for name in ("analysis", "league", *LATER)},
    "analysis": INTERFACE | OUTSIDE_WORLD | {"hoopothesis.data"},
    "league": INTERFACE | OUTSIDE_WORLD | {"hoopothesis.data", "hoopothesis.analysis"},
    "models": INTERFACE
    | OUTSIDE_WORLD
    | {"hoopothesis.data", "hoopothesis.evaluate", "hoopothesis.sim", "hoopothesis.forecast"},
    # The simulator takes ratings from any model, so it may not name a specific one.
    "sim": INTERFACE
    | OUTSIDE_WORLD
    | {
        "hoopothesis.data",
        "hoopothesis.evaluate",
        "hoopothesis.forecast",
        "hoopothesis.models.ratings",
    },
    # Backtests must work with any model, so they may not name a specific one.
    "evaluate": INTERFACE
    | OUTSIDE_WORLD
    | {"hoopothesis.data", "hoopothesis.forecast", "hoopothesis.models.ratings"},
    # Puts the others together, but leaves saving to `data` and showing to `app`.
    "forecast": INTERFACE | OUTSIDE_WORLD | {"hoopothesis.data"},
}


def imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found |= {node.module} | {f"{node.module}.{alias.name}" for alias in node.names}
    return found


def test_every_package_has_rules():
    packages = {path.name for path in SOURCE.iterdir() if (path / "__init__.py").exists()}
    assert packages == set(FORBIDDEN)


@pytest.mark.parametrize("package", FORBIDDEN)
def test_layers_stay_separate(package):
    for path in (SOURCE / package).rglob("*.py"):
        for name in imports(path):
            blocked = [f for f in FORBIDDEN[package] if name == f or name.startswith(f + ".")]
            assert not blocked, f"{path.relative_to(SOURCE)} imports {name}"
