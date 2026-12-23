"""Keep the executable 0.8.0 user examples synchronized with the public API."""

from pathlib import Path
import runpy

import pytest


@pytest.mark.parametrize("example", [
    "reduced_four_bar.py", "scotch_yoke.py", "rotating_slot.py",
    "coordinate_coupling.py", "mixed_constraints.py",
])
def test_generalized_example_runs_with_analytical_checks(example):
    path = Path(__file__).resolve().parents[1] / "examples" / example
    runpy.run_path(str(path), run_name="__main__")
