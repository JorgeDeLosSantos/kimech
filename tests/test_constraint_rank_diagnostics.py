"""Permanent constraint rank, local mobility and compatibility regression."""

from types import SimpleNamespace

import numpy as np
import pytest

from kimech import (
    InvalidModelError, KinematicDriver, KinematicSolveError, Mechanism,
    SolveDiagnostics, SolveFailureContext, solve,
)
from kimech.diagnostics import _rank_analysis


def test_rank_analysis_uses_shared_scaled_threshold():
    # Independent relative thresholds used to report rank(J_c)=2, rank(J)=1.
    matrix = np.diag([1e-20, 1e-20, 1.0])
    _, _, rank, permanent, issue = _rank_analysis(matrix, constraint_row_count=2)
    assert (rank, permanent, issue) == (1, 0, "joint_rank_loss")
    assert rank - permanent == 1


def test_rank_metrics_distinguish_permanent_and_driver_dependence():
    diagnostics = SolveDiagnostics(
        [1.0, np.inf, np.inf], [1.0, 0.0, 0.0], [3, 2, 2],
        constraint_ranks=[2, 1, 2], coordinate_count=3, constraint_row_count=2,
        rank_issues=["regular", "joint_rank_loss", "dependent_drivers"],
    )
    assert diagnostics.nominal_mobility == 1
    np.testing.assert_array_equal(diagnostics.constraint_ranks, [2, 1, 2])
    np.testing.assert_array_equal(diagnostics.joint_ranks, [2, 1, 2])
    np.testing.assert_array_equal(diagnostics.instantaneous_mobilities, [1, 2, 1])
    np.testing.assert_array_equal(diagnostics.constraint_rank_deficiencies, [0, 1, 0])
    np.testing.assert_array_equal(diagnostics.driver_ranks, [1, 1, 0])
    assert diagnostics.summary().minimum_constraint_rank == 1
    for values in (diagnostics.constraint_ranks, diagnostics.instantaneous_mobilities,
                   diagnostics.constraint_rank_deficiencies, diagnostics.driver_ranks):
        values[0] = 99
    assert diagnostics.constraint_ranks[0] == 2
    assert diagnostics.instantaneous_mobilities[0] == 1
    assert diagnostics.constraint_rank_deficiencies[0] == 0
    assert diagnostics.driver_ranks[0] == 1


def test_legacy_diagnostic_constructor_and_missing_metadata():
    legacy = SolveDiagnostics([1.0], [1.0], [3], joint_ranks=[2])
    np.testing.assert_array_equal(legacy.constraint_ranks, [2])
    np.testing.assert_array_equal(legacy.driver_ranks, [1])
    assert legacy.instantaneous_mobilities is None
    assert legacy.constraint_rank_deficiencies is None
    assert legacy.nominal_mobility is None
    empty = SolveDiagnostics([], [], [])
    assert empty.constraint_ranks is None
    assert empty.driver_ranks is None
    assert empty.summary().minimum_constraint_rank is None
    with pytest.raises(ValueError, match="not both"):
        SolveDiagnostics([1.0], [1.0], [3], joint_ranks=[2], constraint_ranks=[2])
    with pytest.raises(ValueError, match="cannot exceed full rank"):
        SolveDiagnostics([1.0], [1.0], [1], constraint_ranks=[2])


def _single_revolute():
    m = Mechanism()
    a = m.add_link("a")
    j = m.revolute(m.ground.add_point("G", (0, 0)), a.add_point("P", (0, 0)))
    return m, a, j


def test_solved_mobility_metadata_survives_slicing_and_model_extension():
    m, a, j = _single_revolute()
    result = solve(
        m, drivers=KinematicDriver(j, position=[0.1, 0.2, 0.3]),
        initial_guess={a: (0, 0, 0)},
    )
    m.revolute(j.point_a, j.point_b, name="added")
    assert m.mobility() == -1
    diagnostics = result[1:].diagnostics
    assert diagnostics.coordinate_count == 3
    assert diagnostics.constraint_row_count == 2
    assert diagnostics.nominal_mobility == 1
    np.testing.assert_array_equal(diagnostics.instantaneous_mobilities, [1, 1])
    np.testing.assert_array_equal(diagnostics.driver_ranks, [1, 1])
    empty = result[:0].diagnostics
    assert empty.nominal_mobility == 1
    assert empty.instantaneous_mobilities.shape == (0,)


def test_negative_nominal_mobility_is_not_a_negative_driver_requirement():
    m, a, j = _single_revolute()
    m.revolute(j.point_a, j.point_b, name="added")
    assert m.validate().is_valid
    with pytest.raises(InvalidModelError, match="negative nominal mobility"):
        solve(m, drivers=KinematicDriver(j, position=0.0), initial_guess={a: (0, 0, 0)})


def test_failure_context_preserves_rank_aliases():
    context = SolveFailureContext(
        stage="velocity", failure_kind="joint_rank_loss",
        rank_issue="joint_rank_loss", joint_rank=1, rank=2,
    )
    assert context.constraint_rank == context.joint_rank == 1
    assert context.driver_rank == 1
    assert SolveFailureContext(stage="position").driver_rank is None


def test_rejected_position_reports_candidate_ranks_without_singularity_classification(monkeypatch):
    m, a, j = _single_revolute()

    def failed_root(fun, x0, *, jac, method):
        return SimpleNamespace(x=x0, success=False, message="deliberate failure")

    monkeypatch.setattr("kimech.solver.optimize.root", failed_root)
    with pytest.raises(KinematicSolveError) as captured:
        solve(m, drivers=KinematicDriver(j, position=0.2), initial_guess={a: (0, 0, 0)})
    context = captured.value.context
    assert context.failure_kind == "nonconvergence"
    assert context.rank_issue is None
    assert context.constraint_rank == 2
    assert context.driver_rank == 1
