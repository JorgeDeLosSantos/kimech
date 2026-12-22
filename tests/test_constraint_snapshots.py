"""Result snapshots distinguish analysis constraints from geometric queries."""

import numpy as np
import pytest

from kimech import Configuration, KinematicDriver, KinematicSolution, Mechanism, driver_sensitivity, solve
import kimech.sensitivity as sensitivity_module


def _model():
    m = Mechanism()
    body = m.add_link("body")
    g = m.ground.add_point("O", (0, 0))
    p = body.add_point("O", (0, 0))
    joint = m.revolute(g, p, name="input")
    return m, body, joint


def test_result_constructors_capture_constraint_snapshot():
    m, body, joint = _model()
    driver = KinematicDriver(joint, position=0.2)
    config = Configuration(m, [0, 0, 0.2], drivers=driver)
    solution = KinematicSolution(m, driver, [[0, 0, 0.2]])
    new = m.revolute(m.ground["O"], body["O"], name="added")
    assert config._constraints == (joint,)
    assert solution._constraints == (joint,)
    assert solution[0]._constraints is solution._constraints
    assert solution[:]._constraints is solution._constraints
    # A registered joint on known bodies can still be measured geometrically.
    assert config.joint_coordinate(new) == pytest.approx(0.2)
    assert solution.joint_coordinates(new)[0] == pytest.approx(0.2)


def test_sensitivity_prepares_once_from_sliced_original_constraints(monkeypatch):
    m, body, joint = _model()
    result = solve(
        m, drivers=KinematicDriver(joint, position=[0.2, 0.4, 0.6]),
        initial_guess={body: (0, 0, 0.2)},
    )
    # Add a redundant permanent constraint connecting only existing bodies.
    new = m.revolute(m.ground["O"], body["O"], name="added")
    subset = result[1:]
    assert subset._constraints is result._constraints
    assert subset[0]._constraints is result._constraints

    prepared = []
    evaluated = []
    original_prepare = sensitivity_module.prepare_problem
    original_tangent = sensitivity_module.solve_prepared_tangent

    def record_prepare(*args, **kwargs):
        problem = original_prepare(*args, **kwargs)
        prepared.append(problem)
        return problem

    def record_tangent(problem, *args, **kwargs):
        evaluated.append(problem)
        return original_tangent(problem, *args, **kwargs)

    monkeypatch.setattr(sensitivity_module, "prepare_problem", record_prepare)
    monkeypatch.setattr(sensitivity_module, "solve_prepared_tangent", record_tangent)
    sensitivity = driver_sensitivity(subset)
    assert len(prepared) == 1
    assert prepared[0].constraints is result._constraints
    assert len(evaluated) == 2
    assert all(problem is prepared[0] for problem in evaluated)
    np.testing.assert_allclose(sensitivity.coordinate_derivatives, [[0, 0, 1], [0, 0, 1]])
    np.testing.assert_allclose(sensitivity.joint_coordinate_derivatives(joint), [1, 1])
    with pytest.raises(ValueError, match="snapshot"):
        sensitivity.joint_coordinate_derivatives(new)
    assert sensitivity._configuration(0)._constraints is result._constraints


def test_solver_result_uses_prepared_constraint_snapshot_even_if_model_grows(monkeypatch):
    import kimech.solver as solver_module

    m, body, joint = _model()
    original = solver_module.prepare_problem

    def extend_after_preparation(*args, **kwargs):
        problem = original(*args, **kwargs)
        m.revolute(m.ground["O"], body["O"], name="added")
        return problem

    monkeypatch.setattr(solver_module, "prepare_problem", extend_after_preparation)
    result = solve(m, drivers=KinematicDriver(joint, position=0.2), initial_guess={body: (0, 0, 0)})
    assert len(m.constraints) == 2
    assert result._constraints == (joint,)
    assert result[0]._constraints is result._constraints
    np.testing.assert_allclose(driver_sensitivity(result).coordinate_derivatives, [[0, 0, 1]])
