"""Contract and regression tests for prepared kinematic problems."""

import numpy as np
import pytest

from kimech import KinematicDriver, Mechanism
from kimech._constraints import acceleration_rhs, jacobian, residual
from kimech._evaluators import EquationDimension
from kimech._problem import prepare_problem
from kimech._scaling import _equation_scales, build_numerical_scaling


def _fixture(factor=1.0):
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    g = m.ground.add_point("G", factor * np.array([0.2, -0.4]))
    p = a.add_point("P", factor * np.array([0.8, -0.3]))
    r = b.add_point("R", factor * np.array([-0.5, 0.7]))
    j1 = m.revolute(g, p)
    j2 = m.prismatic(p, r, axis_a=(0.6, 0.8), axis_b=(-0.8, 0.6))
    drivers = (KinematicDriver(j2, position=0.3 * factor), KinematicDriver(j1, position=-0.4))
    q = np.array([1.7 * factor, -0.5 * factor, -0.65, 0.2 * factor, 0.8 * factor, 0.43])
    q_dot = np.array([0.8 * factor, 0.2 * factor, -0.4, -0.3 * factor, 0.5 * factor, 1.2])
    return m, (b, a), (j2, j1), drivers, q, q_dot


def test_prepared_problem_matches_existing_assembly_across_samples():
    m, links, joints, drivers, q, q_dot = _fixture()
    problem = prepare_problem(m, links, joints, drivers)
    assert problem.coordinate_count == problem.equation_count == 6
    assert problem.permanent_row_count == 4
    assert problem.links == links
    assert problem.constraints == joints
    assert problem.drivers == drivers
    for delta in (0.0, 0.1, -0.2):
        state = q + delta
        u = [0.3 + delta, -0.4 - delta]
        rates = [-0.1 + delta, 0.2]
        np.testing.assert_allclose(problem.residual(state, u), residual(m, links, joints, drivers, state, u))
        np.testing.assert_allclose(problem.jacobian(state), jacobian(m, links, joints, drivers, state, u))
        np.testing.assert_allclose(
            problem.acceleration_rhs(state, q_dot, rates),
            acceleration_rhs(m, links, joints, drivers, state, q_dot, u, rates),
        )
        np.testing.assert_array_equal(problem.velocity_rhs(rates), [0, 0, 0, 0, *rates])
    old_scaling = build_numerical_scaling(m, links, joints, drivers)
    np.testing.assert_array_equal(problem.scaling.coordinate_scale, old_scaling.coordinate_scale)
    np.testing.assert_array_equal(problem.scaling.residual_scale, old_scaling.residual_scale)


def test_equation_scaling_supports_all_dimensions():
    dim = EquationDimension
    np.testing.assert_array_equal(
        _equation_scales(3.0, [dim.LENGTH, dim.LENGTH_SQUARED, dim.ANGLE, dim.DIMENSIONLESS]),
        [3.0, 9.0, 1.0, 1.0],
    )


def test_prepared_problem_is_invariant_to_linear_unit_change():
    normalized = []
    for factor in (1.0, 1000.0):
        m, links, joints, drivers, q, q_dot = _fixture(factor)
        problem = prepare_problem(m, links, joints, drivers)
        s = problem.scaling
        normalized.append((
            s.scale_residual(problem.residual(q, [0.3 * factor, -0.4])),
            s.scale_jacobian(problem.jacobian(q)),
            s.scale_rhs(problem.acceleration_rhs(q, q_dot, [-0.1 * factor, 0.2])),
        ))
    for a, b in zip(*normalized):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


def test_prepared_problem_retains_order_after_model_additions():
    m, links, joints, drivers, q, _ = _fixture()
    problem = prepare_problem(m, links, joints, drivers)
    before = problem.jacobian(q)
    new_link = m.add_link("new")
    m.revolute(m.ground["G"], new_link.add_point("P", (20, 30)))
    np.testing.assert_array_equal(problem.jacobian(q), before)
    assert problem.equation_count == 6
    assert problem.links == links
    assert problem.constraints == joints


def test_preparation_rejects_mismatched_snapshots_and_samples():
    m, links, joints, drivers, q, _ = _fixture()
    with pytest.raises(ValueError, match="constraints snapshot"):
        prepare_problem(m, links, joints[:1], drivers)
    with pytest.raises(ValueError, match="duplicates"):
        prepare_problem(m, links, (*joints, joints[0]), drivers)
    problem = prepare_problem(m, links, joints, drivers)
    with pytest.raises(ValueError, match="shape"):
        problem.residual(q, 1.0)
    with pytest.raises(ValueError, match="finite"):
        problem.velocity_rhs([0.0, np.nan])
    with pytest.raises(ValueError, match="shape"):
        problem.jacobian(q[:3])


def test_prepared_problem_accepts_single_driver_scalar_and_rectangular_system():
    m, links, joints, drivers, q, _ = _fixture()
    problem = prepare_problem(m, links, joints, drivers[0])
    assert problem.coordinate_count == 6
    assert problem.equation_count == 5
    np.testing.assert_array_equal(problem.velocity_rhs(0.2), [0, 0, 0, 0, 0.2])
    np.testing.assert_allclose(
        problem.residual(q, 0.3), residual(m, links, joints, drivers[0], q, 0.3)
    )
