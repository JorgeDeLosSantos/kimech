"""Distance domain, analytical derivatives, scaling and mechanism regression."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from kimech import (
    Constraint, DistanceConstraint, Joint, KinematicDriver, Link, Mechanism,
    Point, driver_sensitivity, solve,
)
from kimech._evaluators import EquationDimension, constraint_evaluator
from kimech._geometry_context import GeometryEvaluation, GeometryLayout
from kimech._problem import prepare_problem


def _endpoints():
    m = Mechanism()
    a = m.add_link("a")
    return m, m.ground.add_point("G", (0.0, 0.0)), a.add_point("P", (0.0, 0.0))


def test_distance_registration_is_immutable_ordered_and_not_a_joint():
    m, g, p = _endpoints()
    distance = DistanceConstraint(g, p, np.float64(2.0), name=" span ")
    assert isinstance(distance, Constraint) and not isinstance(distance, Joint)
    assert distance.distance == 2.0 and isinstance(distance.distance, float)
    assert distance.name == "span"
    assert distance.bodies == (g.body, p.body)
    assert m.add_constraint(distance) is distance
    with pytest.raises(FrozenInstanceError):
        distance.distance = 3.0
    with pytest.raises(ValueError, match="already registered"):
        m.add_constraint(distance)
    factory = m.distance(p, g, distance=2.0)
    assert m.constraints[0] is distance and m.constraints[1] is factory
    assert m.joints == ()
    assert m.mobility() == 1
    assert m.validate().is_valid
    assert not m.topology().is_connected
    with pytest.raises(TypeError, match="joint"):
        KinematicDriver(distance, position=1.0)


@pytest.mark.parametrize("invalid", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_distance_rejects_nonpositive_and_nonfinite_targets(invalid):
    m, g, p = _endpoints()
    with pytest.raises(ValueError, match="strictly positive"):
        m.distance(g, p, distance=invalid)
    assert m.constraints == ()


def test_distance_validates_scalar_type_shape_and_name():
    m, g, p = _endpoints()
    with pytest.raises(TypeError, match="numeric scalar"):
        DistanceConstraint(g, p, object())
    with pytest.raises(ValueError, match="scalar"):
        DistanceConstraint(g, p, [1.0])
    with pytest.raises(TypeError, match="Point"):
        DistanceConstraint(g, object(), 1.0)
    with pytest.raises(TypeError, match="name"):
        DistanceConstraint(g, p, 1.0, name=42)
    with pytest.raises(ValueError, match="empty"):
        DistanceConstraint(g, p, 1.0, name=" ")


def test_distance_rejects_same_body_foreign_and_unregistered_references():
    m, g, p = _endpoints()
    with pytest.raises(ValueError, match="distinct bodies"):
        DistanceConstraint(g, m.ground.add_point("Q", (1, 0)), 1.0)
    other = Mechanism()
    with pytest.raises(ValueError, match="same mechanism"):
        DistanceConstraint(g, other.ground.add_point("G", (0, 0)), 1.0)
    forged = Point(p.name, p.body, (0, 0))
    with pytest.raises(ValueError, match="not registered"):
        m.distance(g, forged, distance=1.0)
    orphan = Link(m, "a").add_point("P", (0, 0))
    with pytest.raises(ValueError, match="not registered"):
        m.distance(g, orphan, distance=1.0)
    with pytest.raises(ValueError, match="this mechanism"):
        other.add_constraint(DistanceConstraint(g, p, 1.0))
    assert m.constraints == other.constraints == ()


@pytest.mark.parametrize("case", ["mobile_mobile", "ground_mobile", "mobile_ground"])
def test_distance_evaluator_jacobian_and_bias_against_finite_differences(case):
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    pa, pb = a.add_point("A", (0.7, -0.2)), b.add_point("B", (-0.4, 0.8))
    pg = m.ground.add_point("G", (0.3, -0.5))
    points = {
        "mobile_mobile": (pa, pb),
        "ground_mobile": (pg, pb),
        "mobile_ground": (pa, pg),
    }[case]
    constraint = m.distance(*points, distance=1.35)
    # Reverse body order and evaluate away from the constraint manifold.
    layout = GeometryLayout(m, (b, a))
    q = np.array([1.2, -0.7, 0.4, -0.2, 1.5, -0.8])
    q_dot = np.array([0.6, -0.4, 0.9, -0.2, 0.3, -0.7])
    evaluator = constraint_evaluator(constraint)
    assert evaluator.dimensions == (EquationDimension.LENGTH_SQUARED,)

    def value(state):
        return evaluator.value(GeometryEvaluation(layout, state))

    def jac(state):
        return evaluator.jacobian(GeometryEvaluation(layout, state))

    ctx = GeometryEvaluation(layout, q, q_dot)
    delta = ctx.point(points[1]).value - ctx.point(points[0]).value
    np.testing.assert_allclose(value(q), [delta @ delta - 1.35**2])
    h = 1e-5
    numeric_j = np.column_stack([
        (value(q + h * e) - value(q - h * e)) / (2 * h) for e in np.eye(6)
    ])
    numeric_bias = ((jac(q + h * q_dot) - jac(q - h * q_dot)) / (2 * h)) @ q_dot
    np.testing.assert_allclose(jac(q), numeric_j, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(evaluator.acceleration_bias(ctx), numeric_bias, atol=2e-9, rtol=2e-9)


def test_distance_target_contributes_characteristic_length_and_quadratic_row_scale():
    m, g, p = _endpoints()
    joint = m.revolute(g, p)
    distance = m.distance(g, p, distance=2000.0)
    problem = prepare_problem(m, m.links, m.constraints, KinematicDriver(joint, position=0.0))
    assert problem.scaling.characteristic_length == 2000.0
    assert problem.permanent_row_count == 3
    np.testing.assert_array_equal(problem.scaling.residual_scale, [2000, 2000, 4e6, 1])
    # Coincident points are not a positive-length solution; residual remains
    # nonzero even though the first derivative of the squared equation is zero.
    np.testing.assert_allclose(problem.residual(np.zeros(3), 0.0)[2], -4e6)
    np.testing.assert_allclose(problem.jacobian(np.zeros(3))[2], np.zeros(3))
    assert problem.constraints[1] is distance


def _four_bar(scale, reduced, initial_angle):
    m = Mechanism()
    g_a = m.ground.add_point("A", (0, 0))
    g_d = m.ground.add_point("D", (4 * scale, 0))
    crank, rocker = m.add_link("crank"), m.add_link("rocker")
    crank_a = crank.add_point("A", (0, 0))
    crank_b = crank.add_point("B", (scale, 0))
    rocker_d = rocker.add_point("D", (0, 0))
    rocker_c = rocker.add_point("C", (2 * scale, 0))
    input_joint = m.revolute(g_a, crank_a)
    output_joint = m.revolute(g_d, rocker_d)

    # Independent circle intersection for a consistent upper-branch seed.
    b = scale * np.array([np.cos(initial_angle), np.sin(initial_angle)])
    d = scale * np.array([4.0, 0.0])
    bd = d - b
    length = np.linalg.norm(bd)
    unit = bd / length
    projection = ((3 * scale)**2 - (2 * scale)**2 + length**2) / (2 * length)
    height = np.sqrt((3 * scale)**2 - projection**2)
    c = b + projection * unit + height * np.array([-unit[1], unit[0]])
    angle = lambda vector: np.arctan2(vector[1], vector[0])
    guess = {crank: (0, 0, initial_angle), rocker: (*d, angle(c-d))}
    if reduced:
        distance = m.distance(crank_b, rocker_c, distance=3 * scale)
        assert m.constraints[-1] is distance and m.joints == (input_joint, output_joint)
    else:
        coupler = m.add_link("coupler")
        cb, cc = coupler.add_point("B", (0, 0)), coupler.add_point("C", (3 * scale, 0))
        m.revolute(crank_b, cb)
        m.revolute(cc, rocker_c)
        guess[coupler] = (*b, angle(c-b))
    return m, input_joint, output_joint, rocker_c, guess


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_reduced_four_bar_matches_conventional_positions_velocities_accelerations_and_sensitivity(scale):
    values = np.linspace(0.9, 1.5, 13)
    rates = np.linspace(0.5, 1.1, 13)
    accelerations = np.linspace(-0.4, 0.2, 13)
    results = []
    for reduced in (False, True):
        m, input_joint, output_joint, c, guess = _four_bar(scale, reduced, values[0])
        assert m.mobility() == 1 and m.validate().is_valid
        result = solve(
            m, drivers=KinematicDriver(input_joint, position=values,
                                         velocity=rates, acceleration=accelerations),
            initial_guess=guess,
        )
        diagnostics = result.diagnostics
        assert diagnostics.constraint_row_count == (5 if reduced else 8)
        np.testing.assert_array_equal(diagnostics.instantaneous_mobilities, np.ones(len(values)))
        np.testing.assert_array_equal(diagnostics.driver_ranks, np.ones(len(values)))
        np.testing.assert_array_equal(diagnostics.rank_issues, ["regular"] * len(values))
        if reduced:
            original = m.constraints[-1]
            new = m.distance(original.point_a, original.point_b, distance=original.distance)
            assert result[1:]._constraints[-1] is original
            assert all(item is not new for item in result[1:]._constraints)
        results.append((
            result.joint_coordinates(output_joint),
            result.joint_velocities(output_joint),
            result.joint_accelerations(output_joint),
            result.point_positions(c) / scale,
            result.point_velocities(c) / scale,
            result.point_accelerations(c) / scale,
            driver_sensitivity(result[1:]).point_position_derivatives(c) / scale,
        ))
    for standard, reduced in zip(*results):
        np.testing.assert_allclose(standard, reduced, atol=1e-8, rtol=1e-8)


def test_mixed_prepared_distance_rows_are_ordered_and_unit_invariant():
    normalized = []
    for scale in (1.0, 1000.0):
        m = Mechanism()
        a, b = m.add_link("a"), m.add_link("b")
        g = m.ground.add_point("G", (0, 0))
        pa = a.add_point("P", (0, 0))
        pb = b.add_point("P", (0, 0))
        joint = m.revolute(g, pa)
        distance = m.distance(a.add_point("A", (scale, 0)), pb, distance=4.2 * scale)
        slider = m.prismatic(g, pb, axis_a=(1, 0), axis_b=(1, 0))
        driver = KinematicDriver(joint, position=0.3)
        problem = prepare_problem(m, m.links, m.constraints, driver)
        assert problem.constraints == (joint, distance, slider)
        length, square, angle = (
            EquationDimension.LENGTH, EquationDimension.LENGTH_SQUARED, EquationDimension.ANGLE
        )
        assert problem.equations.dimensions == (length, length, square, length, angle, angle)
        q = np.array([0.2 * scale, -0.1 * scale, 0.3, 2.0 * scale, 0.4 * scale, -0.2])
        q_dot = np.array([0.3 * scale, 0.2 * scale, 0.5, -0.4 * scale, 0.1 * scale, 0.7])
        s = problem.scaling
        normalized.append((
            s.scale_residual(problem.residual(q, 0.3)),
            s.scale_jacobian(problem.jacobian(q)),
            s.scale_rhs(problem.acceleration_rhs(q, q_dot, 0.2)),
        ))
    for meters, millimeters in zip(*normalized):
        np.testing.assert_allclose(meters, millimeters, atol=1e-12, rtol=1e-12)
