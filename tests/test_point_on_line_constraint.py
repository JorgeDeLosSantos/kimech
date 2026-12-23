"""Point-on-line domain, derivatives and analytical mechanism examples."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from kimech import (
    Constraint, Joint, KinematicDriver, Link, Mechanism, Point,
    PointOnLineConstraint, driver_sensitivity, solve,
)
from kimech._evaluators import EquationDimension, constraint_evaluator
from kimech._geometry_context import GeometryEvaluation, GeometryLayout


def _points():
    m = Mechanism()
    a = m.add_link("a")
    return m, a.add_point("P", (0.4, 0.2)), m.ground.add_point("G", (0, 0))


def test_point_on_line_registration():
    m, p, g = _points()
    c = PointOnLineConstraint(p, g, [3, 4], name=" slot ")
    assert isinstance(c, Constraint) and not isinstance(c, Joint)
    assert c.axis == (0.6, 0.8)
    assert c.name == "slot"
    assert c.bodies == (p.body, g.body)
    assert m.add_constraint(c) is c
    with pytest.raises(FrozenInstanceError):
        c.axis = (1, 0)
    with pytest.raises(ValueError, match="already registered"):
        m.add_constraint(c)
    assert m.constraints == (c,) and m.joints == ()
    assert m.mobility() == 2 and m.validate().is_valid
    assert not m.topology().is_connected
    with pytest.raises(TypeError, match="joint"):
        KinematicDriver(c, position=0)
    reverse = m.point_on_line(g, p, axis=(1, 0))
    assert m.constraints[1] is reverse


@pytest.mark.parametrize("axis", [(0, 0), (1,), (1, 2, 3), (np.nan, 1), (1, np.inf)])
def test_invalid_axes(axis):
    m, p, g = _points()
    with pytest.raises(ValueError):
        m.point_on_line(p, g, axis=axis)
    assert m.constraints == ()


@pytest.mark.parametrize("magnitude", [1e-300, 1.0, 1e308])
def test_axis_normalization_is_independent_of_magnitude(magnitude):
    m, p, g = _points()
    c = m.point_on_line(p, g, axis=(magnitude, magnitude))
    np.testing.assert_allclose(c.axis, np.array([1, 1]) / np.sqrt(2))


def test_invalid_points_and_name():
    m, p, g = _points()
    other = Mechanism()
    with pytest.raises(TypeError, match="Point"):
        PointOnLineConstraint(object(), g, (1, 0))
    with pytest.raises(ValueError, match="distinct bodies"):
        PointOnLineConstraint(p, p, (1, 0))
    with pytest.raises(ValueError, match="same mechanism"):
        PointOnLineConstraint(p, other.ground.add_point("G", (0, 0)), (1, 0))
    with pytest.raises(ValueError, match="not registered"):
        m.point_on_line(Point(p.name, p.body, (0, 0)), g, axis=(1, 0))
    with pytest.raises(ValueError, match="not registered"):
        m.point_on_line(p, Link(m, "orphan").add_point("P", (0, 0)), axis=(1, 0))
    with pytest.raises(ValueError, match="this mechanism"):
        other.add_constraint(PointOnLineConstraint(p, g, (1, 0)))
    with pytest.raises(TypeError, match="name"):
        PointOnLineConstraint(p, g, (1, 0), name=42)
    with pytest.raises(ValueError, match="empty"):
        PointOnLineConstraint(p, g, (1, 0), name=" ")
    assert m.constraints == other.constraints == ()


@pytest.mark.parametrize("case", ["mobile_mobile", "ground_line", "ground_point"])
def test_line_derivatives_off_manifold(case):
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    pa, pb = a.add_point("A", (0.7, -0.2)), b.add_point("B", (-0.4, 0.8))
    pg = m.ground.add_point("G", (0.3, -0.5))
    p, anchor = {"mobile_mobile": (pa, pb), "ground_line": (pa, pg),
                 "ground_point": (pg, pb)}[case]
    c = m.point_on_line(p, anchor, axis=(3, 4))
    layout = GeometryLayout(m, (b, a))
    q = np.array([1.2, -0.7, 0.4, -0.2, 1.5, -0.8])
    q_dot = np.array([0.6, -0.4, 0.9, -0.2, 0.3, -0.7])
    evaluator = constraint_evaluator(c)
    assert evaluator.dimensions == (EquationDimension.LENGTH,)

    def value(state):
        return evaluator.value(GeometryEvaluation(layout, state))

    def jac(state):
        return evaluator.jacobian(GeometryEvaluation(layout, state))

    ctx = GeometryEvaluation(layout, q, q_dot)
    angle = 0 if anchor.body is m.ground else q[2]
    ca, sa = np.cos(angle), np.sin(angle)
    n = np.array([[ca, -sa], [sa, ca]]) @ np.array([-0.8, 0.6])
    delta = ctx.point(p).value - ctx.point(anchor).value
    np.testing.assert_allclose(value(q), [n @ delta])
    h = 1e-5
    numeric_j = np.column_stack([
        (value(q + h * e) - value(q - h * e)) / (2 * h) for e in np.eye(6)
    ])
    numeric_bias = ((jac(q + h * q_dot) - jac(q - h * q_dot)) / (2 * h)) @ q_dot
    np.testing.assert_allclose(jac(q), numeric_j, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(evaluator.acceleration_bias(ctx), numeric_bias, atol=2e-9, rtol=2e-9)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_scotch_yoke_analytical_solution(scale):
    m = Mechanism()
    crank, yoke = m.add_link("crank"), m.add_link("yoke")
    g = m.ground.add_point("O", (0, 0))
    o = crank.add_point("O", (0, 0))
    r = 1.2 * scale
    pin = crank.add_point("P", (r, 0))
    y = yoke.add_point("Y", (0, 0))
    drive = m.revolute(g, o)
    slider = m.prismatic(g, y, axis_a=(1, 0), axis_b=(1, 0))
    m.point_on_line(pin, y, axis=(0, 1))
    theta = np.linspace(0.3, 1.7, 15)
    omega = np.linspace(0.7, 1.1, 15)
    alpha = np.linspace(-0.2, 0.3, 15)
    assert m.mobility() == 1 and m.validate().is_valid
    result = solve(m, drivers=KinematicDriver(drive, position=theta, velocity=omega,
                                             acceleration=alpha),
                   initial_guess={crank: (0, 0, theta[0]), yoke: (r*np.cos(theta[0]), 0, 0)})
    np.testing.assert_allclose(result.joint_coordinates(slider)/r, np.cos(theta), atol=1e-8)
    np.testing.assert_allclose(result.joint_velocities(slider)/r, -np.sin(theta)*omega, atol=1e-8)
    np.testing.assert_allclose(result.joint_accelerations(slider)/r,
                               -np.cos(theta)*omega**2 - np.sin(theta)*alpha, atol=1e-8)
    np.testing.assert_allclose(driver_sensitivity(result).joint_coordinate_derivatives(slider).ravel()/r,
                               -np.sin(theta), atol=1e-8)
    assert result.diagnostics.constraint_row_count == 5
    np.testing.assert_array_equal(result.diagnostics.rank_issues, ["regular"] * len(theta))


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_rotating_slot_analytical_solution(scale):
    m = Mechanism()
    crank, guide = m.add_link("crank"), m.add_link("guide")
    r, a = 1.2*scale, 3*scale
    o = m.ground.add_point("O", (0, 0))
    g = m.ground.add_point("A", (a, 0))
    c = crank.add_point("O", (0, 0))
    pin = crank.add_point("P", (r, 0))
    anchor = guide.add_point("A", (0, 0))
    drive = m.revolute(o, c)
    output = m.revolute(g, anchor)
    m.point_on_line(pin, anchor, axis=(1, 0))
    theta = np.linspace(0.5, 1.8, 14)
    omega = np.linspace(0.8, 1.2, 14)
    alpha = np.linspace(-0.3, 0.2, 14)
    v = np.column_stack((r*np.cos(theta)-a, r*np.sin(theta)))
    tangent = r*np.column_stack((-np.sin(theta), np.cos(theta)))
    v_dot = tangent*omega[:, None]
    v_ddot = tangent*alpha[:, None] - r*np.column_stack((np.cos(theta), np.sin(theta)))*omega[:, None]**2
    angle = np.arctan2(v[:, 1], v[:, 0])
    cross = lambda x, y: x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]
    dot = lambda x, y: np.sum(x*y, axis=1)
    length_sq = dot(v, v)
    w = cross(v, v_dot)/length_sq
    acc = cross(v, v_ddot)/length_sq - 2*dot(v, v_dot)*cross(v, v_dot)/length_sq**2
    assert m.mobility() == 1 and m.validate().is_valid
    result = solve(m, drivers=KinematicDriver(drive, position=theta, velocity=omega,
                                             acceleration=alpha),
                   initial_guess={crank: (0, 0, theta[0]), guide: (a, 0, angle[0])})
    np.testing.assert_allclose(result.joint_coordinates(output), angle, atol=1e-8)
    np.testing.assert_allclose(result.joint_velocities(output), w, atol=1e-8)
    np.testing.assert_allclose(result.joint_accelerations(output), acc, atol=1e-8)
    np.testing.assert_allclose(driver_sensitivity(result).joint_coordinate_derivatives(output).ravel(),
                               cross(v, tangent)/length_sq, atol=1e-8)
    assert result.diagnostics.constraint_row_count == 5
    np.testing.assert_array_equal(result.diagnostics.rank_issues, ["regular"] * len(theta))
