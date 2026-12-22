"""Relative orientation and structural scalar-count API."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from kimech import (
    Constraint, Joint, KinematicDriver, Link, Mechanism, RelativeAngleConstraint,
    driver_sensitivity, solve,
)
from kimech._constraint_references import constraint_references
from kimech._evaluators import EquationDimension, constraint_evaluator
from kimech._geometry_context import GeometryEvaluation, GeometryLayout


def test_angle_registration_without_points():
    m = Mechanism()
    a = m.add_link("a")
    c = RelativeAngleConstraint(m.ground, a, np.float64(-0.3), " orientation ")
    assert c.angle == -0.3 and c.name == "orientation"
    assert isinstance(c, Constraint) and not isinstance(c, Joint)
    refs = constraint_references(c)
    assert refs.bodies == (m.ground, a)
    assert refs.points == refs.joints == ()
    assert m.add_constraint(c) is c
    assert m.constraints == (c,) and m.joints == ()
    assert m.coordinate_count == 3 and m.constraint_equation_count == 1
    assert m.mobility() == m.validate().mobility == 2
    assert m.validate().is_valid
    assert not m.topology().is_connected
    with pytest.raises(FrozenInstanceError):
        c.angle = 1
    with pytest.raises(ValueError, match="already registered"):
        m.add_constraint(c)
    with pytest.raises(TypeError, match="joint"):
        KinematicDriver(c, position=0)
    assert m.relative_angle(a, m.ground, angle=0).angle == 0


@pytest.mark.parametrize("angle", [np.nan, np.inf, -np.inf])
def test_reject_nonfinite_angle(angle):
    m = Mechanism()
    a = m.add_link("a")
    with pytest.raises(ValueError, match="finite"):
        m.relative_angle(m.ground, a, angle=angle)
    assert m.constraints == ()


def test_reject_invalid_bodies_angles_and_names():
    m, other = Mechanism(), Mechanism()
    a = m.add_link("a")
    with pytest.raises(TypeError, match="bodies"):
        RelativeAngleConstraint(a, object(), 0)
    with pytest.raises(ValueError, match="distinct"):
        RelativeAngleConstraint(a, a, 0)
    with pytest.raises(ValueError, match="same mechanism"):
        RelativeAngleConstraint(a, other.ground, 0)
    with pytest.raises(ValueError, match="not registered"):
        m.relative_angle(a, Link(m, "a"), angle=0)
    with pytest.raises(ValueError, match="this mechanism"):
        other.add_constraint(RelativeAngleConstraint(m.ground, a, 0))
    with pytest.raises(ValueError, match="scalar"):
        m.relative_angle(m.ground, a, angle=[0])
    with pytest.raises(TypeError, match="numeric scalar"):
        m.relative_angle(m.ground, a, angle=object())
    with pytest.raises(TypeError, match="name"):
        m.relative_angle(m.ground, a, angle=0, name=3)
    with pytest.raises(ValueError, match="empty"):
        m.relative_angle(m.ground, a, angle=0, name=" ")
    assert m.constraints == other.constraints == ()


@pytest.mark.parametrize("case", ["mobile_mobile", "ground_a", "ground_b"])
def test_relative_rotation_is_unwrapped_with_constant_jacobian(case):
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    bodies, expected_j, relative = {
        "mobile_mobile": ((a, b), [0, 0, 1, 0, 0, -1], -4.0-8.0),
        "ground_a": ((m.ground, a), [0, 0, 0, 0, 0, 1], 8.0),
        "ground_b": ((b, m.ground), [0, 0, -1, 0, 0, 0], 4.0),
    }[case]
    target = 7.3
    c = m.relative_angle(*bodies, angle=target)
    e = constraint_evaluator(c)
    layout = GeometryLayout(m, (b, a))
    q = np.array([1, 2, -4, 3, 5, 8.0])
    v = np.array([0.2, 0.1, 1.1, -0.4, 0.2, 0.8])
    ctx = GeometryEvaluation(layout, q, v)
    assert e.dimensions == (EquationDimension.ANGLE,)
    np.testing.assert_allclose(e.value(ctx), [relative-target])
    np.testing.assert_array_equal(e.jacobian(ctx), [expected_j])
    np.testing.assert_array_equal(e.acceleration_bias(ctx), [0.0])
    h = 1e-5
    numeric_j = np.column_stack([
        (e.value(GeometryEvaluation(layout, q+h*d)) -
         e.value(GeometryEvaluation(layout, q-h*d)))/(2*h) for d in np.eye(6)
    ])
    np.testing.assert_allclose(e.jacobian(ctx), numeric_j, atol=2e-10)
    np.testing.assert_array_equal(
        e.jacobian(GeometryEvaluation(layout, q+h*v)),
        e.jacobian(GeometryEvaluation(layout, q-h*v)),
    )


def test_angle_and_line_reproduce_prismatic_equations_with_rotating_axes():
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    pa, pb = a.add_point("P", (0.7, -0.3)), b.add_point("P", (0.2, 0.4))
    alpha, beta = 0.4, -0.7
    axis_a = (np.cos(alpha), np.sin(alpha))
    axis_b = (np.cos(beta), np.sin(beta))
    prism = m.prismatic(pa, pb, axis_a=axis_a, axis_b=axis_b)
    line = m.point_on_line(pb, pa, axis=axis_a)
    angle = m.relative_angle(a, b, angle=alpha-beta)
    layout = GeometryLayout(m, (b, a))
    ctx = GeometryEvaluation(layout, [1, 2, 0.8, -0.4, 0.5, -0.6],
                             [0.3, 0.1, 0.9, -0.5, 0.2, -0.7])
    p, l, r = [constraint_evaluator(item) for item in (prism, line, angle)]
    assert p.dimensions == l.dimensions + r.dimensions
    np.testing.assert_allclose(p.value(ctx), np.concatenate((l.value(ctx), r.value(ctx))))
    np.testing.assert_allclose(p.jacobian(ctx), np.vstack((l.jacobian(ctx), r.jacobian(ctx))))
    np.testing.assert_allclose(p.acceleration_bias(ctx),
                               np.concatenate((l.acceleration_bias(ctx), r.acceleration_bias(ctx))))


def _yoke(scale, decomposed, orientation):
    m = Mechanism()
    crank, yoke = m.add_link("crank"), m.add_link("yoke")
    g = m.ground.add_point("O", (0, 0))
    pin = crank.add_point("P", (1.2*scale, 0))
    anchor = yoke.add_point("Y", (0, 0))
    ja = m.revolute(g, crank.add_point("O", (0, 0)))
    axis = (np.cos(orientation), -np.sin(orientation))
    if decomposed:
        m.point_on_line(anchor, g, axis=(1, 0))
        m.relative_angle(m.ground, yoke, angle=orientation)
    else:
        m.prismatic(g, anchor, axis_a=(1, 0), axis_b=axis)
    m.point_on_line(pin, anchor, axis=(-axis[1], axis[0]))
    return m, crank, yoke, ja


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_line_and_angle_match_prismatic_motion_and_sensitivity(scale):
    results = []
    theta = np.linspace(0.3, 1.8, 20)
    omega = np.linspace(0.5, 0.9, 20)
    alpha = np.linspace(-0.2, 0.2, 20)
    for decomposed, angle in [(False, 0.35), (True, 0.35), (True, 0.35+2*np.pi)]:
        m, crank, yoke, ja = _yoke(scale, decomposed, angle)
        assert m.coordinate_count == 6 and m.constraint_equation_count == 5
        assert m.mobility() == m.validate().mobility == 1
        solution = solve(m, drivers=KinematicDriver(ja, position=theta, velocity=omega,
                                                   acceleration=alpha),
                         initial_guess={crank: (0, 0, theta[0]),
                                        yoke: (1.2*scale*np.cos(theta[0]), 0, angle)})
        poses = solution.body_poses(yoke)
        np.testing.assert_allclose(poses[:, 2], angle, atol=1e-9)
        results.append((poses[:, :2]/scale, solution.body_velocities(yoke)[:, :2]/scale,
                        solution.body_accelerations(yoke)[:, :2]/scale,
                        driver_sensitivity(solution).body_pose_derivatives(yoke)[:, :2]/scale))
        assert solution.diagnostics.constraint_row_count == 5
        np.testing.assert_array_equal(solution.diagnostics.rank_issues, ["regular"]*len(theta))
    for reduced in results[1:]:
        for expected, actual in zip(results[0], reduced):
            np.testing.assert_allclose(expected, actual, atol=1e-8)


def test_public_counts_follow_registration_and_include_all_scalar_dimensions():
    m = Mechanism()
    assert (m.coordinate_count, m.constraint_equation_count, m.mobility()) == (0, 0, 0)
    a, b = m.add_link("a"), m.add_link("b")
    g = m.ground.add_point("G", (0, 0))
    pa, pb = a.add_point("P", (0, 0)), b.add_point("P", (0, 0))
    ja = m.revolute(g, pa)
    jb = m.prismatic(g, pb, axis_a=(1, 0), axis_b=(1, 0))
    assert (m.coordinate_count, m.constraint_equation_count, m.mobility()) == (6, 4, 2)
    m.distance(pa, pb, distance=1)
    m.point_on_line(pa, pb, axis=(1, 0))
    m.couple(ja, jb, ratio=1)
    m.relative_angle(a, b, angle=0)
    assert (m.coordinate_count, m.constraint_equation_count, m.mobility()) == (6, 8, -2)
    assert m.validate().mobility == -2
    assert len(m.constraints) == 6 and len(m.joints) == 2
    with pytest.raises(AttributeError):
        m.constraint_equation_count = 0


def test_zero_nominal_mobility_still_requires_supported_driver_history():
    m = Mechanism()
    a = m.add_link("a")
    joint = m.revolute(m.ground.add_point("O", (0, 0)), a.add_point("O", (0, 0)))
    m.relative_angle(m.ground, a, angle=0.4)
    assert m.coordinate_count == m.constraint_equation_count == 3
    assert m.mobility() == 0 and m.validate().is_valid
    with pytest.raises(ValueError, match="at least one kinematic driver"):
        solve(m, drivers=[], initial_guess={a: (0, 0, 0.4)})
    from kimech import InvalidModelError
    with pytest.raises(InvalidModelError, match="structural mobility 1"):
        solve(m, drivers=KinematicDriver(joint, position=0.4),
              initial_guess={a: (0, 0, 0.4)})
