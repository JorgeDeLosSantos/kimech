"""Coordinate coupling: domain, analytical derivatives, solve and scaling."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from kimech import (
    Constraint, CoordinateCouplingConstraint, Joint, KinematicDriver, Mechanism,
    RevoluteJoint, driver_sensitivity, solve,
)
from kimech._constraint_references import constraint_references
from kimech._evaluators import EquationDimension, constraint_evaluator
from kimech._geometry_context import GeometryEvaluation, GeometryLayout
from kimech._problem import prepare_problem


def _joint(m, kind, a, b):
    if kind == "R":
        return m.revolute(a, b)
    return m.prismatic(a, b, axis_a=(3, 4), axis_b=(3, 4))


def _pair(kinds="RR"):
    m = Mechanism()
    g = m.ground.add_point("G", (0, 0))
    a, b = m.add_link("a"), m.add_link("b")
    ja = _joint(m, kinds[0], g, a.add_point("O", (0, 0)))
    jb = _joint(m, kinds[1], g, b.add_point("O", (0, 0)))
    return m, ja, jb


def test_coupling_registration_and_identity():
    m, a, b = _pair()
    c = CoordinateCouplingConstraint(a, b, np.float64(-2), 0.3, " gears ")
    assert isinstance(c, Constraint) and not isinstance(c, Joint)
    assert c.ratio == -2.0 and c.offset == 0.3 and c.name == "gears"
    assert c.bodies == (m.ground, *m.links)
    refs = constraint_references(c)
    assert refs.joints == (a, b) and refs.bodies == c.bodies
    assert m.add_constraint(c) is c
    assert m.constraints == (a, b, c) and m.joints == (a, b)
    assert m.mobility() == 1 and m.validate().is_valid
    with pytest.raises(FrozenInstanceError):
        c.ratio = 3.0
    with pytest.raises(ValueError, match="already registered"):
        m.add_constraint(c)
    with pytest.raises(TypeError, match="joint"):
        KinematicDriver(c, position=0)
    assert m.couple(b, a, ratio=-0.5).offset == 0.0


def test_coupling_dependencies_support_four_distinct_bodies():
    m = Mechanism()
    links = [m.add_link(str(i)) for i in range(4)]
    points = [link.add_point("O", (0, 0)) for link in links]
    a, b = m.revolute(*points[:2]), m.revolute(*points[2:])
    c = m.couple(a, b, ratio=1)
    assert c.bodies == tuple(links)
    refs = constraint_references(c)
    assert refs.points == tuple(points)
    assert refs.joints == (a, b)


def test_invalid_references_and_registration_are_atomic():
    m, a, b = _pair()
    other, foreign, _ = _pair()
    clone = RevoluteJoint(b.point_a, b.point_b)
    assert clone == b and clone is not b
    with pytest.raises(ValueError, match="constraints snapshot"):
        m.couple(a, clone, ratio=1)
    with pytest.raises(ValueError, match="distinct joints"):
        m.couple(a, a, ratio=1)
    with pytest.raises(ValueError, match="same mechanism"):
        m.couple(a, foreign, ratio=1)
    with pytest.raises(TypeError, match="joints"):
        m.couple(a, object(), ratio=1)
    with pytest.raises(ValueError, match="this mechanism"):
        other.add_constraint(CoordinateCouplingConstraint(a, b, 1))
    c = CoordinateCouplingConstraint(a, b, 1)
    with pytest.raises(ValueError, match="constraints snapshot"):
        prepare_problem(m, m.links, (a, c), KinematicDriver(a, position=0))
    assert m.constraints == (a, b)


@pytest.mark.parametrize("ratio", [0.0, -0.0, np.nan, np.inf, -np.inf])
def test_invalid_ratio(ratio):
    m, a, b = _pair()
    with pytest.raises(ValueError, match="finite and nonzero"):
        m.couple(a, b, ratio=ratio)
    assert m.constraints == (a, b)


@pytest.mark.parametrize("offset", [np.nan, np.inf, -np.inf])
def test_invalid_offset(offset):
    m, a, b = _pair()
    with pytest.raises(ValueError, match="finite"):
        m.couple(a, b, ratio=1, offset=offset)
    assert m.constraints == (a, b)


def test_invalid_scalar_shapes_and_names():
    m, a, b = _pair()
    for field in ("ratio", "offset"):
        kwargs = {"ratio": 1, "offset": 0}
        kwargs[field] = [1]
        with pytest.raises(ValueError, match="scalar"):
            m.couple(a, b, **kwargs)
        kwargs[field] = object()
        with pytest.raises(TypeError, match="numeric scalar"):
            m.couple(a, b, **kwargs)
    with pytest.raises(ValueError, match="empty"):
        m.couple(a, b, ratio=1, name=" ")
    with pytest.raises(TypeError, match="name"):
        m.couple(a, b, ratio=1, name=1)


@pytest.mark.parametrize("kinds", ["RR", "RP", "PR", "PP"])
def test_evaluator_derivatives_off_manifold_with_shared_moving_body(kinds):
    m = Mechanism()
    a, b, c = [m.add_link(name) for name in "abc"]
    pa = a.add_point("P", (0.7, -0.2))
    pb = b.add_point("P", (-0.4, 0.8))
    qb = b.add_point("Q", (0.2, 0.3))
    qc = c.add_point("Q", (-0.3, 0.5))
    ja = _joint(m, kinds[0], pa, pb)
    jb = _joint(m, kinds[1], qb, qc)
    ratio, offset = -1.35, 0.7
    e = constraint_evaluator(m.couple(ja, jb, ratio=ratio, offset=offset))
    layout = GeometryLayout(m, (c, b, a))
    q = np.array([1.2, -0.7, 0.4, -0.2, 1.5, -0.8, 0.1, 0.2, 0.7])
    v = np.array([0.6, -0.4, 0.9, -0.2, 0.3, -0.7, 0.1, 0.4, 0.5])

    def value(state):
        return e.value(GeometryEvaluation(layout, state))

    def jac(state):
        return e.jacobian(GeometryEvaluation(layout, state))

    def natural(kind, joint, theta_a, theta_b, ctx):
        if kind == "R":
            return theta_b-theta_a
        ca, sa = np.cos(theta_a), np.sin(theta_a)
        direction = np.array([[ca, -sa], [sa, ca]]) @ np.array([0.6, 0.8])
        return direction @ (ctx.point(joint.point_b).value-ctx.point(joint.point_a).value)

    ctx = GeometryEvaluation(layout, q, v)
    ha = natural(kinds[0], ja, q[8], q[5], ctx)
    hb = natural(kinds[1], jb, q[5], q[2], ctx)
    np.testing.assert_allclose(value(q), [hb-ratio*ha-offset])
    assert e.dimensions == (EquationDimension.LENGTH if kinds[1] == "P" else EquationDimension.ANGLE,)
    h = 1e-5
    numeric_j = np.column_stack([(value(q+h*d)-value(q-h*d))/(2*h) for d in np.eye(9)])
    numeric_bias = ((jac(q+h*v)-jac(q-h*v))/(2*h)) @ v
    np.testing.assert_allclose(jac(q), numeric_j, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(e.acceleration_bias(ctx), numeric_bias, atol=2e-9, rtol=2e-9)


@pytest.mark.parametrize("kinds", ["RR", "RP", "PR", "PP"])
@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("sign", [-1, 1])
def test_coupled_joint_solutions_sign_phase_turns_and_units(kinds, scale, sign):
    m, a, b = _pair(kinds)
    ua, ub = [scale if kind == "P" else 1.0 for kind in kinds]
    ratio, offset = sign*1.7*ub/ua, 0.4*ub
    c = m.couple(a, b, ratio=ratio, offset=offset)
    # Several full revolutions: angular coordinates must remain continuous.
    x = np.linspace(0.3, 4*np.pi+0.3, 32)*ua
    dx = np.linspace(0.6, 1.1, len(x))*ua
    ddx = np.linspace(-0.4, 0.2, len(x))*ua
    y = ratio*x+offset
    def pose(kind, coordinate):
        return (0, 0, coordinate) if kind == "R" else (0.6*coordinate, 0.8*coordinate, 0)
    guess = {m.links[0]: pose(kinds[0], x[0]), m.links[1]: pose(kinds[1], y[0])}
    driver = KinematicDriver(a, position=x, velocity=dx, acceleration=ddx)
    assert m.mobility() == 1 and m.validate().is_valid
    result = solve(m, drivers=driver, initial_guess=guess)
    np.testing.assert_allclose(result.joint_coordinates(b)/ub, y/ub, atol=1e-8)
    np.testing.assert_allclose(result.joint_velocities(b)/ub, ratio*dx/ub, atol=1e-8)
    np.testing.assert_allclose(result.joint_accelerations(b)/ub, ratio*ddx/ub, atol=1e-8)
    np.testing.assert_allclose(driver_sensitivity(result).joint_coordinate_derivatives(b).ravel(),
                               ratio, atol=1e-8)
    np.testing.assert_array_equal(result.diagnostics.rank_issues, ["regular"]*len(x))
    assert result.diagnostics.constraint_row_count == 5
    new = m.couple(a, b, ratio=ratio, offset=offset)
    assert result[1:]._constraints[-1] is c
    assert all(item is not new for item in result[1:]._constraints)
    np.testing.assert_allclose(driver_sensitivity(result[1:]).joint_coordinate_derivatives(b).ravel(),
                               ratio, atol=1e-8)


@pytest.mark.parametrize("kinds", ["RP", "PR", "PP"])
def test_mixed_scaling_uses_dimensioned_ratio_or_offset(kinds):
    scaled = []
    for scale in (1.0, 1000.0):
        m, a, b = _pair(kinds)
        ua, ub = [scale if k == "P" else 1.0 for k in kinds]
        ratio, offset = 2*ub/ua, 3*ub
        m.couple(a, b, ratio=ratio, offset=offset)
        p = prepare_problem(m, m.links, m.constraints, KinematicDriver(a, position=0))
        expected = {"RP": 3, "PR": 0.5, "PP": 3}[kinds]*scale
        assert p.scaling.characteristic_length == expected
        assert p.scaling.residual_scale[-2] == (expected if kinds[1] == "P" else 1)
        q = np.array([0.2*scale, -0.1*scale, 0.3, -0.4*scale, 0.1*scale, 0.8])
        v = np.array([0.5*scale, 0.2*scale, 0.1, -0.2*scale, 0.7*scale, 0.3])
        scaled.append((p.scaling.scale_residual(p.residual(q, 0)),
                       p.scaling.scale_jacobian(p.jacobian(q)),
                       p.scaling.scale_rhs(p.acceleration_rhs(q, v, 0))))
    for x, y in zip(*scaled):
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)


def test_rack_and_pinion_without_geometric_length_can_be_driven_in_reverse():
    for scale in (1.0, 1000.0):
        m, a, b = _pair("RP")
        pitch_radius = 0.2*scale
        m.couple(a, b, ratio=pitch_radius)
        driver = KinematicDriver(b, position=[0, 0.5*scale, scale],
                                 velocity=0.4*scale, acceleration=0.1*scale)
        problem = prepare_problem(m, m.links, m.constraints, KinematicDriver(a, position=0))
        assert problem.scaling.characteristic_length == pitch_radius
        result = solve(m, drivers=driver, initial_guess={link: (0, 0, 0) for link in m.links})
        np.testing.assert_allclose(result.joint_coordinates(a), [0, 2.5, 5], atol=1e-8)
        np.testing.assert_allclose(result.joint_velocities(a), 2.0, atol=1e-8)
        np.testing.assert_allclose(result.joint_accelerations(a), 0.5, atol=1e-8)
