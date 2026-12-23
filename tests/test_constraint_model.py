from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from kimech import (
    Constraint, Ground, Joint, KinematicDriver, Link, Mechanism, Point,
    PrismaticJoint, RevoluteJoint, solve,
)


def _points():
    mechanism = Mechanism()
    a = mechanism.ground.add_point("A", (0.0, 0.0))
    link = mechanism.add_link("link")
    b = link.add_point("B", (0.0, 0.0))
    return mechanism, a, b


def _joint(joint_type, a, b, name=None):
    if joint_type is PrismaticJoint:
        return PrismaticJoint(a, b, (2.0, 0.0), (3.0, 0.0), name)
    return RevoluteJoint(a, b, name)


@pytest.mark.parametrize("joint_type", [RevoluteJoint, PrismaticJoint])
def test_joint_hierarchy_and_direct_registration(joint_type):
    m, a, b = _points()
    j = _joint(joint_type, a, b, " input ")
    assert isinstance(j, Joint)
    assert isinstance(j, Constraint)
    assert j.name == "input"
    assert j.bodies == (m.ground, b.body)
    assert m.constraints == m.joints == ()
    assert m.add_constraint(j) is j
    assert m.constraints[0] is m.joints[0] is j
    assert m.topology().joints[0] is j
    with pytest.raises(FrozenInstanceError):
        j.name = "changed"
    assert not hasattr(j, "__dict__")


def test_factories_and_explicit_registration_share_registration_order():
    m, a, b = _points()
    early = RevoluteJoint(a, b)
    snapshot = m.constraints
    j1 = m.prismatic(a, b, axis_a=(1, 0), axis_b=(1, 0))
    old_joints = m.joints
    m.add_constraint(early)
    j3 = m.revolute(a, b)
    assert snapshot == ()
    assert old_joints == (j1,)
    assert all(actual is expected for actual, expected in zip(
        m.constraints, (j1, early, j3), strict=True
    ))
    assert all(a is b for a, b in zip(m.joints, m.constraints, strict=True))


@pytest.mark.parametrize("joint_type", [RevoluteJoint, PrismaticJoint])
def test_duplicate_identity_is_rejected_but_distinct_equal_joints_are_allowed(joint_type):
    m, a, b = _points()
    j1 = _joint(joint_type, a, b, "same")
    j2 = _joint(joint_type, a, b, "same")
    assert j1 == j2 and j1 is not j2
    m.add_constraint(j1)
    with pytest.raises(ValueError, match="already registered"):
        m.add_constraint(j1)
    assert len(m.constraints) == 1 and m.constraints[0] is j1
    m.add_constraint(j2)
    assert m.joints[1] is j2
    assert m.topology().degree(m.ground) == 2


@pytest.mark.parametrize("joint_type", [RevoluteJoint, PrismaticJoint])
def test_registration_rejects_foreign_mechanism_atomically(joint_type):
    m, a, b = _points()
    foreign = Mechanism()
    j = _joint(joint_type, a, b)
    with pytest.raises(ValueError, match="this mechanism"):
        foreign.add_constraint(j)
    assert foreign.constraints == m.constraints == ()


@pytest.mark.parametrize("joint_type", [RevoluteJoint, PrismaticJoint])
@pytest.mark.parametrize("kind", ["link", "ground", "point"])
def test_registration_rejects_unregistered_references(joint_type, kind):
    m, a, b = _points()
    if kind == "link":
        b = Link(m, b.body.name).add_point("B", (0, 0))
    elif kind == "ground":
        a = Ground(m).add_point("A", (0, 0))
    else:
        forged = Point(b.name, b.body, (0.0, 0.0))
        assert forged == b and forged is not b
        b = forged
    j = _joint(joint_type, a, b)
    with pytest.raises(ValueError, match="not registered"):
        m.add_constraint(j)
    assert m.constraints == m.joints == ()


def test_factory_uses_same_registration_validation():
    m, a, b = _points()
    detached = Point(b.name, b.body, (0.0, 0.0))
    with pytest.raises(ValueError, match="not registered"):
        m.revolute(a, detached)
    with pytest.raises(ValueError, match="not registered"):
        m.prismatic(a, detached, axis_a=(1, 0), axis_b=(1, 0))
    assert m.constraints == ()


def test_unsupported_constraint_types_are_rejected():
    class CustomConstraint(Constraint):
        pass

    class CustomJoint(RevoluteJoint):
        pass

    m, a, b = _points()
    for candidate in (object(), Constraint(), CustomConstraint(), CustomJoint(a, b)):
        with pytest.raises(TypeError, match="unsupported constraint"):
            m.add_constraint(candidate)
    assert m.constraints == ()


@pytest.mark.parametrize("joint_type", [RevoluteJoint, PrismaticJoint])
def test_directly_registered_joint_supports_existing_differential_solve(joint_type):
    m, a, b = _points()
    joint = m.add_constraint(_joint(joint_type, a, b))
    assert m.mobility() == 1
    assert m.validate().is_valid
    result = solve(
        m, drivers=KinematicDriver(joint, position=0.2, velocity=0.5, acceleration=0.1),
        initial_guess={b.body: (0, 0, 0)},
    )
    assert result.has_velocity and result.has_acceleration
    np.testing.assert_allclose(result.joint_coordinates(joint), [0.2], atol=1e-9)
