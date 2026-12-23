"""Generalized structural counts and private dependency checks."""

from types import SimpleNamespace

import pytest

from kimech import Constraint, KinematicDriver, Mechanism, RevoluteJoint
from kimech._constraint_references import (
    ConstraintReferences, constraint_references, validate_references,
)
from kimech._evaluators import EquationDimension
from kimech._problem import prepare_problem
import kimech.validation as validation


def _model():
    m = Mechanism()
    a = m.add_link("a")
    g = m.ground.add_point("G", (0, 0))
    p = a.add_point("P", (0, 0))
    j = m.revolute(g, p)
    return m, a, j


def test_reference_metadata_for_registered_joint_preserves_identity():
    m, a, j = _model()
    refs = constraint_references(j)
    assert refs.bodies == (m.ground, a)
    assert refs.points[0] is j.point_a
    assert refs.points[1] is j.point_b
    assert refs.joints == ()
    validate_references(m, m.links, m.constraints, refs)


def test_nominal_count_and_connectivity_use_all_constraint_metadata(monkeypatch):
    m, a, joint = _model()
    b, c = m.add_link("b"), m.add_link("c")
    # Test-only stand-in for a future non-joint relation. Public registration
    # deliberately still rejects it: no new constraint type is shipped here.
    synthetic = Constraint()
    with pytest.raises(TypeError, match="unsupported constraint"):
        m.add_constraint(synthetic)
    m._constraints.append(synthetic)
    original_evaluator = validation.constraint_evaluator
    original_references = validation.constraint_references

    def evaluator(item):
        return (SimpleNamespace(dimensions=(EquationDimension.LENGTH_SQUARED,))
                if item is synthetic else original_evaluator(item))

    def references(item):
        return (ConstraintReferences(bodies=(a, b, c))
                if item is synthetic else original_references(item))

    monkeypatch.setattr(validation, "constraint_evaluator", evaluator)
    monkeypatch.setattr(validation, "constraint_references", references)
    assert m.joints == (joint,)
    assert not m.topology().is_connected
    report = m.validate()
    assert report.is_valid
    assert report.mobility == m.mobility() == 9 - 2 - 1


def test_dependency_validation_rejects_equal_unregistered_joint_reference():
    m, a, joint = _model()
    equal_joint = RevoluteJoint(joint.point_a, joint.point_b)
    assert equal_joint == joint and equal_joint is not joint
    refs = ConstraintReferences(bodies=(m.ground, a), joints=(equal_joint,))
    with pytest.raises(ValueError, match="constraints snapshot"):
        validate_references(m, m.links, m.constraints, refs)


def test_dependency_validation_rejects_incomplete_body_metadata():
    m, a, joint = _model()
    point_refs = ConstraintReferences(bodies=(m.ground,), points=(joint.point_b,))
    with pytest.raises(ValueError, match="missing"):
        validate_references(m, m.links, m.constraints, point_refs)
    joint_refs = ConstraintReferences(bodies=(m.ground,), joints=(joint,))
    with pytest.raises(ValueError, match="missing"):
        validate_references(m, m.links, m.constraints, joint_refs)


def test_prepared_problem_rejects_duplicate_and_excluded_body_snapshots():
    m, a, joint = _model()
    driver = KinematicDriver(joint, position=0.2)
    with pytest.raises(ValueError, match="duplicates"):
        prepare_problem(m, (a,), (joint, joint), driver)
    with pytest.raises(ValueError, match="links snapshot"):
        prepare_problem(m, (), (joint,), driver)
