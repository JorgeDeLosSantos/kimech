"""Private dependency metadata and identity checks for permanent constraints."""

from __future__ import annotations

from dataclasses import dataclass

from .constraints import (
    Constraint, CoordinateCouplingConstraint, DistanceConstraint, PointOnLineConstraint,
    RelativeAngleConstraint,
)
from .joints import Joint, PrismaticJoint, RevoluteJoint
from .model import Ground, Link, Mechanism, Point

_Body = Ground | Link


@dataclass(frozen=True, slots=True)
class ConstraintReferences:
    """Entities required by one constraint, not a mechanical graph edge."""

    bodies: tuple[_Body, ...]
    points: tuple[Point, ...] = ()
    joints: tuple[Joint, ...] = ()


def constraint_references(constraint: Constraint) -> ConstraintReferences:
    """Explicit dispatch for supported constraints; no custom registration API."""
    if type(constraint) in (RevoluteJoint, PrismaticJoint, DistanceConstraint):
        return ConstraintReferences(
            bodies=constraint.bodies,
            points=(constraint.point_a, constraint.point_b),
        )
    if type(constraint) is PointOnLineConstraint:
        return ConstraintReferences(
            bodies=constraint.bodies,
            points=(constraint.point, constraint.line_point),
        )
    if type(constraint) is CoordinateCouplingConstraint:
        return ConstraintReferences(
            bodies=constraint.bodies,
            points=(constraint.joint_a.point_a, constraint.joint_a.point_b,
                    constraint.joint_b.point_a, constraint.joint_b.point_b),
            joints=(constraint.joint_a, constraint.joint_b),
        )
    if type(constraint) is RelativeAngleConstraint:
        return ConstraintReferences(bodies=constraint.bodies)
    raise TypeError(
        "unsupported constraint type; expected RevoluteJoint, PrismaticJoint, "
        "DistanceConstraint, PointOnLineConstraint, CoordinateCouplingConstraint "
        "or RelativeAngleConstraint"
    )


def validate_references(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    constraints: tuple[Constraint, ...],
    references: ConstraintReferences,
) -> None:
    """Check dependencies by identity against the supplied model snapshot."""
    for body in references.bodies:
        if body.mechanism is not mechanism:
            raise ValueError("constraint references a body outside this mechanism")
        if body is not mechanism.ground and not any(body is link for link in links):
            raise ValueError(
                "constraint body does not belong to the links snapshot or ground "
                "(not registered in this mechanism or not included)"
            )

    for point in references.points:
        if not any(point.body is body for body in references.bodies):
            raise ValueError("constraint point body is missing from its dependencies")
        if not any(point is registered for registered in point.body.points):
            raise ValueError("constraint point is not registered on its body")

    for joint in references.joints:
        if not any(joint is registered for registered in constraints):
            raise ValueError("referenced joint does not belong to the constraints snapshot")
        if not all(any(body is referenced for referenced in references.bodies)
                   for body in joint.bodies):
            raise ValueError("referenced joint bodies are missing from constraint dependencies")
