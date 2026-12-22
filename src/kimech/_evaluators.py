"""Private analytical evaluators of permanent equations and joint coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

import numpy as np

from ._geometry import perpendicular
from .constraints import (
    Constraint, CoordinateCouplingConstraint, DistanceConstraint, PointOnLineConstraint,
    RelativeAngleConstraint,
)
from ._geometry_context import GeometryEvaluation, GeometryPrimitive
from .joints import PrismaticJoint, RevoluteJoint
from .model import Ground, Link, Point


class EquationDimension(Enum):
    LENGTH = auto()
    LENGTH_SQUARED = auto()
    ANGLE = auto()
    DIMENSIONLESS = auto()


class Evaluator(Protocol):
    """Unscaled f(q), df/dq and directional second derivative of f."""

    @property
    def dimensions(self) -> tuple[EquationDimension, ...]: ...

    def value(self, context: GeometryEvaluation) -> np.ndarray: ...
    def jacobian(self, context: GeometryEvaluation) -> np.ndarray: ...
    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray: ...


def _add(matrix: np.ndarray, primitive: GeometryPrimitive, block: np.ndarray) -> None:
    if primitive.columns is not None:
        matrix[:, primitive.columns] += block


def _velocity(primitive: GeometryPrimitive) -> np.ndarray:
    if primitive.velocity is None:
        raise ValueError("acceleration bias requires q_dot")
    return primitive.velocity


def _bias(primitive: GeometryPrimitive) -> np.ndarray:
    if primitive.acceleration_bias is None:
        raise ValueError("acceleration bias requires q_dot")
    return primitive.acceleration_bias


def _difference_jacobian(
    context: GeometryEvaluation, positive: GeometryPrimitive, negative: GeometryPrimitive,
) -> np.ndarray:
    matrix = np.zeros((positive.value.size, context.coordinate_count))
    _add(matrix, positive, positive.jacobian)
    _add(matrix, negative, -negative.jacobian)
    return matrix


@dataclass(frozen=True, slots=True)
class _RevoluteEvaluator:
    joint: RevoluteJoint
    dimensions = (EquationDimension.LENGTH, EquationDimension.LENGTH)

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        return context.point(self.joint.point_a).value - context.point(self.joint.point_b).value

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        return _difference_jacobian(
            context, context.point(self.joint.point_a), context.point(self.joint.point_b)
        )

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        return _bias(context.point(self.joint.point_a)) - _bias(context.point(self.joint.point_b))


@dataclass(frozen=True, slots=True)
class _RelativeRotation:
    body_a: Link | Ground
    body_b: Link | Ground
    target: float = 0.0
    dimensions = (EquationDimension.ANGLE,)

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        return (context.orientation(self.body_b).value
                - context.orientation(self.body_a).value - self.target)

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        return _difference_jacobian(
            context, context.orientation(self.body_b), context.orientation(self.body_a)
        )

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        return _bias(context.orientation(self.body_b)) - _bias(context.orientation(self.body_a))


@dataclass(frozen=True, slots=True)
class _PointProjection:
    """Signed projection of B-A onto a direction fixed in A's body."""

    point_a: Point
    point_b: Point
    axis: tuple[float, float]
    dimensions = (EquationDimension.LENGTH,)

    def _primitives(
        self, context: GeometryEvaluation,
    ) -> tuple[GeometryPrimitive, GeometryPrimitive, GeometryPrimitive]:
        return (
            context.point(self.point_a),
            context.point(self.point_b),
            context.direction(self.point_a.body, self.axis),
        )

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        a, b, direction = self._primitives(context)
        return np.array([direction.value @ (b.value - a.value)])

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        a, b, direction = self._primitives(context)
        matrix = np.zeros((1, context.coordinate_count))
        _add(matrix, a, -direction.value[None, :] @ a.jacobian)
        _add(matrix, b, direction.value[None, :] @ b.jacobian)
        _add(matrix, direction, (b.value - a.value)[None, :] @ direction.jacobian)
        return matrix

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        a, b, direction = self._primitives(context)
        return np.array([
            direction.value @ (_bias(b) - _bias(a))
            + 2.0 * (_velocity(direction) @ (_velocity(b) - _velocity(a)))
            + _bias(direction) @ (b.value - a.value)
        ])


@dataclass(frozen=True, slots=True)
class _PrismaticEvaluator:
    normal_projection: _PointProjection
    rotation: _RelativeRotation
    angle_offset: float
    dimensions = (EquationDimension.LENGTH, EquationDimension.ANGLE)

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        return np.concatenate((
            self.normal_projection.value(context),
            self.rotation.value(context) + self.angle_offset,
        ))

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        return np.vstack((
            self.normal_projection.jacobian(context), self.rotation.jacobian(context)
        ))

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        return np.concatenate((
            self.normal_projection.acceleration_bias(context),
            self.rotation.acceleration_bias(context),
        ))


@dataclass(frozen=True, slots=True)
class _DistanceEvaluator:
    constraint: DistanceConstraint
    dimensions = (EquationDimension.LENGTH_SQUARED,)

    def _points(self, context: GeometryEvaluation) -> tuple[GeometryPrimitive, GeometryPrimitive]:
        return context.point(self.constraint.point_a), context.point(self.constraint.point_b)

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        a, b = self._points(context)
        displacement = b.value - a.value
        distance = self.constraint.distance
        return np.array([displacement @ displacement - distance * distance])

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        a, b = self._points(context)
        displacement = b.value - a.value
        return 2.0 * displacement[None, :] @ _difference_jacobian(context, b, a)

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        a, b = self._points(context)
        displacement = b.value - a.value
        relative_velocity = _velocity(b) - _velocity(a)
        return np.array([
            2.0 * (relative_velocity @ relative_velocity
                   + displacement @ (_bias(b) - _bias(a)))
        ])


@dataclass(frozen=True, slots=True)
class _CoordinateCouplingEvaluator:
    coordinate_a: Evaluator
    coordinate_b: Evaluator
    ratio: float
    offset: float

    @property
    def dimensions(self) -> tuple[EquationDimension, ...]:
        return self.coordinate_b.dimensions

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        return self.coordinate_b.value(context) - self.ratio * self.coordinate_a.value(context) - self.offset

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        return self.coordinate_b.jacobian(context) - self.ratio * self.coordinate_a.jacobian(context)

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        return (self.coordinate_b.acceleration_bias(context)
                - self.ratio * self.coordinate_a.acceleration_bias(context))


def constraint_evaluator(joint: Constraint) -> Evaluator:
    """Select the analytical evaluator of a currently supported permanent relation."""
    if isinstance(joint, RelativeAngleConstraint):
        return _RelativeRotation(*joint.bodies, target=joint.angle)
    if isinstance(joint, CoordinateCouplingConstraint):
        return _CoordinateCouplingEvaluator(
            coordinate_evaluator(joint.joint_a), coordinate_evaluator(joint.joint_b),
            joint.ratio, joint.offset,
        )
    if isinstance(joint, DistanceConstraint):
        return _DistanceEvaluator(joint)
    if isinstance(joint, PointOnLineConstraint):
        return _PointProjection(joint.line_point, joint.point, tuple(perpendicular(joint.axis)))
    if isinstance(joint, RevoluteJoint):
        return _RevoluteEvaluator(joint)
    if isinstance(joint, PrismaticJoint):
        axis_a, axis_b = joint.axis_a, joint.axis_b
        cross = axis_a[0] * axis_b[1] - axis_a[1] * axis_b[0]
        dot = axis_a[0] * axis_b[0] + axis_a[1] * axis_b[1]
        normal = tuple(perpendicular(axis_a))
        return _PrismaticEvaluator(
            _PointProjection(joint.point_a, joint.point_b, normal),
            _RelativeRotation(*joint.bodies),
            float(np.arctan2(cross, dot)),
        )
    raise TypeError("unsupported permanent constraint type")


def coordinate_evaluator(joint: RevoluteJoint | PrismaticJoint) -> Evaluator:
    """Evaluate a natural joint coordinate without a prescribed target."""
    if isinstance(joint, RevoluteJoint):
        return _RelativeRotation(*joint.bodies)
    if isinstance(joint, PrismaticJoint):
        return _PointProjection(joint.point_a, joint.point_b, tuple(joint.axis_a))
    raise TypeError("unsupported joint coordinate type")
