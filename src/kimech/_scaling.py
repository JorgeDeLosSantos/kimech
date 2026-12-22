"""Private numerical scaling helpers for kinematic solves."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from itertools import combinations

import numpy as np

from ._evaluators import EquationDimension, constraint_evaluator, coordinate_evaluator
from .driver import KinematicDriver
from ._drivers import normalize_drivers
from .joints import PrismaticJoint
from .constraints import Constraint, CoordinateCouplingConstraint, DistanceConstraint
from ._constraint_references import constraint_references
from .model import Link, Mechanism, Point



@dataclass(frozen=True, slots=True)
class NumericalScaling:
    """Diagonal scaling for generalized coordinates and constraint equations."""

    characteristic_length: float
    coordinate_scale: np.ndarray
    residual_scale: np.ndarray

    def scale_coordinates(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q, dtype=float) / self.coordinate_scale

    def unscale_coordinates(self, q_hat: np.ndarray) -> np.ndarray:
        return self.coordinate_scale * np.asarray(q_hat, dtype=float)

    def scale_residual(self, phi: np.ndarray) -> np.ndarray:
        return np.asarray(phi, dtype=float) / self.residual_scale

    def scale_jacobian(self, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(matrix, dtype=float)
        return (
            values * self.coordinate_scale[np.newaxis, :]
        ) / self.residual_scale[:, np.newaxis]

    def scale_rhs(self, rhs: np.ndarray) -> np.ndarray:
        return np.asarray(rhs, dtype=float) / self.residual_scale

    def unscale_state(self, state_hat: np.ndarray) -> np.ndarray:
        return self.coordinate_scale * np.asarray(state_hat, dtype=float)


def build_numerical_scaling(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[Constraint, ...],
    driver: KinematicDriver | Sequence[KinematicDriver],
    *,
    equation_dimensions: Sequence[EquationDimension] | None = None,
) -> NumericalScaling:
    """Build one global dimensionless scaling for a complete solve call."""
    length = infer_characteristic_length(
        mechanism,
        links,
        joints,
        driver,
    )
    coordinate_block = np.array([length, length, 1.0], dtype=float)
    coordinate_scale = np.tile(coordinate_block, len(links))

    if equation_dimensions is None:
        equation_dimensions = tuple(
            dimension
            for joint in joints
            for dimension in constraint_evaluator(joint).dimensions
        ) + tuple(
            dimension
            for selected in normalize_drivers(driver)
            for dimension in coordinate_evaluator(selected.joint).dimensions
        )
    residual_scale = _equation_scales(length, equation_dimensions)
    return NumericalScaling(length, coordinate_scale, residual_scale)


def _equation_scales(
    length: float, dimensions: Sequence[EquationDimension],
) -> np.ndarray:
    """Scale rows according to evaluator metadata, not constraint type."""
    factors = {
        EquationDimension.LENGTH: length,
        EquationDimension.LENGTH_SQUARED: length * length,
        EquationDimension.ANGLE: 1.0,
        EquationDimension.DIMENSIONLESS: 1.0,
    }
    return np.asarray([factors[dimension] for dimension in dimensions], dtype=float)


def infer_characteristic_length(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[Constraint, ...],
    driver: KinematicDriver | Sequence[KinematicDriver],
) -> float:
    """Infer a positive linear scale from solve-relevant mechanism geometry."""
    grouped = _structural_points_by_body(joints)
    candidates: list[float] = [
        item.distance for item in joints if isinstance(item, DistanceConstraint)
    ]

    # Mixed-dimensional ratios provide a physical linear scale even when
    # both joint origins are coincident and no displacement is prescribed.
    for item in joints:
        if isinstance(item, CoordinateCouplingConstraint):
            a_linear = isinstance(item.joint_a, PrismaticJoint)
            b_linear = isinstance(item.joint_b, PrismaticJoint)
            if b_linear:
                candidates.append(abs(item.offset))
            if a_linear != b_linear:
                candidates.append(abs(item.ratio) if b_linear else 1.0 / abs(item.ratio))

    # Same-body structural spans are invariant to local/global frame origins.
    for points in grouped.values():
        for point_a, point_b in combinations(points, 2):
            candidates.append(float(np.linalg.norm(point_a.local - point_b.local)))

    # Mobile-body offsets are lever arms multiplying angular coordinates in J.
    for link in links:
        for point in grouped.get(link, ()):  # ground offsets are excluded intentionally
            candidates.append(float(np.linalg.norm(point.local)))

    # A pure prismatic mechanism can have no geometric span at all.  The
    # prescribed displacement history then supplies the only linear scale.
    for selected in normalize_drivers(driver):
        if isinstance(selected.joint, PrismaticJoint):
            values = selected._position_history()
            if values.size:
                candidates.append(float(np.max(np.abs(values))))

    positive = [
        value
        for value in candidates
        if np.isfinite(value) and value > 0.0
    ]
    return max(positive, default=1.0)


def _structural_points_by_body(
    joints: tuple[Constraint, ...],
) -> dict[object, list[Point]]:
    grouped: dict[object, list[Point]] = {}
    seen: dict[object, set[int]] = {}
    for joint in joints:
        for point in constraint_references(joint).points:
            body = point.body
            body_seen = seen.setdefault(body, set())
            if id(point) in body_seen:
                continue
            grouped.setdefault(body, []).append(point)
            body_seen.add(id(point))
    return grouped
