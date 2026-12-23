"""Public semantic base for permanent kinematic constraints."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._geometry import as_vector2

if TYPE_CHECKING:
    from .model import Ground, Link, Point
    from .joints import PrismaticJoint, RevoluteJoint


class Constraint:
    """Permanent ideal kinematic relation between mechanism entities.

    Concrete supported constraints define their own immutable parameters.
    The base class has no numerical evaluation or registration behavior.
    """

    __slots__ = ()

    name: str | None

@dataclass(frozen=True, slots=True)
class DistanceConstraint(Constraint):
    """Keep two points on distinct bodies at a fixed positive distance.

    This ideal scalar equality does not add a rigid body or a mechanical joint.
    """

    point_a: Point
    point_b: Point
    distance: float
    name: str | None = None

    def __post_init__(self) -> None:
        from .model import Point

        if not isinstance(self.point_a, Point) or not isinstance(self.point_b, Point):
            raise TypeError("distance endpoints must be Point objects")
        if self.point_a.body is self.point_b.body:
            raise ValueError("a distance constraint must connect two distinct bodies")
        if self.point_a.body.mechanism is not self.point_b.body.mechanism:
            raise ValueError("distance points must belong to the same mechanism")

        try:
            value = np.asarray(self.distance, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError("distance must be a numeric scalar") from error
        if value.shape != ():
            raise ValueError("distance must be a scalar")
        distance = float(value)
        if not np.isfinite(distance) or distance <= 0.0:
            raise ValueError("distance must be finite and strictly positive")
        object.__setattr__(self, "distance", distance)
        if self.name is not None:
            if not isinstance(self.name, str):
                raise TypeError("constraint name must be a string or None")
            name = self.name.strip()
            if not name:
                raise ValueError("constraint name must not be empty")
            object.__setattr__(self, "name", name)

    @property
    def bodies(self) -> tuple[Link | Ground, Link | Ground]:
        """Return the ordered bodies owning the two endpoints."""
        return self.point_a.body, self.point_b.body


@dataclass(frozen=True, slots=True)
class PointOnLineConstraint(Constraint):
    """Keep a body point on an infinite line fixed in a different body.

    The axis is expressed in the local frame of the line's body. The
    relation does not constrain the orientation of the point's body.
    """

    point: Point
    line_point: Point
    axis: Sequence[float]
    name: str | None = None

    def __post_init__(self) -> None:
        from .model import Point

        if not isinstance(self.point, Point) or not isinstance(self.line_point, Point):
            raise TypeError("point and line anchor must be Point objects")
        if self.point.body is self.line_point.body:
            raise ValueError("a point-on-line constraint must connect two distinct bodies")
        if self.point.body.mechanism is not self.line_point.body.mechanism:
            raise ValueError("point and line anchor must belong to the same mechanism")

        # Scale first so every finite nonzero vector, irrespective of
        # magnitude, describes a valid direction.
        x, y = as_vector2(self.axis, name="axis")
        scale = max(abs(x), abs(y))
        if scale == 0.0:
            raise ValueError("axis must have non-zero length")
        x, y = x / scale, y / scale
        norm = float(np.hypot(x, y))
        object.__setattr__(self, "axis", (x / norm, y / norm))
        if self.name is not None:
            if not isinstance(self.name, str):
                raise TypeError("constraint name must be a string or None")
            name = self.name.strip()
            if not name:
                raise ValueError("constraint name must not be empty")
            object.__setattr__(self, "name", name)

    @property
    def bodies(self) -> tuple[Link | Ground, Link | Ground]:
        """Return the point's body followed by the line's body."""
        return self.point.body, self.line_point.body


@dataclass(frozen=True, slots=True)
class CoordinateCouplingConstraint(Constraint):
    """Impose h_b = ratio * h_a + offset on two natural joint coordinates.

    The ratio has units of the second coordinate divided by the first;
    the offset has units of the second. Rotations are not wrapped.
    """

    joint_a: RevoluteJoint | PrismaticJoint
    joint_b: RevoluteJoint | PrismaticJoint
    ratio: float
    offset: float = 0.0
    name: str | None = None

    def __post_init__(self) -> None:
        from .joints import PrismaticJoint, RevoluteJoint

        supported = (RevoluteJoint, PrismaticJoint)
        if type(self.joint_a) not in supported or type(self.joint_b) not in supported:
            raise TypeError("coupling requires revolute or prismatic joints")
        if self.joint_a is self.joint_b:
            raise ValueError("coupling requires two distinct joints")
        if self.joint_a.bodies[0].mechanism is not self.joint_b.bodies[0].mechanism:
            raise ValueError("coupled joints must belong to the same mechanism")

        for field_name in ("ratio", "offset"):
            try:
                value = np.asarray(getattr(self, field_name), dtype=float)
            except (TypeError, ValueError) as error:
                raise TypeError(f"{field_name} must be a numeric scalar") from error
            if value.shape != ():
                raise ValueError(f"{field_name} must be a scalar")
            scalar = float(value)
            if not np.isfinite(scalar) or (field_name == "ratio" and scalar == 0.0):
                requirement = "finite and nonzero" if field_name == "ratio" else "finite"
                raise ValueError(f"{field_name} must be {requirement}")
            object.__setattr__(self, field_name, scalar)

        if self.name is not None:
            if not isinstance(self.name, str):
                raise TypeError("constraint name must be a string or None")
            name = self.name.strip()
            if not name:
                raise ValueError("constraint name must not be empty")
            object.__setattr__(self, "name", name)

    @property
    def bodies(self) -> tuple[Link | Ground, ...]:
        """Return unique dependencies in joint-A then joint-B body order."""
        return tuple(dict.fromkeys((*self.joint_a.bodies, *self.joint_b.bodies)))


@dataclass(frozen=True, slots=True)
class RelativeAngleConstraint(Constraint):
    """Prescribe theta_b - theta_a = angle between distinct planar bodies.

    Angles are in radians and remain unwrapped, as do joint coordinates.
    This scalar relation is not a joint and requires no reference points.
    """

    body_a: Link | Ground
    body_b: Link | Ground
    angle: float
    name: str | None = None

    def __post_init__(self) -> None:
        from .model import Ground, Link

        if not isinstance(self.body_a, (Ground, Link)) or not isinstance(self.body_b, (Ground, Link)):
            raise TypeError("relative angle requires Link or Ground bodies")
        if self.body_a is self.body_b:
            raise ValueError("relative angle requires two distinct bodies")
        if self.body_a.mechanism is not self.body_b.mechanism:
            raise ValueError("relative angle bodies must belong to the same mechanism")

        try:
            value = np.asarray(self.angle, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError("angle must be a numeric scalar") from error
        if value.shape != ():
            raise ValueError("angle must be a scalar")
        angle = float(value)
        if not np.isfinite(angle):
            raise ValueError("angle must be finite")
        object.__setattr__(self, "angle", angle)

        if self.name is not None:
            if not isinstance(self.name, str):
                raise TypeError("constraint name must be a string or None")
            name = self.name.strip()
            if not name:
                raise ValueError("constraint name must not be empty")
            object.__setattr__(self, "name", name)

    @property
    def bodies(self) -> tuple[Link | Ground, Link | Ground]:
        """Return the reference body followed by the second body."""
        return self.body_a, self.body_b
