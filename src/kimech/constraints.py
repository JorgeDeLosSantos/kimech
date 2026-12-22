"""Public semantic base for permanent kinematic constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .model import Ground, Link, Point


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
