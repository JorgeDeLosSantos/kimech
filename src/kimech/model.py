"""Declarative domain model for planar mechanisms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, cast

import numpy as np

from ._geometry import as_vector2
from .constraints import Constraint

_ConstraintT = TypeVar("_ConstraintT", bound=Constraint)

if TYPE_CHECKING:
    from .joints import PrismaticJoint, RevoluteJoint
    from .topology import MechanismTopology
    from .validation import ValidationReport


@dataclass(frozen=True, slots=True)
class Point:
    """A named point rigidly attached to a link or to ground."""

    name: str
    body: Link | Ground
    _coordinates: tuple[float, float]

    @property
    def local(self) -> np.ndarray:
        """Return a copy of the point coordinates in the owning body frame."""
        return np.asarray(self._coordinates, dtype=float).copy()


class Link:
    """A mobile planar rigid body with an arbitrary local reference frame."""

    def __init__(self, mechanism: Mechanism, name: str) -> None:
        self._mechanism = mechanism
        self._name = name
        self._points: list[Point] = []
        self._points_by_name: dict[str, Point] = {}

    @property
    def mechanism(self) -> Mechanism:
        return self._mechanism

    @property
    def name(self) -> str:
        return self._name

    @property
    def points(self) -> tuple[Point, ...]:
        return tuple(self._points)

    def add_point(self, name: str, coordinates: Sequence[float]) -> Point:
        point_name = _validate_name(name, entity="point")
        if point_name in self._points_by_name:
            raise ValueError(f"point name {point_name!r} already exists on link {self.name!r}")
        point = Point(point_name, self, as_vector2(coordinates, name="point coordinates"))
        self._points.append(point)
        self._points_by_name[point_name] = point
        return point

    def __getitem__(self, name: str) -> Point:
        return self._points_by_name[name]

    def __repr__(self) -> str:
        return f"Link(name={self.name!r})"


class Ground:
    """The unique fixed body defining a mechanism's global frame."""

    def __init__(self, mechanism: Mechanism) -> None:
        self._mechanism = mechanism
        self._points: list[Point] = []
        self._points_by_name: dict[str, Point] = {}

    @property
    def mechanism(self) -> Mechanism:
        return self._mechanism

    @property
    def name(self) -> str:
        return "ground"

    @property
    def points(self) -> tuple[Point, ...]:
        return tuple(self._points)

    def add_point(self, name: str, coordinates: Sequence[float]) -> Point:
        point_name = _validate_name(name, entity="point")
        if point_name in self._points_by_name:
            raise ValueError(f"point name {point_name!r} already exists on ground")
        point = Point(point_name, self, as_vector2(coordinates, name="point coordinates"))
        self._points.append(point)
        self._points_by_name[point_name] = point
        return point

    def __getitem__(self, name: str) -> Point:
        return self._points_by_name[name]

    def __repr__(self) -> str:
        return "Ground()"


class Mechanism:
    """Declarative model of a planar rigid-body mechanism."""

    def __init__(self, name: str | None = None) -> None:
        self._name = None if name is None else _validate_name(name, entity="mechanism")
        self._ground = Ground(self)
        self._links: list[Link] = []
        self._links_by_name: dict[str, Link] = {}
        self._constraints: list[Constraint] = []

    @property
    def name(self) -> str | None:
        return self._name

    @property
    def ground(self) -> Ground:
        return self._ground

    @property
    def links(self) -> tuple[Link, ...]:
        return tuple(self._links)

    @property
    def constraints(self) -> tuple[Constraint, ...]:
        """Return a snapshot of permanent constraints in registration order."""
        return tuple(self._constraints)

    @property
    def joints(self) -> tuple[RevoluteJoint | PrismaticJoint, ...]:
        """Return the mechanical joints in constraint registration order."""
        from .joints import Joint

        # Only the concrete R/P joints are currently supported by registration.
        return cast(
            "tuple[RevoluteJoint | PrismaticJoint, ...]",
            tuple(item for item in self._constraints if isinstance(item, Joint)),
        )

    def add_constraint(self, constraint: _ConstraintT) -> _ConstraintT:
        """Register a supported constraint and return the same instance.

        The referenced bodies and points must already belong to this mechanism.
        Registration is by identity; structurally equal distinct objects are
        allowed, subject to later model validation.
        """
        from .joints import PrismaticJoint, RevoluteJoint

        if type(constraint) not in (RevoluteJoint, PrismaticJoint):
            raise TypeError("unsupported constraint type; expected RevoluteJoint or PrismaticJoint")
        if any(item is constraint for item in self._constraints):
            raise ValueError("constraint is already registered in this mechanism")
        joint = cast("RevoluteJoint | PrismaticJoint", constraint)
        self._ensure_joint_belongs_here(joint)
        self._constraints.append(constraint)
        return constraint

    def add_link(self, name: str) -> Link:
        link_name = _validate_name(name, entity="link")
        if link_name == self.ground.name:
            raise ValueError("'ground' is reserved for the fixed body")
        if link_name in self._links_by_name:
            raise ValueError(f"link name {link_name!r} already exists")
        link = Link(self, link_name)
        self._links.append(link)
        self._links_by_name[link_name] = link
        return link

    def revolute(
        self,
        point_a: Point,
        point_b: Point,
        *,
        name: str | None = None,
    ) -> RevoluteJoint:
        from .joints import RevoluteJoint

        joint = RevoluteJoint(point_a, point_b, name=name)
        return self.add_constraint(joint)

    def prismatic(
        self,
        point_a: Point,
        point_b: Point,
        *,
        axis_a: Sequence[float],
        axis_b: Sequence[float],
        name: str | None = None,
    ) -> PrismaticJoint:
        from .joints import PrismaticJoint

        joint = PrismaticJoint(point_a, point_b, axis_a=axis_a, axis_b=axis_b, name=name)
        return self.add_constraint(joint)

    def topology(self) -> MechanismTopology:
        """Return a structural topology snapshot of the mechanism."""
        from .topology import MechanismTopology

        return MechanismTopology(self)

    def mobility(self) -> int:
        """Return the planar lower-pair structural mobility estimate."""
        from .validation import structural_mobility

        return structural_mobility(self)

    def validate(self) -> ValidationReport:
        """Return a structural consistency report for the mechanism."""
        from .validation import validate_mechanism

        return validate_mechanism(self)

    def __getitem__(self, name: str) -> Link:
        return self._links_by_name[name]

    def _ensure_joint_belongs_here(self, joint: RevoluteJoint | PrismaticJoint) -> None:
        for point in (joint.point_a, joint.point_b):
            body = point.body
            if body.mechanism is not self:
                raise ValueError("joint points must belong to this mechanism")
            if body is not self.ground and not any(body is link for link in self._links):
                raise ValueError("joint point body is not registered in this mechanism")
            if not any(point is owned_point for owned_point in body.points):
                raise ValueError("joint point is not registered on its body")

    def __repr__(self) -> str:
        return f"Mechanism(name={self.name!r}, links={len(self.links)}, joints={len(self.joints)})"


def _validate_name(value: str, *, entity: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{entity} name must be a string")
    name = value.strip()
    if not name:
        raise ValueError(f"{entity} name must not be empty")
    return name
