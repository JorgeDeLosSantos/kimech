"""Private geometry evaluation for a prepared planar coordinate layout.

The context is independent of constraints and drivers. Values and derivatives
use physical coordinates (not scaled coordinates). No acceleration input or
configuration-dependent global cache is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._geometry import normalize_axis, perpendicular, rotation_matrix
from .model import Ground, Link, Mechanism, Point

_Body = Link | Ground


class GeometryLayout:
    """Snapshot the explicit ordering of mobile-body coordinate blocks.

    A snapshot can retain a subset of registered links (for example, an earlier
    analysis after append-only model changes). Ground contributes no columns.
    """

    __slots__ = ("_ground", "_links", "_columns")

    def __init__(self, mechanism: Mechanism, links: Sequence[Link]) -> None:
        if not isinstance(mechanism, Mechanism):
            raise TypeError("mechanism must be a Mechanism")
        snapshot = tuple(links)
        registered = set(mechanism.links)
        columns: dict[Link, slice] = {}
        for index, link in enumerate(snapshot):
            if not isinstance(link, Link):
                raise TypeError("geometry layout links must be Link objects")
            if link not in registered or link.mechanism is not mechanism:
                raise ValueError("layout link is not registered in this mechanism")
            if link in columns:
                raise ValueError("geometry layout contains a duplicate link")
            columns[link] = slice(3 * index, 3 * index + 3)
        self._ground = mechanism.ground
        self._links = snapshot
        self._columns = columns

    @property
    def links(self) -> tuple[Link, ...]:
        return self._links

    @property
    def coordinate_count(self) -> int:
        return 3 * len(self._links)

    def columns(self, body: _Body) -> slice | None:
        """Return the body block in the snapshot, or None for its ground."""
        if body is self._ground:
            return None
        if not isinstance(body, (Link, Ground)):
            raise TypeError("body must be a Link or Ground")
        if not isinstance(body, Link) or body not in self._columns:
            raise ValueError("body does not belong to this geometry layout")
        return self._columns[body]


@dataclass(frozen=True, slots=True)
class GeometryPrimitive:
    """Value and local derivatives of one geometric primitive.

    The value is a vector (one component for orientation, two for a point or
    direction). The Jacobian is (m, 3) for a mobile body and (m, 0) for ground.
    Columns identify the local block in global q. Velocity and acceleration_bias
    are None without q_dot; otherwise bias is D_q(J q_dot)[q_dot], not total
    acceleration. Arrays belong to the result; changing them cannot change the
    context or other evaluations.
    """

    value: np.ndarray
    columns: slice | None
    jacobian: np.ndarray
    velocity: np.ndarray | None
    acceleration_bias: np.ndarray | None


class GeometryEvaluation:
    """Evaluate local primitives at one snapshot of q and optionally q_dot."""

    __slots__ = ("_layout", "_q", "_q_dot")

    def __init__(
        self,
        layout: GeometryLayout,
        q: Sequence[float] | np.ndarray,
        q_dot: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        self._layout = layout
        self._q = _finite_state(q, layout.coordinate_count, name="q")
        self._q_dot = (
            None if q_dot is None
            else _finite_state(q_dot, layout.coordinate_count, name="q_dot")
        )

    @property
    def coordinate_count(self) -> int:
        return self._layout.coordinate_count

    def point(self, point: Point) -> GeometryPrimitive:
        """Evaluate the global position of an owned local point."""
        if not isinstance(point, Point):
            raise TypeError("point must be a Point")
        columns, state, rates = self._body_state(point.body)
        if not any(point is registered for registered in point.body.points):
            raise ValueError("point is not registered on its body")
        radial = rotation_matrix(state[2]) @ point.local
        value = state[:2] + radial
        block = np.column_stack((np.eye(2), perpendicular(radial)))
        bias = None if rates is None else -(rates[2] ** 2) * radial
        return _primitive(value, columns, block, rates, bias)

    def direction(
        self, body: _Body, axis: Sequence[float],
    ) -> GeometryPrimitive:
        """Evaluate a global unit direction from a nonzero local axis."""
        columns, state, rates = self._body_state(body)
        local = np.asarray(normalize_axis(axis), dtype=float)
        value = rotation_matrix(state[2]) @ local
        block = np.column_stack((np.zeros((2, 2)), perpendicular(value)))
        bias = None if rates is None else -(rates[2] ** 2) * value
        return _primitive(value, columns, block, rates, bias)

    def orientation(self, body: _Body) -> GeometryPrimitive:
        """Evaluate the continuous body angle (no branch wrapping)."""
        columns, state, rates = self._body_state(body)
        value = np.array([state[2]], dtype=float)
        block = np.array([[0.0, 0.0, 1.0]])
        bias = None if rates is None else np.zeros(1, dtype=float)
        return _primitive(value, columns, block, rates, bias)

    def _body_state(
        self, body: _Body,
    ) -> tuple[slice | None, np.ndarray, np.ndarray | None]:
        columns = self._layout.columns(body)
        if columns is None:
            return (
                None,
                np.zeros(3, dtype=float),
                None if self._q_dot is None else np.zeros(3, dtype=float),
            )
        return (
            columns,
            self._q[columns],
            None if self._q_dot is None else self._q_dot[columns],
        )


def _primitive(
    value: np.ndarray,
    columns: slice | None,
    block: np.ndarray,
    rates: np.ndarray | None,
    bias: np.ndarray | None,
) -> GeometryPrimitive:
    if columns is None:
        block = np.empty((value.size, 0), dtype=float)
        velocity = None if rates is None else np.zeros_like(value)
    else:
        velocity = None if rates is None else block @ rates
    return GeometryPrimitive(value, columns, block, velocity, bias)


def _finite_state(
    value: Sequence[float] | np.ndarray, count: int, *, name: str,
) -> np.ndarray:
    state = np.asarray(value, dtype=float)
    if state.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},)")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"{name} must contain only finite values")
    return state.copy()
