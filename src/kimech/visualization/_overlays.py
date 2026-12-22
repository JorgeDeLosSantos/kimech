"""Private geometric constraint overlays shared by plot and animation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.lines import Line2D

from .._geometry import rotation_matrix
from ..constraints import DistanceConstraint, PointOnLineConstraint
from ..solution import Configuration


@dataclass
class _Overlay:
    constraint: DistanceConstraint | PointOnLineConstraint
    line: Line2D
    marker: Line2D | None = None

    def update(self, config: Configuration, scale: float) -> tuple[Line2D, ...]:
        if isinstance(self.constraint, DistanceConstraint):
            a = config.point_position(self.constraint.point_a)
            b = config.point_position(self.constraint.point_b)
            self.line.set_data([a[0], b[0]], [a[1], b[1]])
            return (self.line,)

        point = config.point_position(self.constraint.point)
        anchor = config.point_position(self.constraint.line_point)
        theta = config.body_pose(self.constraint.line_point.body)[2]
        axis = rotation_matrix(theta) @ np.asarray(self.constraint.axis)
        displacement = float(axis @ (point - anchor))
        # Show a representative section of the infinite line encompassing
        # the anchor and the projection of the point, with a small overhang.
        margin = 0.08 * scale
        start = anchor + (min(0.0, displacement) - margin) * axis
        end = anchor + (max(0.0, displacement) + margin) * axis
        self.line.set_data([start[0], end[0]], [start[1], end[1]])
        assert self.marker is not None
        self.marker.set_data([point[0]], [point[1]])
        return self.line, self.marker


def _draw_constraint_overlays(
    config: Configuration, scale: float, ax,
) -> list[_Overlay]:
    """Draw solved geometric relations without adding to axes data limits."""
    overlays = []
    for index, constraint in enumerate(config._constraints):
        if isinstance(constraint, DistanceConstraint):
            line = Line2D([], [], color="#8054a3", linewidth=1.3,
                          linestyle="--", zorder=3.1)
            line.set_gid(f"kimech-constraint:distance:{index}")
            overlay = _Overlay(constraint, line)
        elif isinstance(constraint, PointOnLineConstraint):
            line = Line2D([], [], color="#128078", linewidth=1.3,
                          linestyle="-.", zorder=3.1)
            line.set_gid(f"kimech-constraint:point-on-line:guide:{index}")
            marker = Line2D([], [], color="#128078", marker="D",
                            markersize=6, markerfacecolor="none",
                            markeredgewidth=1.4, linestyle="none", zorder=5.2)
            marker.set_gid(f"kimech-constraint:point-on-line:point:{index}")
            overlay = _Overlay(constraint, line, marker)
        else:
            # Coordinate coupling has no material connection to draw.
            continue
        for artist in overlay.update(config, scale):
            # Unlike add_line, add_artist does not grow data limits. The
            # finite guide section is clipped to the normal data viewport.
            ax.add_artist(artist)
        overlays.append(overlay)
    return overlays
