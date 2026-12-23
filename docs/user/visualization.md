# Visual conventions: links, ground, joints and constraints

Kimech renders **kinematic schematics**, not detailed part geometry.
`plot(configuration)` draws one solved configuration and
`animate(solution)` reuses the same visual grammar for an ordered history.

## Ground and mobile links

- **Mobile links** are drawn from their structural joint points and geometric constraint anchors (a line between
  two points or a hub-and-spokes scaffold for three or more).
- **Ground** is an inertial reference body, **not** a bar connecting all
  its attachment points. Its anchors are never joined by a ground scaffold.
- A **revolute joint connected to ground** has a small light-gray triangular
  support directly below its pivot. Other revolute joints keep the circular
  marker but do not receive a ground support.
- A **prismatic joint** keeps its visible guide and rectangular slider,
  including when its guide belongs to ground. No additional ground line is
  drawn between that guide and unrelated supports.
- Extra ground reference points remain separately visible without introducing
  geometry connecting them to the mechanism.

The support triangles are deliberately subdued and adapt to nearby anchor
spacing, so neighboring supports do not merge visually when the rest of the
mechanism spans a much larger distance. This emphasizes the moving structure. They are geometrically fixed throughout animations; they
do **not** represent added physical bodies or constraints.

## General constraints

- **Distance:** thin purple dashed segment between the two reference points, not a material bar or a pair of revolute markers.
- **Point on line:** teal dash-dot guide and an open diamond at the constrained point. The guide follows its anchor body's pose and shows a representative section of the infinite line; endpoints are not physical stops.
- **Coordinate coupling:** no invented gear or material connection is drawn.
- **Relative angle:** reflected in the solved body poses, without a separate overlay.

The overlays are enabled by default. They do not expand the viewport. Set `show_constraint_overlays=False` to hide them in both `plot()` and `animate()` without hiding normal joint graphics or changing the underlying body scaffolds.

The result's snapshotted links and constraints determine the displayed mechanism; later registrations do not alter previous results or slices. The points on existing bodies are not a deep-frozen geometry snapshot.

## Plot and animate

```python
from kimech.visualization import plot, animate

fig, ax = plot(solution[0])
animation = animate(solution, trace_points=[point_p])
```

A solved `KinematicSolution` is necessary for `animate()`; its frame
interval and `fps` are **presentation settings**, not physical integration.
Trace points are optional. See [Examples](examples.md) for runnable mechanisms,
including the four-bar, slider-crank and Multi-DOF 2R.

## Structural topology is a separate view

```python
from kimech.visualization import plot_topology

fig, ax = plot_topology(mechanism)
```

This drawing shows the body–joint connectivity as a **graph**, not physical
placement. Its ground node is therefore a real graph vertex and should not
be confused with the small fixed-pivot supports in `plot()`. General constraints are not joint graph edges.
