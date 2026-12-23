# Core concepts

## Mechanism

A {py:class}`~kimech.Mechanism` owns the ground body, mobile links, points, and
permanent constraints. Kimech supports planar revolute and prismatic joints as well as ideal fixed-distance, point-on-line, coordinate coupling and relative-angle constraints.

The model is declarative: geometry and connectivity are defined first, then the
solver operates on the completed mechanism.

`mechanism.coordinate_count` counts mobile planar coordinates and
`mechanism.constraint_equation_count` counts permanent scalar equations.
Their difference is the nominal mobility returned by `mechanism.mobility()`.
This count alone does not determine rank or prove solvability.

## Permanent constraints and mechanical joints

`Constraint` is the common semantic base; `Joint` is the subset representing ideal mechanical joints. The immutable objects are registered in a mechanism by identity. Factories such as `m.revolute(...)` and `m.distance(...)` construct and register them in one call. Alternatively, construct a supported object and use `m.add_constraint(obj)` once. Its referenced bodies, points and joints must already be registered in the same mechanism.

`m.constraints` contains every permanent relation in registration order, while `m.joints` remains the filtered R/P view. Drivers are not permanent constraints; they prescribe a natural coordinate of a registered R/P joint during a solve. General constraints may connect components that appear disconnected in the mechanical joint topology. That graph alone cannot determine mobility, rank or feasibility.

## Distance constraint

A {py:class}`~kimech.DistanceConstraint` maintains a prescribed positive distance between two points without introducing a rigid link. For example, a four-bar can be reduced to two mobile links connected to ground by revolute joints, with the coupler represented by one scalar distance equation:

```python
import numpy as np
from kimech import Mechanism, KinematicDriver, solve

m = Mechanism("reduced four-bar")
a = m.ground.add_point("A", (0, 0))
d = m.ground.add_point("D", (4, 0))
crank = m.add_link("crank")
rocker = m.add_link("rocker")
input_joint = m.revolute(a, crank.add_point("A", (0, 0)))
output_joint = m.revolute(d, rocker.add_point("D", (0, 0)))
b = crank.add_point("B", (1, 0))
c = rocker.add_point("C", (2, 0))
span = m.distance(b, c, distance=3.0, name="BC")

assert m.mobility() == 1  # 6 coordinates - 5 permanent equations
result = solve(
    m,
    drivers=KinematicDriver(input_joint, position=np.linspace(1.0, 1.5, 20),
                            velocity=0.5, acceleration=0.0),
    initial_guess={crank: (0, 0, 1.0), rocker: (4, 0, 1.9)},
)
rocker_angles = result.joint_coordinates(output_joint)
```

The two models describe the same motion of the crank and rocker on the same assembly branch, but the reduced model has no coupler body or coupler pose. The distance itself is not a driver. The distance is shown as a thin dashed segment by default, not as a rigid coupler.

## Point-on-line constraint

A {py:class}`~kimech.PointOnLineConstraint` keeps a point on an infinite line anchored in another body. Its axis is defined in the guide body's local frame, so the guide can move and rotate. Unlike a prismatic joint, it does not constrain relative orientation. It has no finite slot limits or contact behavior.

For a Scotch yoke, a crank pin lies on the vertical slot carried by a horizontally translating yoke:

```python
import numpy as np
from kimech import Mechanism, KinematicDriver, solve

m = Mechanism("Scotch yoke")
crank, yoke = m.add_link("crank"), m.add_link("yoke")
o = m.ground.add_point("O", (0, 0))
pin = crank.add_point("P", (1.2, 0))
anchor = yoke.add_point("Y", (0, 0))
input_joint = m.revolute(o, crank.add_point("O", (0, 0)))
slider = m.prismatic(o, anchor, axis_a=(1, 0), axis_b=(1, 0))
slot = m.point_on_line(pin, anchor, axis=(0, 1), name="slot")

theta = np.linspace(0.3, 1.7, 15)
result = solve(
    m,
    drivers=KinematicDriver(input_joint, position=theta,
                            velocity=0.8, acceleration=0.0),
    initial_guess={crank: (0, 0, theta[0]),
                   yoke: (1.2 * np.cos(theta[0]), 0, 0)},
)
np.testing.assert_allclose(result.joint_coordinates(slider),
                           1.2 * np.cos(theta), atol=1e-8)
```

The mechanism has six mobile coordinates and five permanent equations. The slot is a geometric relation, not a mechanical joint or driver. The point-on-line overlay shows a dash-dot guide and an open diamond at the pin.

## Coordinate coupling

A {py:class}`~kimech.CoordinateCouplingConstraint` imposes a linear relation between two existing natural joint coordinates. Both joints must be registered before adding the relation. For ideal external gears with compatible coordinate conventions, the ratio is the negative tooth-count ratio, while an optional offset specifies the phase.

```python
import numpy as np
from kimech import Mechanism, KinematicDriver, solve

m = Mechanism("ideal external gears")
gear_a, gear_b = m.add_link("gear_a"), m.add_link("gear_b")
a = m.ground.add_point("A", (0, 0))
b = m.ground.add_point("B", (3, 0))
ja = m.revolute(a, gear_a.add_point("A", (0, 0)))
jb = m.revolute(b, gear_b.add_point("B", (0, 0)))
transmission = m.couple(ja, jb, ratio=-2.0, offset=0.3)

theta = np.linspace(0, 4*np.pi, 40)
result = solve(
    m,
    drivers=KinematicDriver(ja, position=theta,
                            velocity=1.0, acceleration=0.0),
    initial_guess={gear_a: (0, 0, 0), gear_b: (3, 0, 0.3)},
)
np.testing.assert_allclose(result.joint_coordinates(jb),
                           -2.0*theta + 0.3, atol=1e-8)
```

The relation also supports rack-and-pinion (rotation to translation or vice versa) and coupled translations. A rack-and-pinion ratio in R/P order has units of length per radian; in P/R order it has units of radians per length. Offsets have the units of the second coordinate. Convert dimensioned ratios and offsets along with other lengths when changing units.

The coupling removes one nominal degree of freedom, not one mechanical joint. It neither models tooth/contact geometry nor checks whether a physical transmission is feasible. Rotations remain continuous over multiple turns. The visualization does not invent gear geometry or a material connection for the coupling.

## Relative angle

A {py:class}`~kimech.RelativeAngleConstraint` holds the orientation of body B relative to body A at a prescribed finite angle in radians. The bodies must be distinct and can include ground. No reference points are needed, and angles are not wrapped modulo a full revolution.

```python
orientation = m.relative_angle(m.ground, yoke, angle=0.3)
```

Together with a suitable point-on-line relation, a relative angle can reproduce the two permanent equations of a prismatic joint. The two scalar constraints are not a mechanical joint, however, so they do not expose a prismatic coordinate or support directly driving that coordinate.

## Kinematic Driver

A {py:class}`~kimech.KinematicDriver` prescribes the natural coordinate of one
revolute or prismatic joint.

```python
driver = KinematicDriver(
    joint,
    position=positions,
    velocity=omega,
    acceleration=alpha,
)
```

`position` is required. `velocity` and `acceleration` are optional physical
time derivatives. Scalar differential values are broadcast over a position
history.

The Driver is **not** a motor or actuator model. It does not contain torque,
force, inertia, numerical integration, or solver settings.

## Solve and continuation

{py:func}`~kimech.solve` solves the requested Driver samples in order. Position
sweeps use predictor-corrector continuation, warm-start fallback, and bounded
adaptive subdivision when recovery is required.

With multiple drivers, continuation follows the ordered vector of prescribed coordinates rather than a separate time variable.

## KinematicSolution

A {py:class}`~kimech.KinematicSolution` stores the accepted state history and
an ordered tuple of driver prescriptions used to obtain it.

```python
solution.drivers
solution.coordinates
solution.coordinate_velocities
solution.coordinate_accelerations
solution.diagnostics
solution.time
```

Indexing returns a {py:class}`~kimech.Configuration`; slicing returns another
`KinematicSolution`.

## Diagnostics

Solve-generated solutions expose {py:class}`~kimech.SolveDiagnostics`.
Condition numbers, ranks, singular values, residuals, accepted strategies, and
subdivision counts describe the selected formulation. `constraint_ranks` and
`rank_issues` distinguish permanent rank loss from dependent drivers.
`instantaneous_mobilities` gives the linearized nullity at accepted samples;
it need not coincide with nominal mobility or finite mobility. `joint_ranks`
remains a compatibility alias.

## Driver-coordinate sensitivity

Use {py:func}`~kimech.driver_sensitivity` after a successful solve:

```python
from kimech import driver_sensitivity

sensitivity = driver_sensitivity(solution)
dq_du = sensitivity.coordinate_derivatives
```

For now, this analysis requires a solution with exactly one driver. It computes
local derivatives with respect to that driver coordinate, not time.

An ordered list of drivers passed as `solve(mechanism, drivers=[d1, d2], ...)`
allows fully prescribed mechanisms with two or more independent degrees of
freedom. Every driver must have the same number of position samples; velocity
and acceleration are computed only if all drivers provide the corresponding
physical derivatives.
