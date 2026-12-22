# Kimech — Package structure and public API

> Status: public API on the development branch for `0.8.0` (unreleased).
>
> Kimech `0.7.0` intentionally breaks the older `0.6.x` `driver=` API. See [`CHANGELOG.md`](../CHANGELOG.md) for migration guidance. [`study-0.6.0-kinematic-driver.md`](study-0.6.0-kinematic-driver.md) is historical.

## 1. Overview

Kimech models planar rigid-body mechanisms declaratively and solves position, velocity and acceleration kinematics for one or more independent prescribed joint coordinates.

A differential sweep looks like:

```python
import numpy as np

from kimech import KinematicDriver, Mechanism, solve

mechanism = Mechanism("four_bar")
# ... declare links, points, and joints ...

input_positions = np.linspace(0.8, 1.3, 60)
driver = KinematicDriver(
    input_joint,
    position=input_positions,
    velocity=1.5,
    acceleration=0.0,
)

solution = solve(
    mechanism,
    drivers=driver,
    initial_guess=initial_guess,
)

positions = solution.point_positions(point_p)
velocities = solution.point_velocities(point_p)
accelerations = solution.point_accelerations(point_p)
```

An ordered set of `KinematicDriver.position` histories parameterizes the requested path through input-coordinate space; it is not interpreted as physical time. Each driver targets the natural coordinate of one revolute or prismatic joint. Optional `velocity` and `acceleration` values are physical derivatives with respect to a common external time variable.

## 2. Package structure

```text
src/
└── kimech/
    ├── __init__.py
    ├── model.py
    ├── constraints.py
    ├── joints.py
    ├── driver.py
    ├── topology.py
    ├── sensitivity.py
    ├── solution.py
    ├── diagnostics.py
    ├── solver.py
    ├── validation.py
    ├── errors.py
    ├── _geometry.py
    ├── _constraints.py
    ├── _differential.py
    ├── _scaling.py
    └── visualization/
        ├── __init__.py
        ├── plot.py
        └── animation.py
```

The package remains intentionally flat. Mechanism-specific solver classes, backend registries, and plugin systems are not part of `0.8.0`.

### Module responsibilities

- `model.py` owns `Mechanism`, `Link`, `Ground`, and `Point`, including topology and local point geometry. Models do not store solved state or perform numerical solves.
- `constraints.py` owns the public `Constraint` base and immutable `DistanceConstraint`, `PointOnLineConstraint`, `CoordinateCouplingConstraint`, and `RelativeAngleConstraint`.
- `joints.py` owns immutable `RevoluteJoint` and `PrismaticJoint` domain objects.
- `driver.py` owns `KinematicDriver`, the prescribed kinematic coordinate and its optional differential data.
- `topology.py` owns immutable-from-the-caller's-perspective structural topology snapshots through `MechanismTopology`.
- `sensitivity.py` provides explicit driver-coordinate sensitivity analysis through `driver_sensitivity()` and `DriverSensitivity`.
- `_geometry.py` contains private planar numerical helpers.
- `_constraints.py` assembles private residual, Jacobian, and analytic second-order constraint contributions.
- `_differential.py` solves private velocity and acceleration linear systems and independently verifies their residuals.
- `_scaling.py` constructs private dimensionless numerical scaling used consistently by position, velocity, and acceleration solves.
- `solver.py` validates and normalizes the solve problem, performs complete position continuation first, then optional velocity and acceleration phases, and returns result objects.
- `solution.py` owns solver-independent kinematic state and derived entity queries through `Configuration` and `KinematicSolution`.
- `diagnostics.py` owns structured numerical histories exposed through `SolveDiagnostics`.
- `validation.py` provides lightweight structural validation and mobility estimation.
- `errors.py` defines the public Kimech exception hierarchy.
- `visualization` renders configurations and solutions with Matplotlib without mutating them.

Private modules and names beginning with `_` are implementation details, not public API.

## 3. Imports and dependencies

The public core surface is available from `kimech`:

```python
from kimech import (
    Configuration,
    Constraint,
    DistanceConstraint,
    CoordinateCouplingConstraint,
    RelativeAngleConstraint,
    PointOnLineConstraint,
    Ground,
    Joint,
    KinematicDriver,
    DriverSensitivity,
    InvalidModelError,
    KimechError,
    KinematicSolution,
    KinematicSolveError,
    Link,
    Mechanism,
    MechanismTopology,
    Point,
    PrismaticJoint,
    RevoluteJoint,
    SolveDiagnosticSummary,
    SolveDiagnostics,
    SolveFailureContext,
    ValidationReport,
    driver_sensitivity,
    solve,
)
```

Visualization is imported separately:

```python
from kimech.visualization import animate, plot, plot_topology
```

The core dependencies are NumPy and SciPy. Visualization is an optional extra containing Matplotlib and Pillow:

```bash
pip install -e ".[viz]"
```

Top-level `import kimech` does not require Matplotlib.

## 4. Model API

### `Mechanism`

```python
mechanism = Mechanism(name="four_bar")
```

The implemented interface includes:

```python
class Mechanism:
    @property
    def name(self) -> str | None: ...

    @property
    def ground(self) -> Ground: ...

    @property
    def links(self) -> tuple[Link, ...]: ...

    @property
    def constraints(self) -> tuple[Constraint, ...]: ...

    @property
    def joints(self) -> tuple[RevoluteJoint | PrismaticJoint, ...]: ...

    def add_link(self, name: str) -> Link: ...
    def revolute(...) -> RevoluteJoint: ...
    def prismatic(...) -> PrismaticJoint: ...
    def distance(point_a, point_b, *, distance: float, name=None) -> DistanceConstraint: ...
    def point_on_line(point, line_point, *, axis, name=None) -> PointOnLineConstraint: ...
    def couple(joint_a, joint_b, *, ratio: float, offset: float = 0.0, name=None) -> CoordinateCouplingConstraint: ...
    def relative_angle(body_a, body_b, *, angle: float, name=None) -> RelativeAngleConstraint: ...
    @property
    def coordinate_count(self) -> int: ...
    @property
    def constraint_equation_count(self) -> int: ...
    def add_constraint(self, constraint: Constraint) -> Constraint: ...
    def topology(self) -> MechanismTopology: ...
    def mobility(self) -> int: ...
    def validate(self) -> ValidationReport: ...
    def __getitem__(self, name: str) -> Link: ...
```

`links` and `constraints` are tuples in deterministic registration order. `joints` is the filtered view of mechanical joints, preserving order and identity. Both prismatic axes are explicit and required. The read-only `coordinate_count` is three per mobile link; `constraint_equation_count` is the number of permanent scalar equations, not the number of constraint objects. Neither includes drivers. `mobility()` is their difference, not a numerical rank or proof of finite mobility.

### `Link`, `Ground`, and `Point`

Links and ground own points:

```python
crank = mechanism.add_link("crank")
point_a = crank.add_point("A", (0.0, 0.0))
same_point = crank["A"]
```

A `Point` exposes `name`, `body`, and `local`. `local` returns a safe NumPy copy with shape `(2,)`.

### Joints

`RevoluteJoint` stores `point_a`, `point_b`, and optional `name`.

`PrismaticJoint` additionally stores normalized local `axis_a` and `axis_b`. `axis_a` defines the sign of the natural prismatic coordinate and its derivatives.


### Distance constraints

`DistanceConstraint(point_a, point_b, distance, name=None)` is an immutable permanent relation, not a joint. Its two points must be on distinct bodies in the same mechanism, and the distance must be a finite positive scalar in the model's length units. Both reference points must be registered on their bodies before the constraint is registered.

```python
from kimech import DistanceConstraint

span = mechanism.distance(point_a, point_b, distance=150.0, name="AB")
# Equivalent construction (register once, instead of the factory):
# span = mechanism.add_constraint(DistanceConstraint(point_a, point_b, 150.0))
```

Each distance contributes one equation, `dot(r_B - r_A, r_B - r_A) - distance**2 = 0`, and no mobile link or driver coordinate. Use a revolute joint for point coincidence rather than prescribing zero distance. It is included in `mechanism.constraints`, structural mobility, dependency validation and solve snapshots, but not `mechanism.joints` or the mechanical joint graph. Rendered by default as a thin dashed distance overlay.

### Point-on-line constraints

`PointOnLineConstraint(point, line_point, axis, name=None)` is an immutable scalar relation. The point and line anchor must be registered on distinct bodies in the same mechanism. The axis is a finite nonzero local direction on the line anchor's body and is normalized; the guide may be fixed or move and rotate.

```python
from kimech import PointOnLineConstraint

slot = mechanism.point_on_line(point, line_point, axis=(0, 1), name="slot")
# Equivalent construction (register once, instead of the factory):
# slot = mechanism.add_constraint(PointOnLineConstraint(point, line_point, (0, 1)))
```

The equation is `dot(normal, r_point - r_line_point) = 0`, where the normal rotates with the guide body. The line is infinite: there are no bounds, contact forces, or relative orientation restrictions. Unlike a prismatic joint, this adds one equation, not two. It belongs to `mechanism.constraints`, not `mechanism.joints`, and is not a driver coordinate or a mechanical graph edge. Rendered by default as a dash-dot guide and point marker.

### Coordinate coupling

`CoordinateCouplingConstraint(joint_a, joint_b, ratio, offset=0.0, name=None)` imposes `h_b = ratio * h_a + offset` on the same natural joint coordinates used by drivers. Both joints must be distinct registered revolute or prismatic joint instances of the same mechanism. The ratio is a finite nonzero signed scalar in units B/A; the finite offset is in units B and defaults to zero (never inferred).

```python
from kimech import CoordinateCouplingConstraint

transmission = mechanism.couple(joint_a, joint_b, ratio=-2.0, offset=0.3)
# Equivalent construction (register once):
# transmission = mechanism.add_constraint(
#     CoordinateCouplingConstraint(joint_a, joint_b, -2.0, 0.3))
```

R/R, R/P, P/R and P/P are supported. The equation has the second coordinate's dimension. Angular coordinates are continuous, not wrapped modulo 2π. A coupling adds one permanent equation, not a joint, graph edge or driver coordinate. Either joint can be driven, provided the complete mechanism has independent drivers. No gear profile, contact, center distance, or mechanical transmission feasibility is checked.

### Relative angle

`RelativeAngleConstraint(body_a, body_b, angle, name=None)` prescribes `theta_b - theta_a = angle`, with a finite angle in radians and no modulo wrapping. The distinct bodies must be registered in the same mechanism; either can be ground, and no points are required.

```python
orientation = mechanism.relative_angle(mechanism.ground, link, angle=0.3)
```

This relation adds one angular equation. Combined with point-on-line it can reproduce the permanent equations of a suitably oriented prismatic joint, but it creates neither a mechanical joint nor a natural joint coordinate that can be driven. It does not create a material connection or a separate visual overlay.

### Structural topology

```python
topology = mechanism.topology()
```

`MechanismTopology` is a structural snapshot of the mechanism modeled semantically as an undirected body-joint multigraph. Bodies are vertices and joints are edges; parallel joints between the same pair of bodies retain their identities.

The snapshot exposes:

```python
topology.mechanism
topology.bodies
topology.joints

topology.incident_joints(body)
topology.adjacent_bodies(body)
topology.joints_between(body_a, body_b)
topology.degree(body)

topology.connected_components
topology.is_connected
topology.cycle_rank
```

Ordering is deterministic. `bodies` contains ground first and then mobile links in creation order; joint-valued queries preserve joint creation order. `degree(body)` counts incident joints rather than unique neighboring bodies.

`cycle_rank` is the undirected multigraph quantity `E - V + C`. It is purely structural and is not mobility, constraint rank, or an assembly-mode count.

Topology objects use snapshot semantics: extending the source mechanism later does not change an existing `MechanismTopology`. Calling `mechanism.topology()` again produces a fresh structural snapshot.

## 5. Solving

A solve receives one or more explicit `KinematicDriver` objects. The `drivers=` parameter accepts either a single driver or an ordered sequence:

```python
driver = KinematicDriver(
    input_joint,
    position=input_positions,
    velocity=1.5,
    acceleration=0.0,
)

solution = solve(
    mechanism,
    drivers=driver,
    initial_guess=initial_guess,
    time=None,
)

# Multi-DOF uses a list/tuple with one driver per independent motion:
# result = solve(mechanism, drivers=[driver_1, driver_2], initial_guess=guess)
```

Every prescribed joint must belong to the mechanism. Drivers cannot prescribe the same joint twice, and the number of independent drivers must agree with the structural mobility.

`position` is required and may be either a finite scalar or a finite, non-empty one-dimensional sequence. All driver position histories must have the same number of samples; samples are synchronized by index, without automatic interpolation or position broadcasting. `solve()` always returns a `KinematicSolution`:

- scalar positions for all drivers produce a one-sample solution;
- one-dimensional histories of matching length produce an ordered multi-sample solution.

For a scalar solve, access the configuration with `solution[0]`.

The requested kinematic level is determined by the optional differential data, which must be available for **all** drivers at each requested level:

```text
positions only
    -> position

positions + all driver velocities
    -> position + velocity

positions + all driver velocities + all driver accelerations
    -> position + velocity + acceleration
```

`acceleration` without `velocity` is invalid. `None` means a differential level was not requested; `0.0` is a valid physical derivative and requests that level.

When driver position is scalar, requested differential data must also be scalar. For a position sweep, `velocity` and `acceleration` may each be either:

- a scalar, explicitly broadcast to every sample; or
- a one-dimensional array with exactly the same length as `position`.

General NumPy broadcasting is not part of the public contract. Individual histories are validated by `KinematicDriver`; alignment and joint ownership are validated by `solve()`.

### Position semantics

For sweeps, user sample order is preserved; continuation proceeds along the straight segment between successive prescribed-input vectors and each accepted configuration warm-starts the next position solve. Differential phases run only after the complete position history has been accepted, so requesting velocity or acceleration does not alter branch continuation.

`initial_guess` is required because it selects the numerical starting state and, in mechanisms with multiple assembly branches, helps select the intended branch. It may be either:

- a mapping containing exactly every mobile link with an `(x, y, theta)` pose; or
- a compatible `Configuration` from the same mechanism snapshot.

Kimech internally solves the position problem in dimensionless scaled coordinates and validates accepted configurations with a dimensionless residual tolerance. Public positions and derived quantities remain in the user's original units.

The solver requires a square constraint system: the sum of permanent scalar equation counts plus the number of drivers equals `3 * len(links)`. For R/P-only models this reduces to `2 * len(joints) + len(drivers) == 3 * len(links)`. Numerical rank checks distinguish permanent rank loss from dependent drivers.

### Differential formulation

Position satisfies

\[
\Phi(q,u)=0.
\]

Velocity solves

\[
J(q)\dot q=b_v,
\]

The geometric rows of `b_v` are zero; the final rows contain all prescribed joint-coordinate velocities in driver order.

Acceleration solves

\[
J(q)\ddot q=b_a(q,\dot q,\ddot u).
\]

Kimech reuses the analytic position Jacobian and computes analytic second-order bias terms. It does not obtain production derivatives by finite-differencing neighboring configurations, and it does not construct a public `J_dot` or Hessian API.

## 6. Time semantics

Aligned `KinematicDriver.position` samples define an ordered path in prescribed-input space. An optional `time=` argument to `solve()` associates those requested samples with physical instants.

For a multi-sample solve, `time` must be a finite one-dimensional array with the common sample count and must be strictly increasing. A scalar driver position may use a finite scalar time. Omitting `time` leaves the solution untimed.

Supplying time does **not**:

- change continuation from the prescribed-input path to time;
- alter predictor/corrector step selection;
- trigger numerical integration;
- numerically differentiate driver position;
- verify consistency between supplied position, velocity, and acceleration histories.

The dot notation keeps its standard physical meaning. Driver `velocity` and `acceleration`, generalized differential state, and derived differential queries are derivatives with respect to one common external physical time variable.

When time is supplied:

```python
solution.time      # shape (N,)
solution[i].time   # scalar
```

Slicing preserves the corresponding time samples. Result containers do not impose increasing order after slicing, so operations such as `solution[::-1]` retain the reversed time history.

Animation `fps` remains presentation-only and is not a physical integration step.

A representative constant-speed four-bar prescription is:

```python
time = np.linspace(0.0, 2.0, 201)
theta0 = np.deg2rad(30.0)
omega = 5.0

driver = KinematicDriver(
    crank_joint,
    position=theta0 + omega * time,
    velocity=omega,
    acceleration=0.0,
)

solution = solve(
    mechanism,
    drivers=driver,
    time=time,
    initial_guess=initial_guess,
)
```

This remains a prescribed kinematic history: Kimech does not integrate the crank motion forward in time. The same driver solved without `time=` produces the same position, velocity, and acceleration states; `time` adds the physical sample association only.

## 7. `Configuration`

A `Configuration` always stores generalized position state and may store velocity and acceleration state.

Important properties:

```python
config.mechanism
config.drivers
config.time

config.coordinates
config.coordinate_velocities
config.coordinate_accelerations

config.has_velocity
config.has_acceleration
```

Generalized arrays have shape `(3*n,)`, ordered as `(x, y, theta)` for each mobile body in the retained link snapshot.

Acceleration state implies velocity state. Querying unavailable differential state raises `ValueError` rather than returning `None`.

### Body queries

```python
config.body_pose(body)          # (x, y, theta)
config.body_velocity(body)      # (vx, vy, omega)
config.body_acceleration(body)  # (ax, ay, alpha)
```

Ground pose is the zero-coordinate identity. Ground differential state is zero only when the corresponding result capability exists.

### Point queries

```python
config.point_position(point)      # (2,)
config.point_velocity(point)      # (2,)
config.point_acceleration(point)  # (2,)
```

Point velocity and acceleration are derived from rigid-body state, including tangential and centripetal contributions.

### Joint queries

```python
config.joint_coordinate(joint)
config.joint_velocity(joint)
config.joint_acceleration(joint)
```

These operate on the same natural joint coordinate family:

- revolute: relative unwrapped angle and its derivatives;
- prismatic: signed displacement along `axis_a` and its derivatives.

## 8. `KinematicSolution`

A `KinematicSolution` stores an ordered history of accepted state.

Important properties:

```python
solution.mechanism
solution.drivers
solution.time

solution.coordinates
solution.coordinate_velocities
solution.coordinate_accelerations

solution.has_velocity
solution.has_acceleration
```

Each `solution.drivers` entry retains the requested joint and aligned
position/velocity/acceleration histories. For a single-driver case:

```python
solution.drivers[0].joint
solution.drivers[0].position       # shape (N,) for a sweep
solution.drivers[0].velocity
solution.drivers[0].acceleration
```

`solution[i].drivers` is a tuple of the corresponding single-sample
prescriptions. Generalized state shapes do not depend on the number of drivers:

- `coordinates`: `(N, 3*n)`;
- optional generalized differential histories: `(N, 3*n)`;
- optional `time`: `(N,)`.

### Indexing

```python
config = solution[i]
```

Integer indexing returns a `Configuration` preserving all position, velocity, acceleration, driver, and time metadata available at sample `i`. Slicing returns a new `KinematicSolution` over the selected samples, and iteration yields `Configuration` objects in solution order.

### History queries

```python
solution.point_positions(point)         # (N, 2)
solution.point_velocities(point)        # (N, 2)
solution.point_accelerations(point)     # (N, 2)

solution.body_poses(body)               # (N, 3)
solution.body_velocities(body)          # (N, 3)
solution.body_accelerations(body)       # (N, 3)

solution.joint_coordinates(joint)       # (N,)
solution.joint_velocities(joint)        # (N,)
solution.joint_accelerations(joint)     # (N,)
```

Array properties and query results are safe values/copies and do not expose mutable internal state.

`KinematicSolution` behaves as an immutable sequence by protocol:

```python
config = solution[i]       # Configuration
subset = solution[a:b]     # KinematicSolution
reverse = solution[::-1]   # KinematicSolution

for config in solution:
    ...
```

Fancy indexing and mutation operations such as item assignment, `append`, or `extend` are not part of the public API. Empty `KinematicSolution` objects are valid containers, although `solve()` does not produce them.

### D17 — Jacobian rank diagnostics

`SolveDiagnostics.ranks` describes the complete dimensionless driven Jacobian.
`SolveDiagnostics.constraint_ranks` records the rank of all permanent rows, and
`SolveDiagnostics.rank_issues` classifies each accepted sample as
`regular`, `joint_rank_loss` (permanent rank loss), or `dependent_drivers`.
The summary reports `minimum_constraint_rank` and counts by issue type.

For solve-generated diagnostics, `coordinate_count` and `constraint_row_count`
refer to the solved snapshot. `nominal_mobility` is their difference;
`instantaneous_mobilities` is coordinate count minus permanent rank (a local
linearized nullity, not a guarantee of finite motion).
`constraint_rank_deficiencies` is permanent row count minus permanent rank;
`driver_ranks` is full rank minus permanent rank. Both ranks use a shared
absolute tolerance derived from the scaled full Jacobian.

Compatibility: `joint_ranks`, `minimum_joint_rank` and the `joint_rank` field
of `SolveFailureContext` remain available; they refer to all permanent rows.
Prefer `constraint_ranks`, `minimum_constraint_rank` and `constraint_rank`
(the latter a read-only alias on failure context) in new code. The string
`joint_rank_loss` is unchanged for compatibility. A manually constructed
`SolveDiagnostics` without snapshot counts returns `None` for metrics that
require those counts.

A position may be valid at a singularity, but Kimech does not invent
nonunique velocities or accelerations. A nonlinear corrector failure is
reported as `nonconvergence`, not automatically as a singularity.

## 9. Driver-coordinate sensitivity

Driver-coordinate sensitivity is an explicit downstream analysis of an accepted solution:

```python
solution = solve(...)
sensitivity = driver_sensitivity(solution)
```

It evaluates the local derivative

\[
\frac{dq}{du}
\]

at every requested configuration, where `u` is the coordinate prescribed by `solution.drivers[0]`. In 0.8.0, `driver_sensitivity()` remains limited to solutions with **exactly one** driver and rejects Multi-DOF solutions explicitly. Sensitivity is not a time derivative and does not require driver velocity or acceleration data.

`DriverSensitivity` exposes:

```python
sensitivity.mechanism
sensitivity.driver
sensitivity.coordinate_derivatives

sensitivity.body_pose_derivatives(body)
sensitivity.point_position_derivatives(point)
sensitivity.joint_coordinate_derivatives(joint)
```

For `N` configurations and `n` mobile bodies, `coordinate_derivatives` has shape `(N, 3*n)`. The selected driver coordinate has derivative one up to numerical precision.

The values are returned in the user's coordinate convention. With a revolute driver, translational components are length per driver angle; with a prismatic driver, translational components are length per driver displacement. Kimech does not attach a unit package.

Sensitivity reuses the dimensionless scaled driven Jacobian formulation. If a reliable tangent cannot be computed at a requested sample, `driver_sensitivity()` raises `KinematicSolveError` with structured failure context. The original position solution remains valid and unchanged.

Sensitivity is deliberately not computed by every `solve()` call and no `compute_sensitivity` flag is provided. This keeps analysis optional and avoids redefining a valid position solution when the selected driven coordinate becomes locally singular.

See [`study-0.5.0-input-sensitivity.md`](study-0.5.0-input-sensitivity.md).

## 10. Intentional breaking changes

For `0.8.0`, existing public R/P model factories and the `drivers=` solve contract are preserved. The new canonical permanent-rank names retain compatibility aliases; general constraints change the interpretation of the old names. See [migration to 0.8.0](user/migration-0.8.0.md). Earlier pre-1.0 breaking changes remain historical.

For `0.7.0` (breaking change):

```text
solve(mechanism, driver=...)
    -> solve(mechanism, drivers=...)

KinematicSolution.driver
Configuration.driver
    -> KinematicSolution.drivers
       Configuration.drivers
```

For `0.6.0` (historical, superseded by the 0.7.0 driver tuple):

```text
KinematicSolution.input_joint
KinematicSolution.input_positions
KinematicSolution.input_velocities
KinematicSolution.input_accelerations
    -> KinematicSolution.driver

Configuration.input_joint
Configuration.input_position
Configuration.input_velocity
Configuration.input_acceleration
    -> Configuration.driver

input_sensitivity(...)
InputSensitivity
    -> driver_sensitivity(...)
       DriverSensitivity

SolveFailureContext.input_index
SolveFailureContext.input_position
    -> SolveFailureContext.sample_index
       SolveFailureContext.driver_positions
```

For `0.3.0`:

```text
solve(..., input=..., values=...)
    -> solve(..., input_joint=..., input_position=...)

solve(... scalar position ...) -> Configuration
    -> solve(... scalar position ...) -> KinematicSolution(len=1)

Configuration.input_value
    -> Configuration.input_position

KinematicSolution.input_values
    -> KinematicSolution.input_positions
```

The earlier `0.2.0` result-method renames remain:

```text
Configuration.pose()
    -> Configuration.body_pose()

KinematicSolution.link_poses()
    -> KinematicSolution.body_poses()
```

See [`CHANGELOG.md`](../CHANGELOG.md).

## 11. Solve diagnostics

Solutions returned by `solve()` include structured numerical diagnostics:

```python
diagnostics = solution.diagnostics

condition = diagnostics.condition_numbers
sigma_min = diagnostics.min_singular_values
rank = diagnostics.ranks
subdivisions = diagnostics.subdivision_counts
strategies = diagnostics.strategies
attempts = diagnostics.corrector_attempts
residuals = diagnostics.residual_norms
```

These histories have shape `(N,)`, one value for each accepted configuration.

The metrics are evaluated from Kimech's **dimensionless scaled solve Jacobian**,

\[
\hat J = D_\Phi^{-1} J D_q,
\]

rather than from the raw dimensional Jacobian. Consequently, the diagnostics are intended to remain comparable when a mechanism is expressed in different but consistent linear units.

The reported matrix is the Jacobian of the complete driven position problem: all permanent scalar constraint rows plus the prescribed-driver rows. Therefore these quantities diagnose the conditioning and rank of the **chosen solve formulation**. They may depend on which joint coordinate is selected by the driver and should not be interpreted as a driver-independent classification of the mechanism.

The initial diagnostics are deliberately descriptive rather than prescriptive:

- `condition_numbers` reports the 2-norm condition number of the scaled Jacobian;
- `min_singular_values` reports its smallest singular value;
- `ranks` reports numerical rank using the standard floating-point SVD tolerance;
- `subdivision_counts` reports how many internal accepted continuation points were required to recover each requested sample. A value of zero means no adaptive subdivision was needed;
- `strategies` reports the path that produced each requested position sample: `"initial_guess"`, `"predictor"`, `"warm_start"`, or `"subdivision"`;
- `corrector_attempts` reports how many nonlinear position-corrector calls were made while obtaining that requested sample, including failed recovery attempts and internal subdivision solves;
- `residual_norms` reports the final infinity norm of the dimensionless scaled position residual for each accepted requested sample.

An exactly rank-deficient Jacobian can therefore appear as `condition_number = inf`, `min_singular_value = 0`, and a reduced rank. Kimech does not yet apply a universal threshold for declaring a configuration "near singular".

Diagnostics are preserved when slicing a `KinematicSolution`. Manually constructed `KinematicSolution` objects may omit diagnostics, in which case `solution.diagnostics is None`.

The strategy names describe continuation behavior rather than a numerical backend. `"predictor"` means a first-order driver-coordinate tangent prediction was accepted by the nonlinear corrector. `"warm_start"` means the previous accepted configuration was used directly; this includes cases where tangent prediction was unavailable and therefore collapsed to the previous state. `"subdivision"` means one or more hidden intermediate driver positions were needed before the requested sample could be reached.

Kimech deliberately does not expose SciPy-specific counters such as `nfev` or `njev` as part of `SolveDiagnostics`. Process diagnostics are intended to remain meaningful if the nonlinear backend changes.

A compact descriptive summary is available through:

```python
summary = solution.diagnostics.summary()

summary.sample_count
summary.worst_condition_index
summary.worst_condition_number
summary.minimum_singular_value_index
summary.minimum_singular_value
summary.minimum_rank
summary.max_subdivision_index
summary.max_subdivision_count
summary.max_corrector_attempt_index
summary.max_corrector_attempts
summary.strategy_counts
```

`SolveDiagnosticSummary` reports extrema and solve effort only. It deliberately does not define a universal singularity threshold or an `is_singular` flag.

## 12. Adaptive subdivision

Position sweeps use predictor-corrector continuation. If a requested sample cannot be solved from the predictor, Kimech retries from the previous accepted configuration. If both attempts fail and there is a previous accepted sample, Kimech may recursively bisect the input interval and solve internal intermediate configurations.

The subdivision is an internal recovery mechanism:

- user-supplied driver positions are never expanded in the returned solution;
- internal intermediate configurations are discarded after they help reach the requested target;
- subdivision depth is bounded internally;
- if recovery fails, the original requested-target `KinematicSolveError` is preserved.

Adaptive subdivision does not make unreachable targets solvable and does not cross folds where the selected driver coordinate ceases to be a valid local parameter. See `docs/study-0.4.0-singularity-diagnostics.md` for examples involving slider-crank dead-centers and four-bar rocker toggles.

## 13. Errors

Public exception hierarchy:

```text
KimechError
├── InvalidModelError
└── KinematicSolveError
```

`InvalidModelError` reports structurally invalid models or solve problems.

`KinematicSolveError` reports numerical failures at position, velocity, or acceleration level. Its message remains human-readable and backward-compatible, while `error.context` may provide a structured immutable `SolveFailureContext`:

```python
try:
    solution = solve(...)
except KinematicSolveError as error:
    context = error.context
```

When available, the context records the kinematic stage, requested driver index and position, independently checked residual norm, scaled-Jacobian condition number / minimum singular value / rank, and requested-sample recovery information such as attempted strategies and corrector-attempt count.

Unavailable quantities are represented by `None`; Kimech does not fabricate diagnostics when a reliable candidate or Jacobian cannot be evaluated. The structured context describes Kimech semantics and does not expose SciPy-specific counters.

No public singularity exception, universal condition-number threshold, or binary singularity policy is defined.

## 14. Validation

```python
report = mechanism.validate()
```

`ValidationReport` provides:

```python
report.mobility
report.errors
report.warnings
report.is_valid
```

The mobility value is the nominal count of planar generalized coordinates minus permanent scalar equations. Each general geometric constraint contributes one row, while each R/P joint contributes two. Validation does not promise complete detection of redundant constraints, special geometric degeneracies, toggles, or singularities.

## 15. Visualization

Visualization requires `[viz]` and remains Matplotlib-only.

### Static plotting

```python
fig, ax = plot(config)
fig.savefig("mechanism.svg")
```

Kimech renders a schematic rigid-body scaffold rather than physical/CAD geometry. Separate grounded revolute pivots use individual triangular supports and are never connected by a ground-body scaffold; grounded prismatic joints retain their guides. Structural joint points and geometric constraint anchors define the primary mobile-link scaffold. Mobile links with fewer than two structural points fall back to their declared body points so plate-like bodies remain visually coherent. Auxiliary points on an already-defined scaffold remain markers and receive lightweight visual connectors to that scaffold. Ground does not use this fallback.

Joint glyph sizes are scaled from effective body scaffolds rather than arbitrary remote auxiliary points. The plot bounds include the mechanism geometry; geometric constraint overlays do not expand the data limits.

### Geometric constraint overlays

```python
fig, ax = plot(config, show_constraint_overlays=False)
animation = animate(solution, show_constraint_overlays=False)
```

By default, distance constraints use thin purple dashed segments, and point-on-line constraints use teal dash-dot guide sections and open diamond markers. The representative guide follows its body, spans its anchor and the point's projection, and is clipped to the viewport; it does not imply physical slot limits. Coordinate couplings have no material connection and produce no fabricated gear or link graphics. The option hides only the overlays; it preserves body scaffolds and standard joint graphics.

Plots and animations use the link and permanent-constraint snapshots of the result. Later added links, joints and constraints do not become part of an old visualization. Body point geometry remains live, as in other geometric result queries.

### Topology plotting

```python
fig, ax = plot_topology(mechanism)
# or:
fig, ax = plot_topology(mechanism.topology())
```

`plot_topology()` renders the structural body/joint multigraph rather than physical mechanism geometry. Body-node positions are deterministic display coordinates and do not encode link dimensions, local point coordinates, or a solved configuration.

Ground and mobile bodies are visually distinct. Revolute and prismatic joints use different glyphs, and multiple joints between the same two bodies are rendered as separate curved connections so joint identity is preserved. Disconnected components are laid out separately. General constraints, including coordinate couplings, do not add mechanical graph edges.

### Animation

```python
animation = animate(solution, fps=30)
```

Optional progressive point traces can be requested explicitly:

```python
animation = animate(
    solution,
    fps=30,
    trace_points=[foot],
)
```

`trace_points` must be a collection of mechanism `Point` objects. Duplicate point objects are collapsed. A trace grows from the first configuration through the current frame and follows the stored solution order; it does not imply a physical time parameter.

One configuration corresponds to one frame. `fps` controls presentation playback speed only and is not a physical time step. Kimech does not call `plt.show()` automatically.

GIF output can be delegated to Matplotlib/Pillow:

```python
animation.save("mechanism.gif", writer="pillow")
```

## 16. Result snapshot semantics

Public `Configuration` and `KinematicSolution` constructors validate the structure, shape, finiteness, and entity compatibility of supplied state. They do not certify that manually supplied coordinates satisfy the mechanism constraints. Results returned by `solve()` contain states accepted by the solver.

For `Configuration`, optional prescribed metadata is an ordered tuple of single-sample `KinematicDriver` objects. Every configuration driver must contain exactly one sample; acceleration data require velocity data.

Result objects retain the link layout captured when constructed or solved. Solve-generated `KinematicSolution` objects retain the ordered driver tuple and the permanent-constraint snapshot for downstream analyses such as one-driver sensitivity. This keeps the mapping between entities and stored state stable even if the mechanism object is later extended. Queries require entities compatible with the retained snapshot.

## 17. Examples and tests

The examples deliberately separate geometric motion/animation from quantitative differential analysis:

```text
examples/
├── coordinate_coupling.py
├── mixed_constraints.py
├── reduced_four_bar.py
├── rotating_slot.py
├── scotch_yoke.py
├── four_bar.py
├── four_bar_analysis.py
├── serial_two_revolute.py
├── slider_crank.py
├── slider_crank_analysis.py
└── slider_crank_analysis_comparison.py
```

- `four_bar.py` and `slider_crank.py` focus on position solving and animation.
- `serial_two_revolute.py` validates multi-input 2R position, velocity, and acceleration against analytical formulas.
- `four_bar_analysis.py` plots rocker angle, angular velocity, angular acceleration, and coupler-point differential magnitudes versus prescribed crank angle.
- `slider_crank_analysis.py` plots slider displacement, velocity, and acceleration versus crank angle and demonstrates equivalent prismatic-input reconstruction.
- `slider_crank_analysis_comparison.py` compares position, velocity, and acceleration with an independent closed-form slider-crank solution.

- `reduced_four_bar.py`: ideal distance in place of a coupler body, with independent circle-intersection and differential checks.
- `scotch_yoke.py`: point-on-line and relative-angle decomposition of a prismatic joint, with analytical motion checks.
- `rotating_slot.py`: guide carried by a rotating lever, with analytical angular position, velocity, and acceleration.
- `coordinate_coupling.py`: R/R, R/P, P/R, and P/P relations, including signed ratios and explicit phase.
- `mixed_constraints.py`: two independent drivers and all four additional constraints in one mechanism.

The test suite covers model/constraint behavior, position solving, differential result state, velocity and acceleration solves, analytic second-order terms, four-bar and slider-crank acceptance, prismatically driven inverse analysis, topology and topology visualization, structured failure observability, input sensitivity, complex-mechanism regression acceptance, visualization, and package metadata.

## 18. Deliberately absent API

The `0.8.0` API supports multiple simultaneous independent R/P drivers and generalized permanent constraints for fully prescribed Multi-DOF kinematics. Undriven zero-mobility solves, contacts, unilateral inequalities, custom evaluators and redundant rectangular systems remain unsupported. Motion laws, dynamics, forces, masses/inertias, pseudo-arclength continuation, branch enumeration, renderer/backend registries, and mechanism-specific solver classes remain outside scope. `driver_sensitivity()` remains intentionally restricted to a single driver.
