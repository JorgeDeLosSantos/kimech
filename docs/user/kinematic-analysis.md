# From kinematic theory to Kimech

This guide connects the equations for a planar constrained mechanism with
Kimech's public API. It applies to a single independent input and to fully
prescribed Multi-DOF mechanisms in the **unreleased 0.8.0 branch**.

## Concept map

The diagram renders as Mermaid in both GitHub and the Sphinx documentation site:

```mermaid
flowchart TD
  A["Planar rigid bodies"] --> B["Generalized coordinates q"]
  C["Permanent constraints"] --> D["Geometric constraints Phi(q) = 0"]
  E["Independent prescribed coordinates u"] --> F["Driver equations h(q) - u = 0"]
  B --> G["Position solve"]
  D --> G
  F --> G
  G --> H["Scaled Jacobian J(q)"]
  H --> I["Velocities q_dot"]
  H --> K["Accelerations q_ddot"]
  G --> L["KinematicSolution"]
  I --> L
  K --> L
  L --> M["Body / point / joint queries"]
  L --> N["Diagnostics and visualization"]
```

The model is declarative: `Mechanism` defines bodies, points and constraints,
while `KinematicDriver` stores prescribed input histories. Neither is a motor
or a dynamic actuator. The solver returns state snapshots rather than modifying
the mechanism's geometry.

## Workflow

```mermaid
flowchart TD
  A["Build Mechanism, links and constraints"] --> B["Choose independent R/P driver joints"]
  B --> C["Provide aligned position histories"]
  C --> D["Provide initial_guess"]
  D --> E["solve(mechanism, drivers=..., ...)"]
  E --> F{"Position convergence?"}
  F -->|No| G["KinematicSolveError: inspect sample + recovery"]
  F -->|Yes| H["Check diagnostics.ranks and rank_issues"]
  H --> I{"All driver velocities supplied?"}
  I -->|No| J["Position-only solution"]
  I -->|Yes| K["Velocity solve"]
  K --> L{"All driver accelerations supplied?"}
  L -->|Yes| M["Acceleration solve"]
  L -->|No| N["Position + velocity solution"]
  M --> O["Position + velocity + acceleration"]
```

Each position sample is solved in the order supplied. The predictor follows the
segment between successive vectors of prescribed joint coordinates; warm start
and adaptive subdivision provide recovery. Physical `time=` is optional and
does **not** cause numerical integration or differentiation.

## Theory ↔ API

| Kinematic concept | Mathematical object | Kimech API |
|---|---|---|
| Generalized body coordinates | `q = (x₁, y₁, θ₁, …)` | `solution.coordinates` |
| Geometric constraints | `Phi_c(q) = 0` | `mechanism.revolute(...)`, `mechanism.prismatic(...)`, `mechanism.distance(...)`, `mechanism.point_on_line(...)`, `mechanism.couple(...)`, `mechanism.relative_angle(...)` |
| Independent prescribed inputs | `h(q) - u = 0` | `KinematicDriver(joint, position=...)` |
| Position solve | `[Phi_c; h - u] = 0` | `solve(mechanism, drivers=..., initial_guess=...)` |
| Velocity equations | `J(q) q_dot = [0; u_dot]` | `KinematicDriver(..., velocity=...)` and `solution.coordinate_velocities` |
| Acceleration equations | `J(q) q_ddot = [-gamma_c; u_ddot - gamma_d]` | `KinematicDriver(..., acceleration=...)` and `solution.coordinate_accelerations` |
| Point motion | `r_P, v_P, a_P` | `point_positions(P)`, `point_velocities(P)`, `point_accelerations(P)` |
| Joint motion | `u_j, u_dot_j, u_ddot_j` | `joint_coordinates(j)`, `joint_velocities(j)`, `joint_accelerations(j)` |
| Local independence | `rank(J_c)`, `rank(J)` | `solution.diagnostics.constraint_ranks`, `.ranks`, `.rank_issues` |

Kimech uses a scaled (dimensionless) Jacobian to solve and diagnose the
constraints. Numerical rank classification is local to the evaluated
configuration; equation counting alone cannot establish independence.

## Permanent equation catalog

All body angles are unwrapped radians. Let `r_A` denote the global position of point A, `theta_A` the pose angle of its body, and `e_A = R(theta_A) axis_A` a normalized local axis rotated into global coordinates. Its +90-degree perpendicular is `n_A`. Natural coordinates are `h_R = theta_B - theta_A` and `h_P = dot(e_A, r_B - r_A)`.

| Relation | Permanent residual | Rows and dimensions |
|---|---|---|
| Revolute | `r_A - r_B` | 2 length |
| Prismatic | `dot(n_A, r_B - r_A)`; `theta_B - theta_A + beta_B - beta_A` | 1 length, 1 angle |
| Distance | `dot(r_B - r_A, r_B - r_A) - d**2` | 1 length squared |
| Point on line | `dot(n_A, r_P - r_A)` | 1 length |
| Coordinate coupling | `h_B - k*h_A - c` | 1 in units of coordinate B |
| Relative angle | `theta_B - theta_A - alpha` | 1 angle |

For the prismatic relation, `beta_B - beta_A` is the principal signed angle between the two local axes, as fixed in the reference frames. For point-on-line, A is the line anchor, and P is the constrained point. A driver contributes a separate equation `h - u = 0`.

Kimech assembles analytical Jacobians and acceleration-bias terms from shared geometric primitives. A rotating line axis therefore contributes its own first and second derivatives; treating it as a constant global axis would produce incorrect velocities and accelerations. The acceleration bias is the directional second derivative of the residual with respect to the current generalized velocity, not an externally prescribed acceleration. Each row is scaled according to its physical dimension; when converting metres to millimetres, also convert length-valued offsets and mixed-dimensional coupling ratios.

## Minimal API cheat sheet

```python
from kimech import Mechanism, KinematicDriver, solve
from kimech.visualization import plot, animate

mechanism = Mechanism("my_mechanism")
# Define ground points, mobile links/points and R/P joints.

first = KinematicDriver(joint1, position=theta1, velocity=omega1,
                        acceleration=alpha1)
second = KinematicDriver(joint2, position=theta2, velocity=omega2,
                         acceleration=alpha2)

result = solve(
    mechanism,
    drivers=[first, second],   # For 1-DOF, drivers=first also works.
    initial_guess=initial_guess,
    time=time,                 # Optional physical sample times.
)
config = result[0]            # Single configuration at the first sample.
subset = result[1:]           # Sliced state/driver/diagnostic histories.

q = result.coordinates
q_dot = result.coordinate_velocities
q_ddot = result.coordinate_accelerations
point_path = result.point_positions(point_p)
point_speed = result.point_velocities(point_p)
point_accel = result.point_accelerations(point_p)
issues = result.diagnostics.rank_issues

fig, ax = plot(config)
motion = animate(result)
```

The snippet assumes that `joint1`, `joint2`, `point_p`, the input arrays,
`time`, and `initial_guess` have already been defined in the mechanism. For a
**complete, executable 2R example**, see
[`examples/serial_two_revolute.py`](../../examples/serial_two_revolute.py).

A required invariant for the current solver is

```text
mechanism.constraint_equation_count + number_of_drivers == mechanism.coordinate_count
```

For R/P-only mechanisms this reduces to two equations per joint. General constraints each contribute one equation. Exactly that many independent driver equations as the nominal mobility is necessary, but not sufficient for a regular solution. At least one driver is required.

All drivers must refer to distinct joint objects in the mechanism and share
the same number of position samples. To request generalized velocity or
acceleration, every driver must prescribe that differential order (and
acceleration requires velocity). Mixed R/P drivers are supported.

## Singularities and interpretation

- `regular`: the selected input set locally determines the state.
- `joint_rank_loss`: the permanent constraint equations are locally dependent (legacy code retained).
- `dependent_drivers`: the permanent constraints are independent, but the
  selected driver set does not determine every remaining motion.

A feasible position is still useful when the Jacobian is singular; Kimech
retains that position but rejects nonunique differential states. A failed
nonlinear correction alone does not prove a mechanism singularity.

See [Core concepts](concepts.md), [Time-aware kinematics](time-aware-kinematics.md)
and [Examples](examples.md) for more background. `driver_sensitivity()` is
currently restricted to **one** prescribed driver; it is not the same thing as
time differentiation.
