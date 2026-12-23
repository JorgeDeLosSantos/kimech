# Migration from 0.7.0 to 0.8.0

Existing R/P models keep their public factories, solve call and result queries.
Version 0.8.0 broadens the permanent constraint model without requiring a
new driver API or new coordinate representation.

## Model and solve

| In 0.7.0 | In 0.8.0 |
|---|---|
| `mechanism.revolute(...)`, `mechanism.prismatic(...)` | Unchanged |
| `mechanism.joints` | Unchanged mechanical R/P view; no general constraints |
| All permanent relations were R/P joints | `mechanism.constraints` contains every permanent relation in registration order |
| Count two equations per joint | `mechanism.constraint_equation_count` counts all permanent scalar equations |
| `mechanism.mobility()` | Same method; uses generalized equation counts |
| `solve(mechanism, drivers=...)` | Unchanged; drivers still target registered R/P joints |
| Joint-only structural topology | Unchanged; not a graph of all constraint dependencies |

If your code only constructs and solves mechanisms with R/P joints, no
public solver migration is required. For code that enumerates **all**
permanent relations or computes mobility manually, use the generalized API:

```python
all_relations = mechanism.constraints
mechanical_joints = mechanism.joints
coordinates = mechanism.coordinate_count
permanent_equations = mechanism.constraint_equation_count
nominal_dof = mechanism.mobility()
assert nominal_dof == coordinates - permanent_equations
```

Factories create and register constraints. Alternatively, explicitly
construct a supported constraint and call `mechanism.add_constraint()` once.
The registered instance is returned; dependencies must belong to the same
mechanism and registration is checked by identity.

## Diagnostics

Use the new canonical names when interpreting permanent constraints:

| Previous public name | Preferred name |
|---|---|
| `solution.diagnostics.joint_ranks` | `solution.diagnostics.constraint_ranks` |
| `solution.diagnostics.summary().minimum_joint_rank` | `solution.diagnostics.summary().minimum_constraint_rank` |
| `error.context.joint_rank` | `error.context.constraint_rank` |

The old names remain compatible aliases (or, for failure context, the
legacy constructor field). The value now includes **all permanent equation
rows**, not just R/P equations. The legacy classification string
`joint_rank_loss` is retained, with this same generalized meaning.
`dependent_drivers` still describes independence of prescribed equations
given independent permanent rows. A nonconverged candidate is not evidence
of a singular accepted configuration.

Scaled rank calculations now share a threshold based on the full driven
Jacobian. Near a numerical threshold, classifications may differ from 0.7.0.
Use `constraint_rank_deficiencies`, `instantaneous_mobilities` and
`driver_ranks` to distinguish the permanent rows, linearized mobility, and
the independent contribution of driver rows. Nominal mobility is not a
guarantee of finite motion or numerical solvability.

## Visualization and snapshots

`plot()` and `animate()` retain existing R/P glyphs. Distance and
point-on-line overlays are enabled by default; if you want only the
traditional scaffold and joint graphics, set `show_constraint_overlays=False`.
General constraints may still contribute structural anchor points to the
scaffold. Coordinate coupling and relative angle do not draw fictitious
material links.

Result objects and their slices retain the solved body order and permanent
constraints. Later links or constraints are not included in plots, animations
or sensitivity of earlier results. Existing body point metadata remains live;
this is not a fully immutable copy of the mechanism.

## Limits unchanged or deliberately deferred

- Supply at least one independent registered R/P driver. A zero-mobility
  structure can be modeled and counted but is not supported by the current
  driven solve interface.
- `driver_sensitivity()` is still restricted to single-driver solutions.
- The current numerical formulation is square; redundant/overdetermined
  mechanisms are not solved generally.
- Contact, finite slot limits, physical gear geometry, collision, forces,
  inertia and custom evaluators are outside scope.
- Angles are in radians, unwrapped; when changing length units, convert
  distance values, translations, translational offsets and dimensioned coupling
  ratios consistently.

Continue with [Core concepts](concepts.md),
[Theory to API](kinematic-analysis.md), and the executable
[Examples](examples.md).
