# Changelog

## 0.8.0

Kimech 0.8.0 generalizes the planar kinematic constraint model while preserving
the public 0.7.0 R/P joint factories and `solve(..., drivers=...)` interface.
The numerical solver now operates on ordered permanent scalar equations
rather than assuming all constraints are mechanical joints.

### Added

- A public `Constraint` base, with `Joint` as the mechanical-joint subset,
  explicit immutable constraint registration with
  `mechanism.add_constraint()`, and the ordered `mechanism.constraints` view.
- Four ideal permanent constraints: `DistanceConstraint`,
  `PointOnLineConstraint`, `CoordinateCouplingConstraint` (R/R, R/P, P/R and
  P/P) and `RelativeAngleConstraint`, with the `distance()`,
  `point_on_line()`, `couple()` and `relative_angle()` factories.
- `mechanism.coordinate_count` and `mechanism.constraint_equation_count`
  for nominal mobility and the square driven-system count.
- Shared geometric primitives, analytical Jacobians and acceleration biases,
  dimension-aware equation scaling, and unified assembly across position,
  differential kinematics, continuation and sensitivity.
- Canonical permanent-rank diagnostics: `constraint_ranks`,
  `minimum_constraint_rank` and `constraint_rank`, plus nominal and
  instantaneous mobility, permanent rank deficiencies and incremental driver
  ranks.
- Optional distance and point-on-line overlays for static plots and animations,
  enabled by default via `show_constraint_overlays`.
- Executable reduced four-bar, Scotch yoke, rotating-slot, coordinate coupling
  and mixed Multi-DOF examples, analytical acceptance tests, migration guide
  and an updated theory-to-API equation catalog.

### Changed

- Nominal mobility and structural validation account for all permanent scalar
  equations. The joint topology graph remains a mechanical R/P multigraph;
  generalized constraint dependencies are considered separately for validation.
- Numerical rank thresholds are consistent with the full scaled Jacobian.
  Near a rank threshold, classifications may differ from 0.7.0.
- Result snapshots retain the permanent constraints and mobile body layout.
  Sensitivity, slicing, static plots and animations use these snapshots rather
  than later-added constraints or bodies. Existing body point metadata is
  still live.
- Generalized geometric anchors participate in schematic link scaffolds.
  Distance and point-on-line overlays do not enlarge the viewport or represent
  material links or finite slot limits.

### Compatibility and limits

- Existing mechanical `mechanism.joints` and R/P driver/result APIs are
  preserved. General constraints are not joints or additional driver
  coordinates.
- The legacy rank names `joint_ranks`, `minimum_joint_rank` and
  `joint_rank` remain available, but now include all permanent constraint
  rows. The legacy issue string `joint_rank_loss` retains the generalized
  meaning. See the [migration guide](docs/user/migration-0.8.0.md).
- Generalized models still require a square system with at least one
  independent R/P driver. Driver sensitivity remains single-input only.
  Undriven zero-mobility solving, redundant/rectangular systems, contact,
  dynamics and custom evaluators are outside this release. Coordinate
  coupling does not simulate physical transmission geometry.

## 0.7.0

Kimech `0.7.0` introduces fully prescribed Multi-DOF kinematics for planar
revolute/prismatic mechanisms. This release intentionally breaks parts of the
pre-1.0 public API; users of `0.6.x` must update solver calls and result
metadata access.

### Added

- multiple independent `KinematicDriver` inputs to a single mechanism, with
  index-aligned position, velocity and acceleration histories;
- a unified scaled position/velocity/acceleration solver for 1-DOF and
  Multi-DOF mechanisms, including multidimensional predictor continuation,
  warm-start recovery and adaptive subdivision;
- per-sample geometric and full-Jacobian rank diagnostics:
  `SolveDiagnostics.joint_ranks`, `rank_issues`, and corresponding summary
  statistics to distinguish joint rank loss from dependent drivers;
- analytic acceptance tests for a serial 2R chain, mixed R–P mechanism and
  closed-loop five-bar, plus cross-scale and near-singularity regressions;
- discrete ground-revolute support glyphs in plotting and animation, without
  gray connecting ground-scaffold bars, while preserving prismatic guides;
- an executable two-driver 2R example and theory-to-API documentation with
  Mermaid diagrams in the Sphinx site and GitHub.

### Changed — breaking API

- `solve(mechanism, driver=...)` is now
  `solve(mechanism, drivers=...)`. Pass either one
  `KinematicDriver` or a sequence of distinct drivers.
- `KinematicSolution.driver` and `Configuration.driver` are now
  `.drivers` tuples, including for 1-DOF mechanisms.
- `SolveFailureContext.driver_index` is now `.sample_index` (the
  history sample index), and `.driver_position` is now
  `.driver_positions` (the prescribed input vector in driver order).
- incomplete differential inputs across multiple drivers are rejected;
  all drivers must supply velocity for velocity states, and velocity plus
  acceleration for acceleration states.
- numerical failures separate position nonconvergence from Jacobian rank loss;
  feasible singular positions can be retained, but ambiguous differential
  states are not returned.

### Design limits

- one prescribed natural coordinate per revolute/prismatic joint; no generic
  point-pose drivers or automatic selection of independent drivers;
- sample histories are aligned by index, not interpolated or differentiated;
  `time=` remains optional external metadata;
- the system must have a square constraint formulation and sufficient local
  rank for unique differential kinematics;
- driver-coordinate sensitivity remains intentionally limited to one driver;
- no pseudo-arclength continuation, global branch enumeration, dynamics, new
  joint families, or motion-law abstraction.

## 0.6.1

Kimech `0.6.1` is a packaging and distribution release. It does not change solver behavior or the public kinematics API introduced in `0.6.0`.

### Added

- PyPI-oriented project metadata, keywords, and classifiers;
- automated distribution validation with `twine check`;
- a dedicated GitHub Actions workflow for PyPI Trusted Publishing using OIDC.

### Changed

- installation documentation now uses `pip install kimech` and `pip install "kimech[viz]"`;
- package metadata now identifies the first PyPI release as `0.6.1`.

## 0.6.0

Kimech `0.6.0` makes prescribed kinematic motion a first-class concept while preserving the existing one-DOF planar R/P solver.

### Added

- public `KinematicDriver` for prescribing one revolute or prismatic natural coordinate;
- driver position histories with optional physical velocity and acceleration data;
- optional physical sample times through `solve(..., time=...)`;
- `solution.time` and per-configuration `config.time`;
- driver snapshots retained by `KinematicSolution` and indexed `Configuration` objects;
- driver-coordinate sensitivity through `driver_sensitivity(solution)` and `DriverSensitivity`;
- time-aware four-bar acceptance coverage using a constant-speed crank over more than one revolution.

### Changed

- `solve()` now accepts `driver=KinematicDriver(...)` instead of separate `input_joint`, `input_position`, `input_velocity`, and `input_acceleration` arguments;
- result metadata is now exposed through `solution.driver` / `config.driver` instead of `input_*` properties;
- `input_sensitivity()` / `InputSensitivity` were renamed to `driver_sensitivity()` / `DriverSensitivity`;
- `SolveFailureContext.input_index` / `input_position` were renamed to `driver_index` / `driver_position`;
- continuation, differential solves, numerical scaling, sensitivity, and failure metadata now use driver-oriented internal terminology;
- optional `time` associates physical instants with requested samples but does not change continuation, trigger integration, or numerically differentiate driver data;
- documentation and examples now use the Driver-first API.

### Design limits

- `0.6.0` remains one-DOF and accepts exactly one `KinematicDriver`;
- the Driver targets only the natural coordinate of one revolute or prismatic joint;
- `time` is global solve metadata and is not part of the Driver;
- no motion-law abstraction is included;
- no numerical differentiation or automatic consistency check is performed between time, position, velocity, and acceleration histories;
- multiple drivers, general multi-DOF solving, generic point/orientation drivers, pseudo-arclength continuation, branch enumeration, automatic branch-independent initial guesses, new joint families, and dynamics remain deferred.

## 0.5.0

Kimech `0.5.0` consolidates the existing one-DOF planar R/P kinematics core around introspection, solve observability, and analysis.

### Added

- public structural topology snapshots through `Mechanism.topology()` and `MechanismTopology`;
- topology queries for incident joints, adjacent bodies, joints between bodies, connected components, connectivity, degree, and cycle rank;
- schematic topology visualization through `kimech.visualization.plot_topology()`;
- structured numerical failure metadata through `SolveFailureContext` attached optionally to `KinematicSolveError.context`;
- compact solve-history summaries through `SolveDiagnostics.summary()` and `SolveDiagnosticSummary`;
- explicit input-coordinate sensitivity analysis through `input_sensitivity(solution)` and `InputSensitivity`;
- `dq/du`, body-pose, point-position, and natural joint-coordinate sensitivity queries;
- permanent complex-mechanism acceptance coverage for Archimedes trammel, Whitworth quick-return, and Watt II six-bar;
- forward/reverse branch-consistency regression for the Watt II six-bar;
- design/study documents for topology, sensitivity, and regression acceptance.

### Changed

- `KinematicSolution` now retains the joint snapshot associated with the solved mechanism state so later mechanism extensions do not alter downstream sensitivity semantics;
- solve failures at position, velocity, acceleration, and input-tangent stages expose structured context when meaningful while preserving human-readable error messages;
- requested-sample continuation failures report attempted recovery strategies and corrector-attempt counts;
- result diagnostics can be summarized without exposing SciPy-specific counters;
- documentation now distinguishes physical configuration, structural topology, driven-solve diagnostics, and input-coordinate sensitivity explicitly.

### Design limits

- topology visualization is structural/schematic and does not imply physical geometry;
- input sensitivity is computed explicitly after a successful solve and is not a time derivative;
- no universal singularity threshold, binary `is_singular` flag, or dedicated singularity exception is introduced;
- no public Driver abstraction, multiple simultaneous prescribed inputs, general multi-DOF solving, motion-law abstraction, pseudo-arclength continuation, global branch enumeration, or dynamics are included;
- automatic branch-independent initial-guess generation remains deferred;
- Klann and Theo Jansen remain reproducible release-level studies rather than per-commit acceptance tests.


## 0.4.0

Kimech `0.4.0` strengthens continuation robustness and adds structured numerical diagnostics without changing the public `solve()` signature.

### Added

- first-order predictor-corrector continuation using the local input tangent `dq/du`;
- warm-start retry when a predicted nonlinear correction fails;
- bounded adaptive subdivision for recoverable large requested input steps;
- public `SolveDiagnostics` attached to solve-generated `KinematicSolution` objects;
- scaled-Jacobian condition numbers, minimum singular values, and numerical ranks;
- per-sample subdivision counts, accepted solve strategies, nonlinear corrector-attempt counts, and final scaled residual norms;
- singularity/toggle study documenting driver-dependent driven-solve singularities;
- branch-continuity study over Archimedes trammel, Whitworth, Watt II, Klann, and Theo Jansen mechanisms;
- end-to-end acceptance coverage for forward/reverse branch consistency and driver-dependent dead-center diagnostics;
- `docs/design-0.4.0.md` as the solver-robustness design baseline.

### Changed

- position sweeps now prefer tangent prediction before the nonlinear corrector while preserving warm-start behavior as a fallback;
- failed requested steps may be recovered internally through hidden midpoint solves without changing the returned requested-sample history;
- solve diagnostics are computed from the dimensionless scaled driven Jacobian rather than the raw dimensional Jacobian;
- exact rank loss, conditioning, and minimum singular value are treated as descriptive properties of the selected driven formulation rather than as a universal physical-singularity classification;
- diagnostics are preserved when slicing a `KinematicSolution`.

### Design limits

- adaptive subdivision does not make unreachable targets solvable and cannot cross folds where the selected input coordinate ceases to parameterize the branch;
- no universal near-singularity threshold or public `is_singular` flag is defined;
- no global assembly-mode identifier or automatic branch enumeration is introduced;
- pseudo-arclength continuation remains deferred;
- SciPy-specific counters such as `nfev` and `njev` are not part of the public diagnostics API;
- multiple prescribed inputs, automatic initial-guess generation, dynamics, forces, masses, and inertias remain out of scope.


## 0.3.0

Kimech `0.3.0` consolidates numerical robustness and simplifies the public solve API.

### Changed

- `solve()` now uses `input_joint` and `input_position` instead of `input` and `values`;
- `solve()` always returns `KinematicSolution`, including scalar prescribed positions;
- scalar prescribed positions produce a one-sample solution and `solution[0]` returns the corresponding `Configuration`;
- `Configuration.input_value` was renamed to `Configuration.input_position`;
- `KinematicSolution.input_values` was renamed to `KinematicSolution.input_positions`;
- position, velocity, and acceleration solves use internal dimensionless numerical scaling and scale-independent residual validation;
- point queries are named consistently as `point_position(s)`, `point_velocity/velocities`, and `point_acceleration/accelerations`;
- `KinematicSolution` supports slicing to another `KinematicSolution` and explicit iteration over `Configuration` objects;
- result containers remain externally immutable and may be empty when constructed manually;
- prescribed-input metadata on `Configuration` requires an associated `input_joint`;
- visualization uses explicit body render scaffolds with fallback support for plate-like links and lightweight connectors for auxiliary points;
- joint glyph scaling is derived from body scaffolds rather than arbitrary remote auxiliary points;
- `animate()` supports opt-in progressive point traces through `trace_points=[...]`.

These are intentional breaking changes. No compatibility aliases are provided because Kimech has not yet established an external user base or PyPI release workflow.

### Still out of scope

- multiple prescribed inputs or a public Driver abstraction;
- automatic initial-guess generation or branch discovery;
- formal singularity diagnostics;
- dynamics, forces, torques, masses, or inertias.


## 0.2.0

Kimech `0.2.0` extends the initial position-kinematics MVP with differential kinematics for the same one-DOF planar rigid-body mechanisms with revolute and prismatic joints.

### Added

- prescribed input velocity and acceleration through `solve()`;
- generalized coordinate velocity and acceleration state;
- body velocity and acceleration queries;
- point velocity and acceleration queries;
- joint velocity and acceleration queries;
- velocity and acceleration histories in `KinematicSolution`;
- analytic differential kinematics using the existing constraint Jacobian;
- independent residual verification for velocity and acceleration linear solves;
- acceptance coverage for four-bar and slider-crank mechanisms, including prismatically driven inverse kinematics.

### Changed

- `Configuration.pose()` was renamed to `Configuration.body_pose()`;
- `KinematicSolution.link_poses()` was renamed to `KinematicSolution.body_poses()`;
- result objects can now retain optional `q_dot` / `q_ddot` state and prescribed differential input metadata.

The two method renames are intentional breaking changes. No compatibility aliases are provided because Kimech is still pre-`1.0`.

### Still out of scope

- multiple prescribed inputs;
- formal singularity diagnostics;
- adaptive continuation or automatic branch discovery;
- dynamics, forces, torques, masses, or inertias;
- explicit time arrays or motion-law objects;
- additional visualization backends.

## 0.1.0

Initial position-kinematics MVP for one-DOF planar rigid-body mechanisms with revolute and prismatic joints, including warm-start continuation, result queries, plotting, and animation.
