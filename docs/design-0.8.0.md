# Kimech 0.8.0 — Generalized kinematic constraints

Status: design agreed on 2026-12-21; implementation not started.
Baseline: [0.7.0 / PR #48](https://github.com/JorgeDeLosSantos/kimech/commit/9a88101dbd5656f4f4d77e635af1c4291cb2d412), reported CI: 311 tests on Python 3.11 and 3.12, package/docs builds and isolated wheel smoke test. These results are the historical baseline, not a new test run.

## Purpose and scope

Generalize the permanent kinematic constraint model and numerical infrastructure without turning Kimech into a general multibody or nonlinear equation solver. Retain planar rigid bodies, ideal bilateral holonomic equalities, prescribed sampled R/P coordinates, and the existing regular square-system analysis. A constraint is a domain relation, not necessarily one scalar equation.

0.7 generalized motion; 0.8 generalizes constraints; 0.9 can build ideal transmissions and higher-level analysis on these primitives; 0.10 can explore parameterized design. Dynamics remains outside this release.

### Agreed decisions

| ID | Decision |
|---|---|
| A01 | Constraint is the public semantic abstraction for a permanent kinematic equality relation. |
| A02 | Joint derives from Constraint and represents an ideal mechanical connection. |
| A03 | RevoluteJoint and PrismaticJoint derive from Joint. |
| A04 | KinematicDriver remains separate: it prescribes a coordinate for a particular analysis. |
| A05 | Mechanism has a single canonical permanent constraint registry. |
| A06 | mechanism.joints is a filtered tuple snapshot of mechanism.constraints, with the same instances and registration order. |
| A07 | Convenience factories and explicit construction + add_constraint share one registration path. |
| A08 | Concrete constraints are immutable; registration uses identity, not equality or names. |
| A09 | No public removal, replacement, or mutation of constraints in 0.8. |
| A10 | Permanent constraints are holonomic equalities; drivers supply prescribed values. |
| A11 | Separate domain objects from numerical evaluators. |
| A12 | Evaluators provide value, Jacobian and acceleration bias. |
| A13 | Share differentiated geometric primitives in an evaluation context. |
| A14 | Local body blocks internally; evaluator Jacobian output is dense initially. |
| A15 | Numerical scaling is performed outside evaluators, according to equation dimensions. |
| A16 | Prepare a private mathematical problem once per analysis. |
| A17 | Centralized deterministic row assembly: permanent constraints first, supplied drivers second. |
| A18 | Drivers and couplings share natural joint-coordinate evaluation. |
| A19 | mechanism.mobility retains its nominal count meaning. |
| A20 | Count scalar equations, not a fixed number per joint. |
| A21 | Instantaneous mobility is the nullity of the permanent constraint Jacobian at a feasible configuration. |
| A22 | Regular analysis remains square and determined by independent prescribed coordinates. |
| A23 | Differentiate permanent rank loss from local driver dependence. |
| A24 | Generalize joint-rank terminology to constraint rank with documented migration. |
| A25 | Joint-graph connectivity alone is no longer a validity criterion. |
| A26 | No automatic resolution of redundant, incompatible, or rectangular systems. |
| A27 | MechanismTopology remains the mechanical joint multigraph. |
| A28 | Additional constraints use visually distinct overlays, not body geometry. |
| A29 | Points participating in geometric constraints may contribute to automatic hub-and-spokes geometry. |
| A30 | Coordinate couplings do not create fictitious physical geometry. |
| A31 | Visualize constraints from the solved model snapshot, not the live registry. |
| A32 | Results and downstream analyses retain the structural information of the solved problem. |

## Public domain contract

```text
Constraint
  Joint
    RevoluteJoint
    PrismaticJoint
  DistanceConstraint
  PointOnLineConstraint
  CoordinateCouplingConstraint
  RelativeAngleConstraint (secondary)
KinematicDriver (separate)
```

Keep base classes lightweight and semantic; no public numerical evaluator, rendering method, equation-count requirement, or plugin protocol. Supported concrete classes have optional names, normalized intrinsic parameters, immutable stored geometry (defensive copying/tuple normalization of vectors). Joint exposes ordered bodies for topology, independent of its particular point representation. Preserve existing R/P constructor signatures, attributes, name behavior and value equality where possible. Names are not unique identifiers.

Construction has no registration side effects. Registration accepts officially supported concrete types (not arbitrary subclasses), validates exact ownership and effective registration of bodies and points, and for couplings validates registered referenced joints. Reject registering the same instance twice; distinct structurally equal objects can be represented, subject to model validation. A failure must not mutate the registry. Return the registered instance. Do not silently introduce a second joint registry or an add_joint alias. Model is append-only for this feature; edits during analysis are unsupported.

Illustrative public API (signature details confirmed during implementation):
```python
from kimech import (
    Constraint, Joint, RevoluteJoint, PrismaticJoint,
    DistanceConstraint, PointOnLineConstraint, CoordinateCouplingConstraint,
    RelativeAngleConstraint,
)

mechanism.constraints
mechanism.joints
mechanism.coordinate_count
mechanism.constraint_equation_count
mechanism.mobility
mechanism.add_constraint(constraint)
mechanism.distance(point_a, point_b, distance=150.0, name="AB")
mechanism.point_on_line(point, line_point, axis=(1, 0), name="slot")
mechanism.couple(joint_a, joint_b, ratio=-2.0, offset=0.0, name="transmission")
# Secondary features included in D10:
mechanism.relative_angle(body_a, body_b, angle=0.0)
```

Keep mechanism.revolute, mechanism.prismatic and the 0.7 drivers-only solve API, synchronized histories, time metadata, output shapes and existing 1-DOF convenience. Drivers still target natural R/P coordinates, identified by registered joint identity. No general public Coordinate API.

## Mathematical representation and evaluator contract

Let q contain (x, y, theta) per mobile body. Ground is fixed. With permanent equations Phi_c and prescribed joint coordinates h, assemble

```text
Phi(q, u) = [Phi_c(q); h(q) - u]
J = dPhi/dq = [J_c; J_h]
J q_dot = [0; u_dot]
J q_ddot = [0; u_ddot] - gamma
gamma_i = D_q(J_i(q) q_dot)[q_dot]
```

The evaluator kernel is a function f(q), with methods conceptually value(context), jacobian(context), acceleration_bias(context). Return physical, unscaled arrays of shape (m,), (m, n_q), and (m,) respectively. The bias is the directional Hessian contraction, not the acceleration right-hand side; it never takes q_ddot. It is defined off the constraint manifold as well as on it. Drivers subtract prescribed targets in assembly; permanent functions include constant parameters and have target zero. No full Hessian or explicit time-dependent permanent constraint in scope.

A single internal descriptor of equation dimensions determines m and scaling; no independently maintained counts. R contributes two length equations, P contributes length and angle, distance contributes length squared, point-on-line length, coupling the dimension of its second coordinate, relative angle angle. Driver rows use their coordinate dimension. Angular units are radians, distinguished semantically from other dimensionless values.

The prepared problem snapshots body ordering, constraints, drivers, geometry layout, row slices, evaluators and scaling. Choose supported evaluators by explicit internal dispatch, not public registry or a symbolic graph. Prepare once per solve; no persistent compilation/cache API. Each evaluation supplies current q and, when needed, q_dot, with any cache local to that evaluation. Solver algorithms consume assembled arrays and right-hand sides, not concrete constraint types; sensitivity must use the same contract and solved snapshot. Preserve singular-but-feasible position acceptance and require a unique regular solution for differential quantities; do not introduce pseudoinverse fallback.

### Geometry context

Share global point positions, global unit directions from local vectors, body orientations, body-local derivative contributions, velocities and acceleration biases. For r = x + R(theta) p, the local derivative block is [I, R(theta) E p], and the quadratic bias is -omega^2 R(theta) p, where E rotates a vector by +90 degrees. For direction e = R(theta) a, the derivative block is [0, E e], and the bias is -omega^2 e. Orientation has angular derivative one and zero bias; ground has no columns and zero velocity/bias. Accumulate multiple contributions to the same body rather than overwrite. Evaluators compose primitives analytically; no automatic differentiation or generic second-order jet.

A future symbolic or automatic differentiation backend could generate the same numeric outputs without mirroring the geometry-context internals. This is an architectural boundary, not a promise that conversion will be trivial.

### Scaling

Preserve the scaled numerical approach. Choose a characteristic length L using relevant model geometry and prescription data, including new distance targets and translational coupling data as applicable; ensure a finite positive fallback. Coordinate scales per body are (L, L, 1). Row scales are L for length, L^2 for quadratic length, and 1 for angular/dimensionless equations. Use consistent scales for residual, Jacobian, right-hand sides and rank diagnostics, fixed for the analysis rather than recomputing per iterate.

```text
Phi_hat = D_phi^-1 Phi
J_hat = D_phi^-1 J D_q
```

Scaling dimensions do not guarantee good conditioning. Test physical equivalence under m/mm conversion, including dimensioned coupling ratios and offsets, and consider disparate length scales in regression tests.

## New constraints

### DistanceConstraint (required)

Two points on distinct bodies, including ground; finite strictly positive target d. No implicit link or joint; point-on-circle is already covered. Zero distance is singular in this scalar formulation; use two coincidence equations instead (e.g. revolute).

D06 implements this equality with `DistanceConstraint` and `mechanism.distance()`. The target distance participates in characteristic-length inference in addition to its endpoint geometry. The reduced four-bar regression compares crank/rocker motion and sensitivity against the explicit coupler model in meters and millimeters; no solver, differential, continuation or result-container algorithm changes are needed. Overlay rendering remains D09.

```text
s = r_B - r_A
Phi = s^T s - d^2
J = 2 s^T (J_B - J_A)
gamma = 2 s_dot^T s_dot + 2 s^T (gamma_B - gamma_A)
```

### PointOnLineConstraint (required)

A point P on one body and an anchor A on a different body define the relation; axis is a finite nonzero local vector on A's body, normalized. Ground or movable guide allowed. The line is infinite, not a finite slot or contact; no orientation constraint on P's body.

```text
e = R_A axis; n = E e; s = r_P - r_A
Phi = n^T s
J = n^T (J_P - J_A) + s^T J_n
gamma = n^T (gamma_P - gamma_A) + 2 n_dot^T s_dot + gamma_n^T s
```

D07 implements the relation with `PointOnLineConstraint` and `mechanism.point_on_line()`. The evaluator reuses the signed projection primitive already used for prismatic joints, with the local normal on the guide body. Finite-difference tests include both ground roles and a rotating guide; analytical Scotch-yoke and rotating-slot regressions cover position, velocity, acceleration and sensitivity in meters and millimeters. No solver or continuation algorithm changes are needed; dedicated visualization remains D09.

### CoordinateCouplingConstraint (required)

Two distinct registered joints, A and B, with natural relative coordinates h_A and h_B as defined by drivers. Finite nonzero signed ratio k and finite offset c (default zero, never inferred from initial configuration). All four R/R, R/P, P/R, P/P combinations use the same evaluator.

```text
h_B = k h_A + c
Phi = h_B - k h_A - c
J = J_B - k J_A
gamma = gamma_B - k gamma_A
```

Rotations are continuous, not wrapped modulo 2*pi. k has units B/A; c has units B. In R/R, k=-Z_A/Z_B for an ideal external pair with suitable relative coordinates; in R/P, k can be a signed pitch radius (length/rad). This is an ideal kinematic relation, not a check of tooth geometry, center distance, contact or physical transmission feasibility. Reuse prismatic derivatives including rotating axes.

D08 implements the four combinations using the same coordinate evaluators as drivers and a linear combination of their values, Jacobians and acceleration biases. Reference metadata contains both joint identities and their unique body dependencies. The row dimension follows coordinate B. Characteristic-length inference includes a translational offset and the length scale implied by a mixed-dimensional ratio (absolute R/P ratio or reciprocal absolute P/R ratio), including geometry-free mechanisms. Numerical regressions cover positive and negative ratios, explicit phase, multiple turns, reverse driving, moving/shared body derivatives, sensitivity and equivalent m/mm models. Solver algorithms remain unchanged.

### RelativeAngleConstraint (secondary, implemented)

Two distinct bodies, possibly ground, and a finite prescribed relative orientation alpha (radians), without modulo wrapping. Phi = theta_B - theta_A - alpha, constant angular Jacobian, zero bias. Can combine with point-on-line to reproduce a suitable prism constraint mathematically, but does not create a Joint or a direct driver coordinate.

D10 reuses the relative-rotation evaluator with an explicit angular target. It registers two body dependencies and no points or joint dependencies. Direct and numerical tests verify the scalar equation, angular Jacobian and zero bias, unwrapped angles, and equivalence of point-on-line plus relative angle to the permanent prismatic equations, including full position, velocity, acceleration and sensitivity solutions in meters and millimeters.

## Validation, mobility and diagnostics

Nominal mobility is n_q - m_c; n_q=3 times the number of mobile links and m_c is the sum of permanent scalar rows. At a feasible configuration, instantaneous mobility is n_q-rank(J_c); it is the nullity of the linearized system, not proof of finite motion at a singularity.

For regular supported analyses n_d = n_q - m_c and rank([J_c; J_h]) = n_q. Distinguish permanent row deficiency m_c-rank(J_c) from incremental driver rank rank(J)-rank(J_c). A rank deficiency at one configuration is not proof of persistent redundancy or incompatibility. Nonconvergence is not proof of infeasibility. A singular position may satisfy the scaled residual; differential solutions require full rank under the current solver policy. Use consistent scaled rank tolerances and preserve diagnostic meanings; D05b retains legacy rank issue strings (`joint_rank_loss` now denotes any permanent row-rank deficiency) and read compatibility aliases `joint_ranks`, `minimum_joint_rank` and `joint_rank`; new names are `constraint_ranks`, `minimum_constraint_rank` and `constraint_rank`. Diagnostics record the solved coordinate and permanent scalar row counts. Derived properties are `nominal_mobility`, `instantaneous_mobilities`, `constraint_rank_deficiencies` and `driver_ranks`. Both numerical ranks use the same absolute threshold derived from the full scaled Jacobian; near-threshold classifications may change from 0.7. Nonconverged candidates may expose numerical ranks, but their rank issue remains unset and their failure kind is nonconvergence. Negative nominal mobility gives an explicit unsupported-system error rather than a negative required driver count.

Separate intrinsic/registration validation, structural model validation, driver/request preparation and numerical validation. Negative nominal mobility or rectangular systems can describe mechanically meaningful redundant models, but are outside this solver's supported class. A zero-mobility undriven solve is secondary, not guaranteed. A disconnected joint graph alone must not reject an otherwise valid generalized model. Consider dependencies from all constraints in structural checks; connectivity is not a proof of grounding, rank or feasibility. Keep exact joint-graph semantics; no public factor graph.

D05a uses the evaluator's scalar dimensions for nominal mobility and private explicit reference metadata (bodies, points, referenced joints) for identity validation, dependency connectivity and structural-point scaling. The dependency graph connects bodies participating in a relation only for structural reachability; it does not assert grounding, rank, or finite mobility. MechanismTopology remains a joint-only multigraph. Registration still accepts only R/P until concrete additional constraint types are implemented; no public metadata or evaluator extension protocol is introduced.

## Visualization and result consistency

Keep 0.7 R/P visuals and independent ground supports. Render distance as a thin discontinuous segment, not a bar or two joints; render point-on-line as a distinct thin/discontinuous guide transformed with its body and a point marker, not a prismatic slider. Clip or choose a finite representative guide length without implying physical bounds or changing view limits unintentionally. Points used as geometric anchors can participate in automatic hub-and-spokes; explicit user geometry takes priority. Do not draw fictitious gears or material connections for coupling; optional annotations may identify the relation. A provisional show_constraint_overlays option controls extra overlays, not the existing joint graphics. No domain draw methods. Static plots and animations should share representation semantics.

Snapshot permanent constraints and the body ordering in results, including slicing. Downstream queries, sensitivity and visualization must not accidentally assemble/read new constraints from a subsequently extended mechanism. Preserve existing snapshot semantics; do not promise deep immutable copies of all live model metadata.

In D04c, Configuration, KinematicSolution (including slices) and DriverSensitivity retain the ordered permanent constraint tuple privately. Sensitivity prepares its own problem once from that tuple, body order and the result's driver histories, using the same dimensional scaling and tangent solver as solve(). As in 0.7, scaling for a sliced history is inferred from that history. An explicit geometric query of a registered joint on snapshotted bodies remains permitted even if the joint was added later; this does not make that joint part of the solved equations or the sensitivity snapshot. Visualization of the solved constraints consumes this tuple in D09.

D09 implements shared overlays for static plots and animation, enabled by default and controlled by `show_constraint_overlays`. Distance uses a thin dashed segment; point-on-line uses a dash-dot guide with a diamond marker, drawn on the guide's rotating local axis with a representative finite extent, clipped without expanding data limits. Constraint anchors participate in body scaffolds and remain visible as ordinary points where they are not joints. Coordinate coupling is intentionally not represented by a material link or gear; optional annotations remain deferred. The joint topology graph is unchanged. Rendering now uses the result's private link and constraint snapshots rather than the live mechanism's link/joint registries; existing body point geometry remains live. Regression coverage includes preserved R/P glyphs and viewport, moving guide updates, result snapshots/slices, and SVG/GIF export.

## Release scope

| ID | Required feature |
|---|---|
| F01 | Constraint / Joint abstraction |
| F02 | Unified registration |
| F03 | Generalized evaluators and assembly |
| F04 | R/P and driver migration |
| F05 | Distance and point-on-line |
| F06 | Coordinate coupling, all R/P combinations |
| F07 | Generalized mobility, validation and diagnostics |
| F08 | Results and basic visualization integration |

Secondary scope disposition (D10):
- S01 implemented: relative angle, one scalar angular row using existing rotation evaluation.
- S02 implemented in D09: show/hide geometric constraint overlays.
- S03 implemented: read-only `coordinate_count` and `constraint_equation_count` expose the inputs of nominal mobility. Counting remains based on evaluator dimensions; no new summary container or graph API.
- S04 deferred: driver normalization currently requires at least one driver; position/differential histories and KinematicSolution construction assume an existing driver history. An undriven equilibrium/configuration API would require an explicit result/sample contract, not a special-case silent driver. Zero nominal mobility remains a valid structural count but is not supported by the current solve API.
- S05 deferred: coordinate-coupling annotations are optional and require choices about labels, layout and overlapping constraints; the 0.8.0 visualization intentionally does not draw fictitious transmission geometry.

No further secondary features before D11 acceptance.

Infrastructure improvements (not claims of newly reproduced 0.7 bugs): M01 eliminate fixed 2*len(joints) row counts; M02 exact ownership/identity validation; M03 dimension-aware scaling; M04 dependency-aware connectivity; M05 rank diagnostics; M06 solution constraint snapshots; M07 sensitivity on generalized assembly; M08 accurate errors; M09 m/mm consistency.

Out of scope: contact, unilateral constraints, joint limits/collisions, dynamics, physical transmission geometry, arbitrary nonlinear couplings, custom user evaluators/coordinates, symbolic IR or AD, redundant/rectangular system solving, sparse matrices/solvers, design parameterization, public dependency graphs, full visualization redesign.

## Incremental implementation plan

Use release/0.8.0 as integration branch from 0.7.0 and small feature/docs/test branches targeting it. Verify CI and local tests as appropriate before integration. Keep main stable until release. Each block should have tests and an independently reviewable PR.

| Block | Work | Closure criterion |
|---|---|---|
| D00 | Formalize design, scope, baseline and Vault plan | Documents reviewed and integrated |
| D01 | Domain hierarchy and registration | R/P public compatibility; direct construction/registration and ownership tests |
| D02 | Shared geometric primitives | Values, Jacobians and biases verified for ground, mobile bodies and rotated local frames |
| D03 | Evaluators and deterministic assembly | R/P/driver numeric equivalence to 0.7 in value, J and bias |
| D04 | Prepared problem; scaling; position, differential, continuation and results/sensitivity migration | Existing numerical tests equivalent; snapshots and slices consistent |
| D05 | Mobility, validation, rank/error diagnostics and migration policy | Generalized row counts and semantics; no regressions in R/P |
| D06 | Distance constraint | Reduced four-bar equivalent to conventional four-bar in position, velocity, acceleration |
| D07 | Point-on-line | Scotch yoke analytic reference plus moving/rotating guide |
| D08 | Coordinate coupling | R/R and R/P acceptance plus P/R and P/P tests, sign/phase/multiple turns and scale |
| D09 | Visualization/topology | Distances, guides, geometry anchors, old solutions and R/P visuals preserved |
| D10 | Secondary improvements | Implement only low-cost items with tests; explicitly defer expensive items |
| D11 | Integral numerical and visual acceptance | Mixed constraints/Multi-DOF, singularities, continuation, sensitivity and unit regressions |
| D12 | Documentation and examples | API reference, mathematical explanations, migration notes, reproducible examples and Colab checks |
| D13 | Release preparation and publication | CI, builds, isolated package smoke test, version metadata, changelog, GitHub release/PyPI and Vault update |

Milestone 1 (D05): generalized core with 0.7 functionality intact; milestone 2 (D08): new constraints operational without changes to solver algorithms; milestone 3 (D11): feature freeze after acceptance; D12–D13: documentation/release.

## Acceptance strategy

- Baseline: four-bar, slider-crank, open 2R, five-bar/multiple drivers, continuation, sensitivity, rank and visualization regressions.
- New models: reduced four-bar, Scotch yoke, rotating-slot quick-return, ideal gears, rack-and-pinion, coupled translations, and a mixed general-constraint multi-DOF mechanism. If relative angle is included, verify its combination with point-on-line against appropriate prismatic equations (without assuming a new driver type).
- Evaluator unit tests: independent analytic/reference values, centered finite differences of J and directional difference of J(q) q_dot for gamma, at compatible and off-manifold configurations, including ground and multiple contributions to the same body. Use scale-aware perturbations/tolerances.
- Registration failure is atomic; foreign/unregistered references, duplicate identity, invalid scalar values and axes rejected.
- Redundant and contradictory equations, incomplete/extra drivers, local driver dependence, feasible singular positions and nonconvergence have distinct, justified diagnostics. A disconnected joint graph may be valid with general constraints.
- Scaling: equivalent physical geometries in m/mm, converting lengths, input histories, translational offsets and dimensioned ratios consistently. Compare positions, derivatives and diagnostic behavior.
- Solution snapshots/slicing plus sensitivity and visualization after append-only model changes; static plots and animation in the old and generalized examples.
- Preserve existing features and public contracts unless migration explicitly documented; review failures, not merely total test count.

Release gate: F01–F08 operational and documented; all three required new classes tested; no known regression in 0.7 analysis; CI, documentation and distribution builds satisfactory. Secondary items do not block release. Avoid implementation effort that does not support these requirements.


### D11 integrated acceptance

The integrated acceptance suite in `tests/test_generalized_acceptance.py` complements the prior per-constraint and 0.7 regression tests. The synthetic four-body mechanism combines all four additional constraint classes in a single connected dependency model: revolute crank, prescribed prismatic rack, rotating guide coupled to the rack, and follower on the guide at a prescribed distance from the crank pin and with fixed relative angle to the crank. Its mechanical joint graph is disconnected, but its complete constraint dependencies connect it to ground.

With two independent drivers it has 12 generalized coordinates and 10 permanent equations. An independent reference chooses the positive-square-root line/circle intersection: if P is the crank pin, G the guide pivot, e the rotating unit guide axis, n its normal, and L the fixed distance, then

```text
d = P - G
t = dot(d,e) + sqrt(L^2 - dot(d,n)^2)
C = G + t e
```

Differentiating the scalar squared-distance equation gives the reference speed and acceleration, independently of the library's evaluator assembly. A further R/P coupling reduces this model to one driver for sensitivity acceptance, preserving the public one-driver sensitivity contract.

| Acceptance item | Evidence |
|---|---|
| Mixed constraints / Multi-DOF | 31-sample analytical reference in m/mm; reversed driver order; position, velocity, acceleration and point queries; full permanent and driver ranks |
| Scaling | Consistent dimensioned ratios and histories; scaled condition numbers, singular values, rank classifications and residual tolerance |
| Single-driver sensitivity | Analytical tangent; sliced old solutions after new links and constraints are added |
| Continuation | Deterministic test-imposed step restriction; real corrector on accepted substeps along the prescribed two-coordinate segment; no extra public samples |
| Permanent vs driver rank deficiency | Feasible tangent line/circle case and independent permanent coupling with dependent prescribed coordinates; differential rejection |
| Invalid requests | Missing/extra drivers, negative nominal mobility, incompatible driver targets, contradictory permanent couplings; no claim of infeasibility from a nonconvergence classification |
| Visualization | Mixed plot and sliced animation after model extension, fixed viewport, in-place overlays, SVG and GIF rendering; visual inspection at three configurations |

Fifteen new parameterized cases are included. A local directed harness (not the complete pytest runner) passed 394 cases including existing numerical and visual regressions. No production-module changes were needed during D11. Full tests/docs CI and local confirmation remain the integration gate for H3; after D11 is accepted, freeze features and proceed only with documentation/examples, stabilization and release work. S04 and S05 remain explicitly deferred.


### D12 documentation and examples

D11 was integrated as `71c1456`, with the user's local verification and successful tests CI (docs CI was not triggered by the D11 test/internal-design-only change). H3 is closed; feature scope is frozen.

D12 provides the public migration guide, updated theory-to-API equation catalog and scalar counting rule, current README/user navigation, and five runnable examples (reduced four-bar, Scotch yoke including relative-angle decomposition, rotating slot, four coordinate coupling combinations, and mixed Multi-DOF). Each example exposes an analysis function and performs numerical checks; five smoke cases are added to the normal test suite. All five scripts and a directed local harness of 399 cases passed. Documentation CI remains the build gate; Colab instructions are provided for external verification, not a claim of execution in Colab. Version metadata and the published changelog remain D13 work. No production modules are changed.


### D13 release preparation

D12 was integrated as `18cac73` after successful tests and docs CI (487
tests on Python 3.11 and 3.12), with the user's example checks. The
documentation build failure due to Python highlighting of Colab magic/shell
syntax was corrected without changing the commands.

The release candidate synchronizes distribution and runtime version metadata
to 0.8.0, updates the version test, changelog and public documentation, and
extends the isolated wheel smoke test to run all five generalized examples.
Python example scripts are included in the source distribution and checked
by CI; the wheel continues to contain the library. No solver or domain
functionality is changed. The established `publish` workflow builds
distributions from the published GitHub release and uploads via PyPI Trusted
Publishing. The final CI, local verification, merge into main, release tag
`v0.8.0`, GitHub release publication, PyPI publication and final Vault record
remain separate gates. Neither a published release nor a successful upload
is asserted at candidate preparation.
