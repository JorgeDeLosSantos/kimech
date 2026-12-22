"""D11: integrated acceptance of mixed scalar constraints and diagnostics."""

import numpy as np
import pytest

from kimech import (
    InvalidModelError, KinematicDriver, KinematicSolveError, Mechanism,
    driver_sensitivity, solve,
)


def _mixed_model(scale, single_driver=False):
    """A two-input line-circle intersection with a coupled rotating guide."""
    m = Mechanism("mixed constraints")
    crank, rack, guide, follower = [m.add_link(name) for name in
                                  ("crank", "rack", "guide", "follower")]
    o = m.ground.add_point("O", (0, 0))
    g = m.ground.add_point("G", (3*scale, 0))
    pin = crank.add_point("P", (1.2*scale, 0))
    pin_joint = m.revolute(o, crank.add_point("O", (0, 0)))
    rack_joint = m.prismatic(o, rack.add_point("O", (0, 0)),
                             axis_a=(1, 0), axis_b=(1, 0))
    pivot = guide.add_point("G", (0, 0))
    guide_joint = m.revolute(g, pivot)
    anchor = guide.add_point("A", (0.4*scale, 0))
    point = follower.add_point("C", (0, 0))
    tip = follower.add_point("T", (0.3*scale, 0.2*scale))
    # Interleave different types in registration order.
    m.couple(rack_joint, guide_joint, ratio=0.5/scale, offset=0.15)
    m.distance(pin, point, distance=4.5*scale)
    m.relative_angle(crank, follower, angle=0.25)
    m.point_on_line(point, anchor, axis=(1, 0))
    if single_driver:
        m.couple(pin_joint, rack_joint, ratio=0.4*scale, offset=0.3*scale)
    return m, pin_joint, rack_joint, tip


def _e(theta):
    return np.array([np.cos(theta), np.sin(theta)])


def _perp(v):
    return np.array([-v[1], v[0]])


def _reference(theta, x, omega, x_dot, alpha, x_ddot):
    """Independent line-circle intersection and its differentiated scalar equation.

    Coordinates are expressed in metres/radians before any unit conversion.
    The positive square-root intersection identifies one assembly branch.
    """
    phi = 0.5*x+0.15
    phi_dot, phi_ddot = 0.5*x_dot, 0.5*x_ddot
    e = _e(phi)
    e_dot = phi_dot*_perp(e)
    e_ddot = phi_ddot*_perp(e)-phi_dot**2*e
    p = 1.2*_e(theta)
    p_dot = omega*_perp(p)
    p_ddot = alpha*_perp(p)-omega**2*p
    g = np.array([3., 0.])
    d = p-g
    t = d@e + np.sqrt(4.5**2-(d@_perp(e))**2)
    c = g+t*e
    s = c-p
    t_dot = -(s@(t*e_dot-p_dot))/(s@e)
    c_dot = t_dot*e+t*e_dot
    s_dot = c_dot-p_dot
    t_ddot = -(s_dot@s_dot+s@(2*t_dot*e_dot+t*e_ddot-p_ddot))/(s@e)
    c_ddot = t_ddot*e+2*t_dot*e_dot+t*e_ddot
    q = np.array([0, 0, theta, x, 0, 0, 3, 0, phi, *c, theta+0.25])
    v = np.array([0, 0, omega, x_dot, 0, 0, 0, 0, phi_dot, *c_dot, omega])
    a = np.array([0, 0, alpha, x_ddot, 0, 0, 0, 0, phi_ddot, *c_ddot, alpha])
    return q, v, a


def _histories(t, single_driver=False):
    theta = 0.4+0.7*t+0.2*t**2
    omega, alpha = 0.7+0.4*t, np.full_like(t, 0.4)
    if single_driver:
        x, x_dot, x_ddot = 0.4*theta+0.3, 0.4*omega, 0.4*alpha
    else:
        x = 0.7+0.35*np.sin(1.3*t)
        x_dot = 0.35*1.3*np.cos(1.3*t)
        x_ddot = -0.35*1.3**2*np.sin(1.3*t)
    return theta, x, omega, x_dot, alpha, x_ddot


def _initial_guess(m, q, scale):
    return {link: tuple(q[3*i:3*i+3]*[scale, scale, 1])
            for i, link in enumerate(m.links)}


def _mixed_solution(scale, single_driver=False, reverse=False):
    m, ja, jb, tip = _mixed_model(scale, single_driver)
    t = np.linspace(0, 2.0, 31)
    theta, x, omega, x_dot, alpha, x_ddot = _histories(t, single_driver)
    reference = np.array([_reference(*values) for values in
                          zip(theta, x, omega, x_dot, alpha, x_ddot)])
    drivers = [KinematicDriver(ja, position=theta, velocity=omega, acceleration=alpha)]
    if not single_driver:
        drivers.append(KinematicDriver(jb, position=x*scale, velocity=x_dot*scale,
                                       acceleration=x_ddot*scale))
    if reverse:
        drivers.reverse()
    guess = _initial_guess(m, reference[0, 0], scale)
    result = solve(m, drivers=drivers, initial_guess=guess, time=t)
    return m, result, tip, reference


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_multidof_matches_independent_position_velocity_acceleration(scale, reverse):
    m, result, tip, reference = _mixed_solution(scale, reverse=reverse)
    units = np.tile([scale, scale, 1], 4)
    assert (m.coordinate_count, m.constraint_equation_count, m.mobility()) == (12, 10, 2)
    assert m.validate().is_valid and not m.topology().is_connected
    for actual, expected in zip(
        (result.coordinates, result.coordinate_velocities, result.coordinate_accelerations),
        reference.transpose(1, 0, 2),
    ):
        np.testing.assert_allclose(actual/units, expected, atol=3e-8, rtol=3e-8)
    d = result.diagnostics
    np.testing.assert_array_equal(d.constraint_ranks, np.full(len(result), 10))
    np.testing.assert_array_equal(d.driver_ranks, np.full(len(result), 2))
    np.testing.assert_array_equal(d.rank_issues, ["regular"]*len(result))
    np.testing.assert_array_equal(d.instantaneous_mobilities, np.full(len(result), 2))
    assert d.nominal_mobility == 2
    # The point query also exercises the follower's rotation.
    local_tip = np.array([0.3, 0.2])
    positions = []
    for q in reference[:, 0]:
        e = _e(q[-1])
        rotation = np.column_stack((e, _perp(e)))
        positions.append(q[-3:-1]+rotation@local_tip)
    np.testing.assert_allclose(result.point_positions(tip)/scale, positions, atol=3e-8)
    assert result.drivers[0].joint is m.joints[1 if reverse else 0]
    with pytest.raises(ValueError, match="exactly one driver"):
        driver_sensitivity(result)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_mixed_single_driver_sensitivity_and_old_result_snapshot(scale):
    m, result, tip, reference = _mixed_solution(scale, single_driver=True)
    units = np.tile([scale, scale, 1], 4)
    omega = reference[:, 1, 2]
    expected = reference[:, 1]/omega[:, None]
    np.testing.assert_allclose(driver_sensitivity(result).coordinate_derivatives/units,
                               expected, atol=3e-8)
    # Append incompatible constraints and a new body. The solved layout and
    # constraints, not the extended mechanism, govern sliced results.
    c = m.relative_angle(m.ground, m.links[-1], angle=0)
    extra = m.add_link("later")
    m.revolute(m.ground.points[0], extra.add_point("O", (0, 0)))
    sliced = result[::3]
    assert all(item is not c for item in sliced._constraints)
    np.testing.assert_allclose(driver_sensitivity(sliced).coordinate_derivatives/units,
                               expected[::3], atol=3e-8)
    np.testing.assert_allclose(sliced.point_positions(tip), result.point_positions(tip)[::3])
    np.testing.assert_array_equal(sliced.diagnostics.constraint_ranks,
                                  result.diagnostics.constraint_ranks[::3])


def test_mixed_continuation_subdivides_vector_step_and_keeps_only_requested_samples(monkeypatch):
    from kimech import solver

    m, ja, jb, _ = _mixed_model(1)
    starts, ends = np.array([0.4, 0.7]), np.array([1.0, 1.1])
    actual_correct = solver._solve_configuration
    calls, prepared = [], []

    def limited_correct(problem, values, initial_q, *, sample_index=None):
        values = np.asarray(values)
        calls.append(values.copy())
        prepared.append(problem)
        # Deliberately restrict the corrector's step, but use the real
        # nonlinear solve on all acceptable substeps.
        if np.max(np.abs(values-initial_q[[2, 3]])) > 0.21:
            raise KinematicSolveError("test-imposed maximum step")
        return actual_correct(problem, values, initial_q, sample_index=sample_index)

    monkeypatch.setattr(solver, "_solve_configuration", limited_correct)
    monkeypatch.setattr(solver, "_predict_next_configuration",
                        lambda problem, q, start, target, sample_index=None: q.copy())
    q0 = _reference(*starts, 0, 0, 0, 0)[0]
    result = solve(m, drivers=[KinematicDriver(ja, position=[starts[0], ends[0]]),
                              KinematicDriver(jb, position=[starts[1], ends[1]])],
                   initial_guess=_initial_guess(m, q0, 1))
    assert len(result) == 2 and result.diagnostics.strategies[1] == "subdivision"
    assert result.diagnostics.subdivision_counts[1] > 0
    assert any(np.allclose(v, (starts+ends)/2) for v in calls)
    assert all(p is prepared[0] for p in prepared)
    for v in calls:
        np.testing.assert_allclose((v-starts)/(ends-starts), np.full(2, (v[0]-starts[0])/(ends[0]-starts[0])))
    np.testing.assert_allclose(result.coordinates[-1], _reference(*ends, 0, 0, 0, 0)[0], atol=3e-8)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_permanent_rank_loss_at_tangent_line_circle_is_distinct_from_driver_dependence(scale):
    m = Mechanism()
    ground = m.ground.add_point("O", (0, 0))
    anchor = m.ground.add_point("A", (0, scale))
    follower, crank = m.add_link("follower"), m.add_link("crank")
    p = follower.add_point("P", (0, 0))
    m.point_on_line(p, anchor, axis=(1, 0))
    m.distance(ground, p, distance=scale)
    m.relative_angle(m.ground, follower, angle=0)
    joint = m.revolute(ground, crank.add_point("O", (0, 0)))
    guess = {follower: (0, scale, 0), crank: (0, 0, 0.3)}
    result = solve(m, drivers=KinematicDriver(joint, position=0.3), initial_guess=guess)
    d = result.diagnostics
    assert d.nominal_mobility == 1 and d.constraint_rank_deficiencies[0] == 1
    assert d.instantaneous_mobilities[0] == 2 and d.driver_ranks[0] == 1
    assert d.rank_issues[0] == "joint_rank_loss"
    with pytest.raises(KinematicSolveError) as captured:
        solve(m, drivers=KinematicDriver(joint, position=0.3, velocity=1),
              initial_guess=guess)
    ctx = captured.value.context
    assert ctx.stage == "velocity" and ctx.failure_kind == "joint_rank_loss"
    assert ctx.constraint_rank == 4 and ctx.driver_rank == 1


def _coupled_pair_with_free_joint():
    m = Mechanism()
    g = m.ground.add_point("O", (0, 0))
    links = [m.add_link(name) for name in "abc"]
    a, b, free = [m.revolute(g, link.add_point("O", (0, 0))) for link in links]
    m.couple(a, b, ratio=-2, offset=0.3)
    return m, a, b, free, dict(zip(links, [(0, 0, 0.2), (0, 0, -0.1), (0, 0, 0.4)]))


def test_coupled_drivers_are_dependent_even_when_permanent_rows_have_full_rank():
    m, a, b, _, guess = _coupled_pair_with_free_joint()
    drivers = [KinematicDriver(a, position=0.2), KinematicDriver(b, position=-0.1)]
    result = solve(m, drivers=drivers, initial_guess=guess)
    d = result.diagnostics
    assert d.nominal_mobility == 2 and d.constraint_ranks[0] == 7
    assert d.driver_ranks[0] == 1 and d.rank_issues[0] == "dependent_drivers"
    with pytest.raises(KinematicSolveError) as captured:
        solve(m, drivers=[KinematicDriver(a, position=0.2, velocity=1),
                          KinematicDriver(b, position=-0.1, velocity=-2)], initial_guess=guess)
    assert captured.value.context.failure_kind == "dependent_drivers"


def test_incompatible_coupled_driver_targets_are_nonconvergence_not_rank_loss():
    m, a, b, _, guess = _coupled_pair_with_free_joint()
    with pytest.raises(KinematicSolveError) as captured:
        solve(m, drivers=[KinematicDriver(a, position=0.2), KinematicDriver(b, position=0.5)],
              initial_guess=guess)
    ctx = captured.value.context
    assert ctx.stage == "position" and ctx.failure_kind == "nonconvergence"
    assert ctx.rank_issue is None


def test_generalized_redundancy_negative_mobility_and_wrong_driver_count_are_rejected():
    m, a, b, free, guess = _coupled_pair_with_free_joint()
    with pytest.raises(InvalidModelError, match="structural mobility 1"):
        solve(m, drivers=KinematicDriver(a, position=0.2), initial_guess=guess)
    with pytest.raises(InvalidModelError, match="requires 2 independent drivers"):
        solve(m, drivers=[KinematicDriver(j, position=0) for j in (a, b, free)],
              initial_guess=guess)
    for _ in range(3):
        m.couple(a, b, ratio=-2, offset=0.3)
    assert m.mobility() == -1 and m.validate().is_valid
    with pytest.raises(InvalidModelError, match="negative nominal mobility"):
        solve(m, drivers=KinematicDriver(a, position=0.2), initial_guess=guess)


def test_mixed_scaled_diagnostic_histories_are_unit_invariant():
    _, metres, _, _ = _mixed_solution(1)
    _, millimetres, _, _ = _mixed_solution(1000)
    d1, d2 = metres.diagnostics, millimetres.diagnostics
    np.testing.assert_allclose(d1.condition_numbers, d2.condition_numbers, rtol=1e-8)
    np.testing.assert_allclose(d1.min_singular_values, d2.min_singular_values, rtol=1e-8)
    np.testing.assert_array_equal(d1.rank_issues, d2.rank_issues)
    assert np.max(d1.residual_norms) <= 1e-9 and np.max(d2.residual_norms) <= 1e-9


def test_mixed_visual_acceptance_with_appended_model_and_sliced_animation(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from kimech.visualization import animate, plot

    m, result, tip, _ = _mixed_solution(1)
    # Distance is registered after coupling, and line after relative angle.
    distance, slot = m.constraints[4], m.constraints[6]
    sliced = result[::10]
    later = m.add_link("later")
    m.revolute(m.ground.points[0], later.add_point("O", (0, 0)))
    m.distance(m.ground.points[0], later.points[0], distance=1)
    fig, ax = plot(sliced[0])
    animation = animate(sliced, trace_points=[tip])
    aax = animation._fig.axes[0]

    def overlays(axes):
        return {a.get_gid(): a for a in axes.get_children()
                if (a.get_gid() or "").startswith("kimech-constraint:")}

    def xy(artist):
        return np.column_stack((artist.get_xdata(), artist.get_ydata()))

    def check(config, artists):
        segment = xy(artists["kimech-constraint:distance:4"])
        np.testing.assert_allclose(segment, [config.point_position(distance.point_a),
                                             config.point_position(distance.point_b)])
        endpoints = xy(artists["kimech-constraint:point-on-line:guide:6"])
        anchor = config.point_position(slot.line_point)
        normal = _perp(_e(config.body_pose(slot.line_point.body)[2]))
        np.testing.assert_allclose((endpoints-anchor)@normal, 0, atol=1e-9)
        np.testing.assert_allclose(xy(artists["kimech-constraint:point-on-line:point:6"]),
                                   [config.point_position(slot.point)])

    try:
        static, moving = overlays(ax), overlays(aax)
        assert len(static) == len(moving) == 3
        assert all("later" not in (a.get_gid() or "") for a in ax.get_children())
        check(sliced[0], static)
        bounds = aax.get_xlim(), aax.get_ylim()
        for i in range(len(sliced)):
            animation._func(i)
            check(sliced[i], moving)
            assert moving == overlays(aax)
            assert bounds == (aax.get_xlim(), aax.get_ylim())
        fig.savefig(tmp_path/"mixed.svg")
        animation.save(tmp_path/"mixed.gif", writer="pillow", fps=5)
        assert (tmp_path/"mixed.svg").stat().st_size > 0
        assert (tmp_path/"mixed.gif").stat().st_size > 0
    finally:
        plt.close(fig)
        animation._draw_was_started = True
        plt.close(animation._fig)


def test_contradictory_permanent_couplings_report_nonconvergence():
    m, a, b, free, guess = _coupled_pair_with_free_joint()
    m.couple(a, b, ratio=-2, offset=0.7)
    assert m.mobility() == 1 and m.validate().is_valid
    with pytest.raises(KinematicSolveError) as captured:
        solve(m, drivers=KinematicDriver(free, position=0.4), initial_guess=guess)
    ctx = captured.value.context
    assert ctx.stage == "position" and ctx.failure_kind == "nonconvergence"
    assert ctx.rank_issue is None
