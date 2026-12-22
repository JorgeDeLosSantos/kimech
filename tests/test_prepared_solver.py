"""Integration checks for using one prepared problem throughout a solve."""

import numpy as np

from kimech import KinematicDriver, Mechanism, solve
from kimech._problem import PreparedProblem
import kimech.solver as solver


def test_mixed_driver_sweep_reuses_one_prepared_problem(monkeypatch):
    mechanism = Mechanism()
    a, b = mechanism.add_link("a"), mechanism.add_link("b")
    revolute = mechanism.revolute(
        mechanism.ground.add_point("O", (0, 0)), a.add_point("O", (0, 0))
    )
    prismatic = mechanism.prismatic(
        a.add_point("P", (1, 0)), b.add_point("P", (0, 0)),
        axis_a=(1, 0), axis_b=(1, 0),
    )
    theta = np.array([0.1, 0.3, 0.6])
    distance = np.array([0.2, 0.4, 0.7])
    omega, alpha, speed, acceleration = 0.8, -0.3, 0.5, 0.2
    prepared = []
    calls = {name: [] for name in (
        "residual", "jacobian", "velocity_rhs", "acceleration_rhs"
    )}
    original = solver.prepare_problem

    def record_preparation(*args, **kwargs):
        result = original(*args, **kwargs)
        prepared.append(result)
        return result

    monkeypatch.setattr(solver, "prepare_problem", record_preparation)
    for name in calls:
        def record(self, *args, _name=name, _original=getattr(PreparedProblem, name), **kwargs):
            calls[_name].append(self)
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(PreparedProblem, name, record)

    result = solve(
        mechanism,
        drivers=[
            KinematicDriver(prismatic, position=distance, velocity=speed, acceleration=acceleration),
            KinematicDriver(revolute, position=theta, velocity=omega, acceleration=alpha),
        ],
        initial_guess={a: (0, 0, 0), b: (1, 0, 0)},
    )

    assert len(prepared) == 1
    assert all(seen and all(p is prepared[0] for p in seen) for seen in calls.values())
    # Two predictor increments and three requested velocity states.
    assert len(calls["velocity_rhs"]) == 5
    assert len(calls["acceleration_rhs"]) == 3
    radial = np.column_stack([np.cos(theta), np.sin(theta)])
    tangential = np.column_stack([-np.sin(theta), np.cos(theta)])
    radius = (1 + distance)[:, None]
    np.testing.assert_allclose(result.coordinates[:, 3:5], radius * radial, atol=1e-8)
    np.testing.assert_allclose(
        result.coordinate_velocities[:, 3:5], speed * radial + radius * omega * tangential,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        result.coordinate_accelerations[:, 3:5],
        (acceleration - radius * omega**2) * radial
        + (2 * speed * omega + radius * alpha) * tangential,
        atol=1e-8,
    )
    np.testing.assert_array_equal(result.diagnostics.ranks, [6, 6, 6])
