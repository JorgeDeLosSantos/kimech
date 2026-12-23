"""Scotch yoke: point-on-line and optional decomposition of a prismatic joint."""

import numpy as np

from kimech import KinematicDriver, Mechanism, solve


def analyze(decomposed=False):
    m = Mechanism("Scotch yoke")
    crank, yoke = m.add_link("crank"), m.add_link("yoke")
    origin = m.ground.add_point("O", (0, 0))
    radius = 1.2
    pin = crank.add_point("P", (radius, 0))
    anchor = yoke.add_point("Y", (0, 0))
    drive = m.revolute(origin, crank.add_point("O", (0, 0)))
    if decomposed:
        # Same permanent equations as the horizontal prismatic joint.
        # No prismatic joint coordinate is created by this alternative.
        m.point_on_line(anchor, origin, axis=(1, 0))
        m.relative_angle(m.ground, yoke, angle=0)
    else:
        m.prismatic(origin, anchor, axis_a=(1, 0), axis_b=(1, 0))
    m.point_on_line(pin, anchor, axis=(0, 1), name="slot")

    time = np.linspace(0, 2*np.pi, 81)
    theta = 0.3 + time
    result = solve(
        m, drivers=KinematicDriver(drive, position=theta, velocity=1, acceleration=0),
        initial_guess={crank: (0, 0, theta[0]), yoke: (radius*np.cos(theta[0]), 0, 0)},
        time=time,
    )
    np.testing.assert_allclose(result.body_poses(yoke)[:, 0], radius*np.cos(theta), atol=1e-8)
    np.testing.assert_allclose(result.body_velocities(yoke)[:, 0], -radius*np.sin(theta), atol=1e-8)
    np.testing.assert_allclose(result.body_accelerations(yoke)[:, 0], -radius*np.cos(theta), atol=1e-8)
    return result


if __name__ == "__main__":
    solution = analyze()
    alternative = analyze(decomposed=True)
    np.testing.assert_allclose(solution.coordinates, alternative.coordinates, atol=1e-8)
    print("Scotch yoke: analytical checks and prismatic equation equivalence passed.")
