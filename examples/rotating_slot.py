"""Crank and rotating slotted lever, with an analytical angular reference."""

import numpy as np

from kimech import KinematicDriver, Mechanism, solve


def analyze():
    m = Mechanism("rotating slot")
    crank, lever = m.add_link("crank"), m.add_link("lever")
    r, a = 1.2, 3.0
    o = m.ground.add_point("O", (0, 0))
    g = m.ground.add_point("A", (a, 0))
    pin = crank.add_point("P", (r, 0))
    pivot = lever.add_point("A", (0, 0))
    anchor = lever.add_point("slot anchor", (0.5, 0))
    drive = m.revolute(o, crank.add_point("O", (0, 0)))
    output = m.revolute(g, pivot)
    m.point_on_line(pin, anchor, axis=(1, 0))

    time = np.linspace(0, 1.5, 51)
    theta = 0.4 + time
    v = np.column_stack((r*np.cos(theta)-a, r*np.sin(theta)))
    v_dot = r*np.column_stack((-np.sin(theta), np.cos(theta)))
    v_ddot = -r*np.column_stack((np.cos(theta), np.sin(theta)))
    angle = np.arctan2(v[:, 1], v[:, 0])
    cross = lambda x, y: x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]
    norm2 = np.sum(v*v, axis=1)
    omega = cross(v, v_dot)/norm2
    alpha = cross(v, v_ddot)/norm2 - 2*np.sum(v*v_dot, axis=1)*cross(v, v_dot)/norm2**2
    result = solve(m, drivers=KinematicDriver(drive, position=theta, velocity=1, acceleration=0),
                   initial_guess={crank: (0, 0, theta[0]), lever: (a, 0, angle[0])}, time=time)
    np.testing.assert_allclose(result.joint_coordinates(output), angle, atol=1e-8)
    np.testing.assert_allclose(result.joint_velocities(output), omega, atol=1e-8)
    np.testing.assert_allclose(result.joint_accelerations(output), alpha, atol=1e-8)
    return result


if __name__ == "__main__":
    solution = analyze()
    print("Rotating slot: analytical angular checks passed.")
