"""Two independent inputs and all four generalized constraints in one mechanism."""

import numpy as np

from kimech import KinematicDriver, Mechanism, solve


def analyze():
    m = Mechanism("mixed constraints")
    crank, rack, guide, follower = [m.add_link(name) for name in
                                  ("crank", "rack", "guide", "follower")]
    origin = m.ground.add_point("O", (0, 0))
    guide_pivot = m.ground.add_point("G", (3, 0))
    pin = crank.add_point("P", (1.2, 0))
    crank_joint = m.revolute(origin, crank.add_point("O", (0, 0)))
    rack_joint = m.prismatic(origin, rack.add_point("O", (0, 0)),
                             axis_a=(1, 0), axis_b=(1, 0))
    guide_joint = m.revolute(guide_pivot, guide.add_point("G", (0, 0)))
    anchor = guide.add_point("A", (0.4, 0))
    point = follower.add_point("C", (0, 0))
    follower.add_point("tip", (0.3, 0.2))
    m.couple(rack_joint, guide_joint, ratio=0.5, offset=0.15)
    m.distance(pin, point, distance=4.5)
    m.relative_angle(crank, follower, angle=0.25)
    m.point_on_line(point, anchor, axis=(1, 0))

    time = np.linspace(0, 2, 31)
    theta = 0.4+0.7*time+0.2*time**2
    x = 0.7+0.35*np.sin(1.3*time)
    phi = 0.5*x+0.15
    # Independent positive-root line/circle intersection for the follower.
    e = np.column_stack((np.cos(phi), np.sin(phi)))
    n = np.column_stack((-e[:, 1], e[:, 0]))
    p = 1.2*np.column_stack((np.cos(theta), np.sin(theta)))
    g = np.array([3., 0.])
    d = p-g
    t = np.sum(d*e, axis=1)+np.sqrt(4.5**2-np.sum(d*n, axis=1)**2)
    c = g+t[:, None]*e
    drivers = [
        KinematicDriver(crank_joint, position=theta, velocity=0.7+0.4*time, acceleration=0.4),
        KinematicDriver(rack_joint, position=x, velocity=0.35*1.3*np.cos(1.3*time),
                        acceleration=-0.35*1.3**2*np.sin(1.3*time)),
    ]
    result = solve(m, drivers=drivers, time=time,
                   initial_guess={crank: (0, 0, theta[0]), rack: (x[0], 0, 0),
                                  guide: (3, 0, phi[0]), follower: (*c[0], theta[0]+0.25)})
    assert (m.coordinate_count, m.constraint_equation_count, m.mobility()) == (12, 10, 2)
    np.testing.assert_allclose(result.point_positions(point), c, atol=1e-8)
    np.testing.assert_allclose(result.joint_coordinates(guide_joint), phi, atol=1e-8)
    np.testing.assert_allclose(result.body_poses(follower)[:, 2], theta+0.25, atol=1e-8)
    np.testing.assert_array_equal(result.diagnostics.driver_ranks, np.full(len(result), 2))
    return result


if __name__ == "__main__":
    solution = analyze()
    print("Mixed constraints: two-driver analytical checks passed.")
