"""Four-bar with an ideal distance instead of an explicit coupler body."""

import numpy as np

from kimech import KinematicDriver, Mechanism, solve


def analyze():
    m = Mechanism("reduced four-bar")
    a = m.ground.add_point("A", (0, 0))
    d = m.ground.add_point("D", (4, 0))
    crank, rocker = m.add_link("crank"), m.add_link("rocker")
    b = crank.add_point("B", (1, 0))
    c = rocker.add_point("C", (2, 0))
    input_joint = m.revolute(a, crank.add_point("A", (0, 0)))
    m.revolute(d, rocker.add_point("D", (0, 0)))
    m.distance(b, c, distance=3, name="coupler span")

    time = np.linspace(0, 1, 41)
    theta = 0.9 + 0.6*time
    result = solve(
        m, drivers=KinematicDriver(input_joint, position=theta,
                                    velocity=0.6, acceleration=0),
        initial_guess={crank: (0, 0, theta[0]), rocker: (4, 0, 1.9)},
        time=time,
    )
    # Independently intersect the circles centered at B and D. The chosen
    # intersection is on the upper assembly branch.
    B = np.column_stack((np.cos(theta), np.sin(theta)))
    D = np.array([4., 0.])
    bd = D - B
    length = np.linalg.norm(bd, axis=1)
    unit = bd/length[:, None]
    along = (3**2 - 2**2 + length**2)/(2*length)
    height = np.sqrt(3**2 - along**2)
    normal = np.column_stack((-unit[:, 1], unit[:, 0]))
    C = B + along[:, None]*unit + height[:, None]*normal
    np.testing.assert_allclose(result.point_positions(c), C, atol=1e-8)
    # Distance, its first derivative, and its second derivative.
    delta = result.point_positions(c) - result.point_positions(b)
    v = result.point_velocities(c) - result.point_velocities(b)
    acc = result.point_accelerations(c) - result.point_accelerations(b)
    np.testing.assert_allclose(np.sum(delta*delta, axis=1), 9, atol=1e-8)
    np.testing.assert_allclose(np.sum(delta*v, axis=1), 0, atol=1e-8)
    np.testing.assert_allclose(np.sum(v*v + delta*acc, axis=1), 0, atol=1e-8)
    return result


if __name__ == "__main__":
    solution = analyze()
    print("Reduced four-bar: analytical and differential checks passed.")
