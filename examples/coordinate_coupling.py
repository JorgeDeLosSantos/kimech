"""Ideal gear, rack-and-pinion (both orders), and coupled translation examples."""

import numpy as np

from kimech import KinematicDriver, Mechanism, solve


def analyze(kind="RR"):
    # Ratio and offset use units B/A and B, respectively.
    ratios = {"RR": (-2., 0.3), "RP": (0.2, 0.1),
              "PR": (5., 0.3), "PP": (-1.5, 0.1)}
    ratio, offset = ratios[kind]
    m = Mechanism(kind)
    joints, links = [], []
    origins = [(0., 0.), (0.6, 0.)]
    for i, joint_type in enumerate(kind):
        link = m.add_link(f"body_{i}")
        links.append(link)
        ground = m.ground.add_point(f"G{i}", origins[i])
        pivot = link.add_point("O", (0, 0))
        link.add_point("tip", (0.15, 0))
        if joint_type == "R":
            joints.append(m.revolute(ground, pivot))
        else:
            joints.append(m.prismatic(ground, pivot, axis_a=(1, 0), axis_b=(1, 0)))
    a, b = joints
    m.couple(a, b, ratio=ratio, offset=offset)

    time = np.linspace(0, 2, 41)
    rate = 4. if kind[0] == "R" else 0.2
    pos = 0.1 + rate*time + 0.05*time**2
    vel = rate + 0.1*time
    acc = 0.1
    expected = ratio*pos+offset

    def pose(i, value):
        x, y = origins[i]
        return (x, y, value) if kind[i] == "R" else (x+value, y, 0)

    result = solve(m, drivers=KinematicDriver(a, position=pos, velocity=vel, acceleration=acc),
                   initial_guess={links[0]: pose(0, pos[0]), links[1]: pose(1, expected[0])},
                   time=time)
    np.testing.assert_allclose(result.joint_coordinates(b), expected, atol=1e-8)
    np.testing.assert_allclose(result.joint_velocities(b), ratio*vel, atol=1e-8)
    np.testing.assert_allclose(result.joint_accelerations(b), ratio*acc, atol=1e-8)
    return result


if __name__ == "__main__":
    for kind in ("RR", "RP", "PR", "PP"):
        solution = analyze(kind)
        print(f"{kind}: coupling checks passed.")
