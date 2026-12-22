"""General constraint overlays and result snapshot visualization."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from kimech import Configuration, KinematicDriver, Mechanism, solve
from kimech.visualization import animate, plot, plot_topology
from kimech.visualization.plot import _body_render_specs


def _overlay_artists(ax):
    return {
        artist.get_gid(): artist for artist in ax.get_children()
        if (artist.get_gid() or "").startswith("kimech-constraint:")
    }


def _coordinates(artist):
    return np.column_stack((artist.get_xdata(), artist.get_ydata()))


def _distance_model():
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    ga = m.ground.add_point("A", (0, 0))
    gb = m.ground.add_point("B", (3, 0))
    ja = m.revolute(ga, a.add_point("A", (0, 0)))
    m.revolute(gb, b.add_point("B", (0, 0)))
    pa, pb = a.add_point("P", (1, 0)), b.add_point("P", (1, 0))
    span = m.distance(pa, pb, distance=3)
    theta = np.linspace(0.5, 1.3, 6)
    result = solve(m, drivers=KinematicDriver(ja, position=theta),
                   initial_guess={a: (0, 0, theta[0]), b: (3, 0, theta[0])})
    return m, result, span


def _rotating_slot_model():
    m = Mechanism()
    crank, guide = m.add_link("crank"), m.add_link("guide")
    o = m.ground.add_point("O", (0, 0))
    a = m.ground.add_point("A", (3, 0))
    pin = crank.add_point("P", (1, 0))
    pivot = guide.add_point("A", (0, 0))
    # Offset the anchor along its own line so it is not a joint endpoint.
    anchor = guide.add_point("Q", (0.6, 0))
    ja = m.revolute(o, crank.add_point("O", (0, 0)))
    m.revolute(a, pivot)
    slot = m.point_on_line(pin, anchor, axis=(1, 0))
    theta = np.linspace(0.4, 1.7, 6)
    phi = np.arctan2(np.sin(theta[0]), np.cos(theta[0])-3)
    result = solve(m, drivers=KinematicDriver(ja, position=theta),
                   initial_guess={crank: (0, 0, theta[0]), guide: (3, 0, phi)})
    return m, result, slot


def _assert_line_geometry(config, slot, guide, marker):
    p = config.point_position(slot.point)
    a = config.point_position(slot.line_point)
    theta = config.body_pose(slot.line_point.body)[2]
    axis = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-axis[1], axis[0]])
    endpoints = _coordinates(guide)
    np.testing.assert_allclose((endpoints-a) @ normal, [0, 0], atol=1e-9)
    along = (endpoints-a) @ axis
    assert along[0] < min(0, (p-a) @ axis)
    assert along[1] > max(0, (p-a) @ axis)
    np.testing.assert_allclose(_coordinates(marker), [p])


def test_distance_overlay_is_not_a_link_and_anchors_are_structural():
    m, solution, span = _distance_model()
    config = solution[0]
    extra = span.point_a.body.add_point("extra", (2, 1))
    specs = _body_render_specs(config)
    assert span.point_a in specs[span.point_a.body].scaffold_points
    assert extra in specs[span.point_a.body].connector_points
    assert span.point_a not in specs[span.point_a.body].connector_points
    fig, ax = plot(config)
    try:
        lines = _overlay_artists(ax)
        assert len(lines) == 1
        line = lines["kimech-constraint:distance:2"]
        np.testing.assert_allclose(_coordinates(line),
                                   [config.point_position(span.point_a), config.point_position(span.point_b)])
        assert line.get_linestyle() == "--"
        assert len([a for a in ax.lines if (a.get_gid() or "").startswith("kimech-body:")]) == 2
        assert len(m.joints) == 2
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kind", ["distance", "slot"])
def test_overlay_option_preserves_static_and_animated_viewport(kind):
    _, solution, _ = _distance_model() if kind == "distance" else _rotating_slot_model()
    figures, animations = [], []
    try:
        for visible in (True, False):
            fig, ax = plot(solution[0], show_constraint_overlays=visible)
            figures.append(fig)
            fig.canvas.draw()
            assert bool(_overlay_artists(ax)) == visible
            animation = animate(solution, show_constraint_overlays=visible)
            animations.append(animation)
            assert bool(_overlay_artists(animation._fig.axes[0])) == visible
        ax1, ax2 = [f.axes[0] for f in figures]
        np.testing.assert_allclose(ax1.dataLim.bounds, ax2.dataLim.bounds)
        np.testing.assert_allclose(ax1.get_xlim(), ax2.get_xlim())
        np.testing.assert_allclose(ax1.get_ylim(), ax2.get_ylim())
        ax1, ax2 = [a._fig.axes[0] for a in animations]
        np.testing.assert_allclose(ax1.get_xlim(), ax2.get_xlim())
        np.testing.assert_allclose(ax1.get_ylim(), ax2.get_ylim())
    finally:
        for f in figures:
            plt.close(f)
        for animation in animations:
            animation._draw_was_started = True
            plt.close(animation._fig)


def test_rotating_guide_and_marker_update_in_place():
    _, solution, slot = _rotating_slot_model()
    animation = animate(solution)
    ax = animation._fig.axes[0]
    try:
        artists = _overlay_artists(ax)
        guide = artists["kimech-constraint:point-on-line:guide:2"]
        marker = artists["kimech-constraint:point-on-line:point:2"]
        assert guide.get_linestyle() == "-."
        assert marker.get_marker() == "D"
        initial = _coordinates(guide).copy()
        bounds = (ax.get_xlim(), ax.get_ylim())
        for i in range(len(solution)):
            animation._func(i)
            _assert_line_geometry(solution[i], slot, guide, marker)
            assert _overlay_artists(ax) == artists
            assert (ax.get_xlim(), ax.get_ylim()) == bounds
        assert not np.allclose(_coordinates(guide), initial)
        fig, static_ax = plot(solution[-1])
        try:
            static = _overlay_artists(static_ax)
            _assert_line_geometry(solution[-1], slot, static[guide.get_gid()], static[marker.get_gid()])
        finally:
            plt.close(fig)
    finally:
        animation._draw_was_started = True
        plt.close(animation._fig)


def test_fixed_guide_at_coincident_anchor_remains_visible():
    m = Mechanism()
    link = m.add_link("point")
    anchor = m.ground.add_point("G", (1, 2))
    p = link.add_point("P", (0, 0))
    m.point_on_line(p, anchor, axis=(0, 1))
    config = Configuration(m, [1, 2, 1.1])
    fig, ax = plot(config)
    try:
        artists = _overlay_artists(ax)
        guide = _coordinates(artists["kimech-constraint:point-on-line:guide:0"])
        np.testing.assert_allclose(guide[:, 0], [1, 1])
        assert guide[0, 1] < 2 < guide[1, 1]
        assert not any((a.get_gid() or "").startswith("kimech-joint:") for a in ax.get_children())
        assert any(a.get_gid() == "kimech-auxiliary:ground" for a in ax.collections)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kind", ["distance", "slot"])
def test_old_results_and_slices_ignore_appended_constraints_joints_and_links(kind):
    m, solution, constraint = _distance_model() if kind == "distance" else _rotating_slot_model()
    config = solution[1]
    sliced = solution[1:]
    new = m.add_link("later")
    p = new.add_point("P", (0, 0))
    g = m.ground.points[0]
    m.prismatic(g, p, axis_a=(1, 0), axis_b=(1, 0))
    m.distance(g, p, distance=1)
    m.revolute(g, p)
    fig, ax = plot(config)
    animation = animate(sliced)
    try:
        expected = 1 if kind == "distance" else 2
        assert len(_overlay_artists(ax)) == expected
        assert len(_overlay_artists(animation._fig.axes[0])) == expected
        assert all("later" not in (a.get_gid() or "") for a in ax.get_children())
        assert not any(a.get_gid() == "kimech-joint:prismatic-guide" for a in ax.get_children())
        for i in range(len(sliced)):
            animation._func(i)
        if kind == "distance":
            line = next(iter(_overlay_artists(animation._fig.axes[0]).values()))
            np.testing.assert_allclose(_coordinates(line),
                [sliced[-1].point_position(constraint.point_a), sliced[-1].point_position(constraint.point_b)])
    finally:
        plt.close(fig)
        animation._draw_was_started = True
        plt.close(animation._fig)


def test_coupling_adds_no_fake_geometry_or_topology_edges():
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    ga, gb = m.ground.add_point("A", (0, 0)), m.ground.add_point("B", (3, 0))
    ja = m.revolute(ga, a.add_point("A", (0, 0)))
    jb = m.revolute(gb, b.add_point("B", (0, 0)))
    m.couple(ja, jb, ratio=-2)
    m.distance(ga, b.add_point("C", (0, 0)), distance=3)
    m.point_on_line(a.add_point("P", (1, 0)), gb, axis=(1, 0))
    config = Configuration(m, [0, 0, 0, 3, 0, 0])
    fig, ax = plot(config)
    fig2, tax = plot_topology(m)
    try:
        assert len(_overlay_artists(ax)) == 3
        assert len([a for a in tax.get_children() if (a.get_gid() or "").startswith("kimech-topology-edge:")]) == 2
        assert m.topology().joints == (ja, jb)
    finally:
        plt.close(fig)
        plt.close(fig2)


def test_general_constraint_overlays_render_to_svg_and_gif(tmp_path):
    _, solution, _ = _rotating_slot_model()
    fig, _ = plot(solution[0])
    animation = animate(solution[:3])
    try:
        svg = tmp_path / "slot.svg"
        gif = tmp_path / "slot.gif"
        fig.savefig(svg)
        assert "kimech-constraint:point-on-line:guide:2" in svg.read_text(encoding="utf-8")
        animation.save(gif, writer="pillow", fps=5)
        assert gif.stat().st_size > 0
    finally:
        animation._draw_was_started = True
        plt.close(animation._fig)
        plt.close(fig)
