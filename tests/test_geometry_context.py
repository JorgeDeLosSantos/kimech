import numpy as np

from kimech import Ground, Link, Mechanism, Point
from kimech._geometry_context import GeometryEvaluation, GeometryLayout


def _fixture():
    mechanism = Mechanism()
    fixed = mechanism.ground.add_point("G", (2, -3))
    a = mechanism.add_link("a")
    p = a.add_point("P", (0.6, -0.4))
    b = mechanism.add_link("b")
    r = b.add_point("R", (-0.2, 0.8))
    layout = GeometryLayout(mechanism, (b, a))
    q = np.array([1.1, -0.3, -0.51, 0.4, 1.3, 0.72])
    q_dot = np.array([-0.9, 0.2, 1.6, 0.3, -0.4, -1.2])
    return mechanism, fixed, p, r, layout, q, q_dot


def _dense(primitive, count):
    result = np.zeros((primitive.value.size, count))
    if primitive.columns is not None:
        result[:, primitive.columns] += primitive.jacobian
    return result


def _assert_differential_matches(layout, q, q_dot, evaluate):
    result = evaluate(GeometryEvaluation(layout, q, q_dot))
    n = layout.coordinate_count
    expected_jacobian = np.empty((result.value.size, n))
    for column in range(n):
        step = 1e-6 * max(1.0, abs(q[column]))
        delta = np.zeros(n)
        delta[column] = step
        plus = evaluate(GeometryEvaluation(layout, q + delta)).value
        minus = evaluate(GeometryEvaluation(layout, q - delta)).value
        expected_jacobian[:, column] = (plus - minus) / (2 * step)
    np.testing.assert_allclose(
        _dense(result, n), expected_jacobian, rtol=2e-7, atol=2e-8
    )
    np.testing.assert_allclose(
        result.velocity, expected_jacobian @ q_dot, rtol=2e-7, atol=2e-8
    )
    step = 1e-5
    plus = evaluate(GeometryEvaluation(layout, q + step * q_dot, q_dot))
    minus = evaluate(GeometryEvaluation(layout, q - step * q_dot, q_dot))
    numerical_bias = (plus.velocity - minus.velocity) / (2 * step)
    np.testing.assert_allclose(
        result.acceleration_bias, numerical_bias, rtol=2e-7, atol=2e-8
    )


def test_layout_preserves_explicit_body_order():
    mechanism, fixed, p, r, layout, *_ = _fixture()
    assert layout.links == (r.body, p.body)
    assert layout.coordinate_count == 6
    assert layout.columns(fixed.body) is None
    assert layout.columns(r.body) == slice(0, 3)
    assert layout.columns(p.body) == slice(3, 6)
    assert mechanism.links == (p.body, r.body)


def test_layout_remains_a_snapshot_after_model_extension():
    mechanism, _, p, r, layout, q, _ = _fixture()
    added = mechanism.add_link("added")
    assert layout.links == (r.body, p.body)
    subset = GeometryLayout(mechanism, (p.body,))
    assert subset.coordinate_count == 3
    assert subset.columns(p.body) == slice(0, 3)
    with np.testing.assert_raises_regex(ValueError, "geometry layout"):
        GeometryEvaluation(layout, q).orientation(added)
    with np.testing.assert_raises_regex(ValueError, "geometry layout"):
        subset.columns(r.body)


def test_layout_rejects_unregistered_foreign_and_duplicate_links():
    m, fixed, p, r, *_ = _fixture()
    for links in ((Link(m, p.body.name),), (Mechanism().add_link("foreign"),)):
        with np.testing.assert_raises_regex(ValueError, "not registered"):
            GeometryLayout(m, links)
    with np.testing.assert_raises_regex(ValueError, "duplicate"):
        GeometryLayout(m, (p.body, p.body))
    with np.testing.assert_raises_regex(TypeError, "Link objects"):
        GeometryLayout(m, (fixed.body,))


def test_explicit_point_reference_must_be_registered_on_its_body():
    _, _, p, _, layout, q, _ = _fixture()
    forged = Point(p.name, p.body, tuple(p.local))
    assert forged == p and forged is not p
    with np.testing.assert_raises_regex(ValueError, "not registered"):
        GeometryEvaluation(layout, q).point(forged)


def test_foreign_ground_and_wrong_entity_types_rejected():
    m, _, _, _, layout, q, _ = _fixture()
    context = GeometryEvaluation(layout, q)
    for ground in (Mechanism().ground, Ground(m)):
        with np.testing.assert_raises_regex(ValueError, "geometry layout"):
            context.orientation(ground)
    with np.testing.assert_raises_regex(TypeError, "Point"):
        context.point(object())
    with np.testing.assert_raises_regex(TypeError, "Link or Ground"):
        context.direction(object(), (1, 0))


def test_point_known_values_with_rotated_and_translated_body():
    m = Mechanism()
    a = m.add_link("a")
    p = a.add_point("P", (2, 1))
    layout = GeometryLayout(m, m.links)
    result = GeometryEvaluation(layout, (3, 4, np.pi / 2), (2, -1, -3)).point(p)
    np.testing.assert_allclose(result.value, [2, 6], atol=1e-14)
    np.testing.assert_allclose(result.jacobian, [[1, 0, -2], [0, 1, -1]], atol=1e-14)
    np.testing.assert_allclose(result.velocity, [8, 2], atol=1e-14)
    np.testing.assert_allclose(result.acceleration_bias, [9, -18], atol=1e-14)


def test_direction_known_values_and_normalization():
    m = Mechanism()
    a = m.add_link("a")
    layout = GeometryLayout(m, m.links)
    result = GeometryEvaluation(layout, (7, -4, np.pi / 2), (2, -1, -3)).direction(a, (3, 4))
    np.testing.assert_allclose(result.value, [-0.8, 0.6], atol=1e-14)
    np.testing.assert_allclose(result.jacobian, [[0, 0, -0.6], [0, 0, -0.8]], atol=1e-14)
    np.testing.assert_allclose(result.velocity, [1.8, 2.4], atol=1e-14)
    np.testing.assert_allclose(result.acceleration_bias, [7.2, -5.4], atol=1e-14)


def test_orientation_is_unwrapped_and_has_zero_bias():
    _, _, p, _, layout, q, q_dot = _fixture()
    q[5] = 7 * np.pi
    result = GeometryEvaluation(layout, q, q_dot).orientation(p.body)
    np.testing.assert_allclose(result.value, [7 * np.pi])
    np.testing.assert_array_equal(result.jacobian, [[0, 0, 1]])
    np.testing.assert_array_equal(result.velocity, [q_dot[5]])
    np.testing.assert_array_equal(result.acceleration_bias, [0])


def test_ground_primitives_have_no_columns_and_zero_derivatives():
    _, fixed, _, _, layout, q, q_dot = _fixture()
    context = GeometryEvaluation(layout, q, q_dot)
    cases = [
        (context.point(fixed), [2, -3]),
        (context.direction(fixed.body, (0, -2)), [0, -1]),
        (context.orientation(fixed.body), [0]),
    ]
    for result, expected in cases:
        np.testing.assert_array_equal(result.value, expected)
        assert result.columns is None
        assert result.jacobian.shape == (len(expected), 0)
        np.testing.assert_array_equal(result.velocity, np.zeros(len(expected)))
        np.testing.assert_array_equal(result.acceleration_bias, np.zeros(len(expected)))


def test_ground_only_layout_accepts_empty_coordinate_states():
    m = Mechanism()
    point = m.ground.add_point("G", (4, 5))
    layout = GeometryLayout(m, ())
    result = GeometryEvaluation(layout, [], []).point(point)
    assert layout.coordinate_count == 0
    np.testing.assert_array_equal(result.value, [4, 5])
    assert result.jacobian.shape == (2, 0)
    np.testing.assert_array_equal(result.velocity, [0, 0])


def test_position_only_context_exposes_no_differential_rates():
    _, fixed, p, _, layout, q, _ = _fixture()
    context = GeometryEvaluation(layout, q)
    for body, point in ((fixed.body, fixed), (p.body, p)):
        for result in (context.point(point), context.direction(body, (1, 2)), context.orientation(body)):
            assert result.velocity is None
            assert result.acceleration_bias is None


def test_zero_rates_give_zero_velocity_and_bias():
    _, _, p, _, layout, q, _ = _fixture()
    context = GeometryEvaluation(layout, q, np.zeros(6))
    for result in (context.point(p), context.direction(p.body, (1, 2)), context.orientation(p.body)):
        np.testing.assert_array_equal(result.velocity, np.zeros(result.value.size))
        np.testing.assert_array_equal(result.acceleration_bias, np.zeros(result.value.size))


def test_context_owns_input_snapshots_and_returns_independent_arrays():
    _, _, p, _, layout, q, q_dot = _fixture()
    context = GeometryEvaluation(layout, q, q_dot)
    original = context.point(p)
    other = context.point(p)
    q[:] = 99
    q_dot[:] = -99
    other.value[:] = -10
    other.jacobian[:] = -10
    other.velocity[:] = -10
    other.acceleration_bias[:] = -10
    fresh = context.point(p)
    for name in ("value", "jacobian", "velocity", "acceleration_bias"):
        np.testing.assert_array_equal(getattr(original, name), getattr(fresh, name))


def test_context_validates_exact_state_shape_and_finite_values():
    _, _, _, _, layout, q, q_dot = _fixture()
    for bad in (q[:-1], q.reshape(2, 3)):
        with np.testing.assert_raises_regex(ValueError, "q must have shape"):
            GeometryEvaluation(layout, bad)
        with np.testing.assert_raises_regex(ValueError, "q_dot must have shape"):
            GeometryEvaluation(layout, q, bad)
    for bad in (q * np.nan, q * np.inf):
        with np.testing.assert_raises_regex(ValueError, "q must contain only finite"):
            GeometryEvaluation(layout, bad)
        with np.testing.assert_raises_regex(ValueError, "q_dot must contain only finite"):
            GeometryEvaluation(layout, q, bad)


def test_direction_rejects_invalid_axes():
    _, _, p, _, layout, q, _ = _fixture()
    context = GeometryEvaluation(layout, q)
    for axis in ((0, 0), (1, 2, 3), (np.inf, 1)):
        with np.testing.assert_raises(ValueError):
            context.direction(p.body, axis)


def test_point_derivatives_against_finite_differences():
    _, fixed, p, r, layout, q, q_dot = _fixture()
    for point in (fixed, p, r):
        _assert_differential_matches(layout, q, q_dot, lambda ctx: ctx.point(point))


def test_direction_derivatives_against_finite_differences():
    _, fixed, p, r, layout, q, q_dot = _fixture()
    for body in (fixed.body, p.body, r.body):
        _assert_differential_matches(layout, q, q_dot, lambda ctx: ctx.direction(body, (0.3, -0.8)))


def test_orientation_derivatives_against_finite_differences():
    _, fixed, p, r, layout, q, q_dot = _fixture()
    for body in (fixed.body, p.body, r.body):
        _assert_differential_matches(layout, q, q_dot, lambda ctx: ctx.orientation(body))


def test_local_blocks_can_be_accumulated_for_two_points_on_same_body():
    _, _, p, _, layout, q, q_dot = _fixture()
    other = p.body.add_point("other", (-0.4, 0.2))
    ctx = GeometryEvaluation(layout, q, q_dot)
    a, b = ctx.point(p), ctx.point(other)
    jacobian = np.zeros((2, layout.coordinate_count))
    jacobian[:, b.columns] += b.jacobian
    jacobian[:, a.columns] -= a.jacobian
    np.testing.assert_allclose(jacobian[:, 3:5], 0.0)
    np.testing.assert_allclose(jacobian @ q_dot, b.velocity - a.velocity)
    step = 1e-5
    plus = GeometryEvaluation(layout, q + step * q_dot, q_dot)
    minus = GeometryEvaluation(layout, q - step * q_dot, q_dot)
    numerical = ((plus.point(other).velocity - plus.point(p).velocity)
                 - (minus.point(other).velocity - minus.point(p).velocity)) / (2 * step)
    np.testing.assert_allclose(b.acceleration_bias - a.acceleration_bias, numerical, atol=2e-8)


def test_geometry_respects_length_scaling():
    m = Mechanism()
    a = m.add_link("a")
    p = a.add_point("p", (0.2, -0.7))
    p_mm = a.add_point("p_mm", (200, -700))
    layout = GeometryLayout(m, m.links)
    q = np.array([0.6, -0.3, 0.9])
    q_dot = np.array([0.8, -0.6, 0.4])
    scale = np.array([1000, 1000, 1])
    metres = GeometryEvaluation(layout, q, q_dot).point(p)
    mm = GeometryEvaluation(layout, scale * q, scale * q_dot).point(p_mm)
    for name in ("value", "velocity", "acceleration_bias"):
        np.testing.assert_allclose(getattr(mm, name), 1000 * getattr(metres, name))
    np.testing.assert_allclose(mm.jacobian * scale, 1000 * metres.jacobian)
