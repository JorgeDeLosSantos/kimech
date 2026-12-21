"""Regression and contract tests for the generalized private assembly."""

import numpy as np

from kimech import KinematicDriver, Mechanism
from kimech._assembly import EquationLayout
from kimech._constraints import acceleration_rhs, jacobian, residual
from kimech._evaluators import EquationDimension, constraint_evaluator, coordinate_evaluator
from kimech._geometry_context import GeometryEvaluation, GeometryLayout


def _fixture():
    m = Mechanism()
    a, b = m.add_link("a"), m.add_link("b")
    g = m.ground.add_point("G", (0.2, -0.4))
    p = a.add_point("P", (0.8, -0.3))
    r = b.add_point("R", (-0.5, 0.7))
    j1 = m.revolute(g, p)
    j2 = m.prismatic(p, r, axis_a=(0.6, 0.8), axis_b=(-0.8, 0.6))
    links, joints = (b, a), (j2, j1)
    q = np.array([1.7, -0.5, -0.65, 0.2, 0.8, 0.43])
    q_dot = np.array([0.8, 0.2, -0.4, -0.3, 0.5, 1.2])
    drivers = (KinematicDriver(j2, position=0.3), KinematicDriver(j1, position=-0.4))
    return m, links, joints, drivers, q, q_dot


def test_equation_dimensions_and_order_for_mixed_joints_and_drivers():
    m, links, joints, drivers, q, q_dot = _fixture()
    equations = EquationLayout(
        [constraint_evaluator(j) for j in joints],
        [coordinate_evaluator(d.joint) for d in drivers],
    )
    length, angle = EquationDimension.LENGTH, EquationDimension.ANGLE
    assert equations.dimensions == (length, angle, length, length, length, angle)
    assert equations.equation_count == 6
    assert equations.permanent_row_count == 4
    assert tuple(b.rows for b in equations.blocks) == (
        slice(0, 2), slice(2, 4), slice(4, 5), slice(5, 6)
    )
    np.testing.assert_array_equal(equations.targets([0.3, -0.4]), [0, 0, 0, 0, 0.3, -0.4])
    context = GeometryEvaluation(GeometryLayout(m, links), q, q_dot)
    np.testing.assert_allclose(
        equations.value(context) - equations.targets([0.3, -0.4]),
        residual(m, links, joints, drivers, q, [0.3, -0.4]),
    )
    np.testing.assert_allclose(
        equations.jacobian(context), jacobian(m, links, joints, drivers, q, [0.3, -0.4])
    )
    np.testing.assert_allclose(
        equations.targets([-0.1, 0.2]) - equations.acceleration_bias(context),
        acceleration_rhs(m, links, joints, drivers, q, q_dot, [0.3, -0.4], [-0.1, 0.2]),
    )


def test_mixed_reference_matches_pre_migration_0_7_numeric_outputs():
    # Reference captured from the original 0.7 analytical kernel at this
    # off-manifold state, with reversed body/joint order and mixed drivers.
    m, links, joints, drivers, q, q_dot = _fixture()
    np.testing.assert_allclose(
        residual(m, links, joints, drivers, q, [0.3, -0.4]),
        [-0.7642100431838026, 0.4907963267948965, -0.8522338404686713,
         -1.2608069170409033, -0.6469086174334922, 0.8300000000000001],
        atol=1e-12, rtol=1e-12,
    )
    np.testing.assert_allclose(
        jacobian(m, links, joints, drivers, q, [0.3, -0.4]),
        [[-0.9772950811974346, 0.21188280786156238, 0.8457507763308293,
          0.9772950811974346, -0.21188280786156238, 0.10690861743349217],
         [0, 0, 1, 0, 0, -1],
         [0, 0, 0, -1, 0, 0.06080691704090313],
         [0, 0, 0, 0, -1, -0.8522338404686713],
         [0.21188280786156238, 0.9772950811974346, -0.15718022883238048,
          -0.21188280786156238, -0.9772950811974346, -1.5842100431838027],
         [0, 0, 0, 0, 0, 1]],
        atol=1e-12, rtol=1e-12,
    )
    np.testing.assert_allclose(
        acceleration_rhs(m, links, joints, drivers, q, q_dot, [0.3, -0.4], [-0.1, 0.2]),
        [-2.2495024516000375, 0, -1.2272167302748866, -0.08756196053890049, 3.425907096407853, 0.2],
        atol=1e-12, rtol=1e-12,
    )


def test_evaluator_jacobians_and_biases_match_independent_finite_differences():
    m, links, joints, _, q, q_dot = _fixture()
    g = m.ground["G"]
    p = m["a"]["P"]
    r = m["b"]["R"]
    # Exercise both orientations of ground-mobile and mobile-mobile joints.
    additional = [
        m.revolute(p, g), m.revolute(p, r),
        m.prismatic(g, r, axis_a=(1, 2), axis_b=(2, 1)),
        m.prismatic(r, g, axis_a=(-1, 2), axis_b=(2, -1)),
    ]
    layout = GeometryLayout(m, links)
    ctx = GeometryEvaluation(layout, q, q_dot)
    h = 1e-5
    for joint in (*joints, *additional):
        for evaluator in (constraint_evaluator(joint), coordinate_evaluator(joint)):
            columns = []
            for index in range(q.size):
                delta = np.zeros_like(q)
                delta[index] = h
                plus = evaluator.value(GeometryEvaluation(layout, q + delta))
                minus = evaluator.value(GeometryEvaluation(layout, q - delta))
                columns.append((plus - minus) / (2 * h))
            np.testing.assert_allclose(evaluator.jacobian(ctx), np.column_stack(columns), atol=1e-8)
            plus = evaluator.jacobian(GeometryEvaluation(layout, q + h * q_dot))
            minus = evaluator.jacobian(GeometryEvaluation(layout, q - h * q_dot))
            np.testing.assert_allclose(
                evaluator.acceleration_bias(ctx), ((plus - minus) @ q_dot) / (2 * h), atol=1e-8
            )


class _ExampleEvaluator:
    """Synthetic evaluator: the assembler must not assume two rows per relation."""

    def __init__(self, values, dimensions):
        self.values = np.asarray(values, dtype=float)
        self.dimensions = dimensions

    def value(self, context):
        return self.values

    def jacobian(self, context):
        return np.repeat(self.values[:, None], context.coordinate_count, axis=1)

    def acceleration_bias(self, context):
        return -self.values


def test_assembly_supports_variable_scalar_equation_counts():
    m, links, _, _, q, q_dot = _fixture()
    length, angle = EquationDimension.LENGTH, EquationDimension.ANGLE
    first = _ExampleEvaluator([1], (length,))
    second = _ExampleEvaluator([2, 3, 4], (angle, length, length))
    driver = _ExampleEvaluator([5], (angle,))
    layout = EquationLayout([first, second], [driver])
    ctx = GeometryEvaluation(GeometryLayout(m, links), q, q_dot)
    assert layout.equation_count == 5
    assert layout.permanent_row_count == 4
    assert [block.rows for block in layout.blocks] == [slice(0, 1), slice(1, 4), slice(4, 5)]
    np.testing.assert_array_equal(layout.value(ctx), [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(layout.jacobian(ctx), np.repeat(np.arange(1, 6)[:, None], 6, axis=1))
    np.testing.assert_array_equal(layout.acceleration_bias(ctx), [-1, -2, -3, -4, -5])
    np.testing.assert_array_equal(layout.targets([0.6]), [0, 0, 0, 0, 0.6])


def test_assembly_handles_empty_layout_and_no_prescribed_coordinates():
    m, links, joints, _, q, q_dot = _fixture()
    ctx = GeometryEvaluation(GeometryLayout(m, links), q, q_dot)
    layout = EquationLayout([], [])
    assert layout.value(ctx).shape == layout.acceleration_bias(ctx).shape == (0,)
    assert layout.jacobian(ctx).shape == (0, 6)
    assert layout.targets([]).shape == (0,)
    permanent_only = EquationLayout([constraint_evaluator(joints[0])], [])
    assert permanent_only.permanent_row_count == 2
    np.testing.assert_array_equal(permanent_only.targets([]), [0, 0])


def test_assembly_rejects_non_scalar_prescribed_evaluator_or_bad_target_shape():
    length = EquationDimension.LENGTH
    with np.testing.assert_raises_regex(ValueError, "one equation"):
        EquationLayout([], [_ExampleEvaluator([1, 2], (length, length))])
    layout = EquationLayout([], [_ExampleEvaluator([1], (length,))])
    with np.testing.assert_raises_regex(ValueError, "shape"):
        layout.targets([1, 2])

def test_assembly_does_not_broadcast_incorrect_evaluator_output_shapes():
    m, links, _, _, q, q_dot = _fixture()
    length = EquationDimension.LENGTH
    bad = _ExampleEvaluator([1], (length, length))
    layout = EquationLayout([bad], [])
    context = GeometryEvaluation(GeometryLayout(m, links), q, q_dot)
    for operation in (layout.value, layout.jacobian, layout.acceleration_bias):
        with np.testing.assert_raises_regex(ValueError, "evaluator .* must have shape"):
            operation(context)
