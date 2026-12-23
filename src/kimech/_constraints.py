"""Private constraint equations and analytical differential contributions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._assembly import EquationLayout
from ._constraint_references import constraint_references, validate_references
from .constraints import Constraint
from ._evaluators import constraint_evaluator, coordinate_evaluator
from ._geometry_context import GeometryEvaluation, GeometryLayout
from .driver import KinematicDriver
from ._drivers import normalize_drivers
from .joints import PrismaticJoint, RevoluteJoint
from .model import Ground, Link, Mechanism

_Joint = RevoluteJoint | PrismaticJoint
_Body = Link | Ground


def _context(mechanism, links, q, q_dot=None) -> GeometryEvaluation:
    return GeometryEvaluation(GeometryLayout(mechanism, links), q, q_dot)


def _equations(constraints, drivers) -> EquationLayout:
    return EquationLayout(
        tuple(constraint_evaluator(constraint) for constraint in constraints),
        tuple(coordinate_evaluator(driver.joint) for driver in drivers),
    )


def joint_residual(
    mechanism: Mechanism, links: tuple[Link, ...], joint: _Joint, q: np.ndarray,
) -> np.ndarray:
    """Evaluate the permanent equations contributed by one joint."""
    coordinates = _validate_context(mechanism, links, joint, q)
    return constraint_evaluator(joint).value(_context(mechanism, links, coordinates))


def joint_jacobian(
    mechanism: Mechanism, links: tuple[Link, ...], joint: _Joint, q: np.ndarray,
) -> np.ndarray:
    coordinates = _validate_context(mechanism, links, joint, q)
    return constraint_evaluator(joint).jacobian(_context(mechanism, links, coordinates))


def joint_acceleration_bias(
    mechanism: Mechanism, links: tuple[Link, ...], joint: _Joint,
    q: np.ndarray, q_dot: np.ndarray,
) -> np.ndarray:
    coordinates = _validate_context(mechanism, links, joint, q)
    velocities = _finite_state(q_dot, len(links), name="q_dot")
    return constraint_evaluator(joint).acceleration_bias(
        _context(mechanism, links, coordinates, velocities)
    )


def driver_residual(
    mechanism: Mechanism, links: tuple[Link, ...], joint: _Joint,
    q: np.ndarray, value: float,
) -> np.ndarray:
    coordinates = _validate_context(mechanism, links, joint, q)
    target = _finite_scalar(value, name="input_value")
    return coordinate_evaluator(joint).value(
        _context(mechanism, links, coordinates)
    ) - target


def driver_jacobian(
    mechanism: Mechanism, links: tuple[Link, ...], joint: _Joint, q: np.ndarray,
) -> np.ndarray:
    coordinates = _validate_context(mechanism, links, joint, q)
    return coordinate_evaluator(joint).jacobian(_context(mechanism, links, coordinates))


def driver_acceleration_bias(
    mechanism: Mechanism, links: tuple[Link, ...], joint: _Joint,
    q: np.ndarray, q_dot: np.ndarray,
) -> float:
    coordinates = _validate_context(mechanism, links, joint, q)
    velocities = _finite_state(q_dot, len(links), name="q_dot")
    return float(coordinate_evaluator(joint).acceleration_bias(
        _context(mechanism, links, coordinates, velocities)
    )[0])


def residual(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[_Joint, ...],
    drivers: KinematicDriver | Sequence[KinematicDriver],
    q: np.ndarray,
    driver_values: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Stack permanent equations followed by ordered prescribed coordinates."""
    coordinates, selected_drivers, values = _validate_prescriptions(
        mechanism, links, joints, drivers, q, driver_values
    )
    equations = _equations(joints, selected_drivers)
    return equations.value(_context(mechanism, links, coordinates)) - equations.targets(values)


def jacobian(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[_Joint, ...],
    drivers: KinematicDriver | Sequence[KinematicDriver],
    q: np.ndarray,
    driver_values: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    coordinates, selected_drivers, _ = _validate_prescriptions(
        mechanism, links, joints, drivers, q, driver_values
    )
    equations = _equations(joints, selected_drivers)
    return equations.jacobian(_context(mechanism, links, coordinates))


def _validate_prescriptions(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[_Joint, ...],
    drivers: KinematicDriver | Sequence[KinematicDriver],
    q: object,
    driver_values: object,
) -> tuple[np.ndarray, tuple[KinematicDriver, ...], np.ndarray]:
    """Validate one aligned sample for a set of prescribed coordinates."""
    _validate_snapshots(mechanism, links, joints)
    selected_drivers = normalize_drivers(drivers)
    for driver in selected_drivers:
        if not any(driver.joint is joint for joint in joints):
            raise ValueError("driver joint must be included in the joints snapshot")
    coordinates = _finite_coordinates(q, len(links))
    values = _finite_driver_sample(
        driver_values, len(selected_drivers), name="driver_values"
    )
    return coordinates, selected_drivers, values


def acceleration_rhs(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[_Joint, ...],
    drivers: KinematicDriver | Sequence[KinematicDriver],
    q: np.ndarray,
    q_dot: np.ndarray,
    driver_values: float | Sequence[float] | np.ndarray,
    driver_accelerations: float | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Assemble J(q) q_ddot = [-joint_bias, prescribed_accelerations - driver_bias].

    The order of the final rows matches the supplied driver order, including
    when the single-driver scalar API is used.
    """
    coordinates, selected_drivers, _ = _validate_prescriptions(
        mechanism, links, joints, drivers, q, driver_values
    )
    velocities = _finite_state(q_dot, len(links), name="q_dot")
    prescribed = _finite_driver_sample(
        driver_accelerations, len(selected_drivers), name="driver_acceleration"
    )
    equations = _equations(joints, selected_drivers)
    context = _context(mechanism, links, coordinates, velocities)
    return equations.targets(prescribed) - equations.acceleration_bias(context)


def _finite_driver_sample(
    value: object, count: int, *, name: str
) -> np.ndarray:
    """Validate an ordered set of input values at one requested sample."""
    try:
        values = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric") from error
    if values.ndim == 0 and count == 1:
        values = values.reshape(1)
    if values.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},)")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values.copy()


def _validate_system(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joints: tuple[_Joint, ...],
    driver: KinematicDriver,
    q: object,
    driver_value: object,
) -> tuple[np.ndarray, float]:
    _validate_snapshots(mechanism, links, joints)
    if not isinstance(driver, KinematicDriver):
        raise TypeError("driver must be a KinematicDriver")
    if not any(driver.joint is joint for joint in joints):
        raise ValueError("driver joint must be included in the joints snapshot")
    coordinates = _finite_coordinates(q, len(links))
    value = _finite_scalar(driver_value, name="driver_value")
    return coordinates, value


def _validate_context(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joint: object,
    q: object,
) -> np.ndarray:
    _validate_mechanism_and_links(mechanism, links)
    _validate_joint_bodies(mechanism, links, joint)
    return _finite_coordinates(q, len(links))


def _validate_snapshots(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    constraints: tuple[Constraint, ...],
) -> None:
    _validate_mechanism_and_links(mechanism, links)
    if not isinstance(constraints, tuple):
        raise TypeError("constraints must be a tuple snapshot")
    registered = mechanism.constraints
    seen: set[int] = set()
    for constraint in constraints:
        if id(constraint) in seen:
            raise ValueError("constraints snapshot must not contain duplicates")
        seen.add(id(constraint))
        references = constraint_references(constraint)
        validate_references(mechanism, links, constraints, references)
        if not any(constraint is owned for owned in registered):
            raise ValueError("constraint in snapshot does not belong to this mechanism")


def _validate_mechanism_and_links(
    mechanism: object, links: object
) -> None:
    if not isinstance(mechanism, Mechanism):
        raise TypeError("mechanism must be a Mechanism")
    if not isinstance(links, tuple):
        raise TypeError("links must be a tuple snapshot")
    seen: set[int] = set()
    for link in links:
        if not isinstance(link, Link):
            raise TypeError("links must contain only Link objects")
        if link.mechanism is not mechanism or not any(link is owned for owned in mechanism.links):
            raise ValueError("link does not belong to this mechanism")
        if id(link) in seen:
            raise ValueError("links snapshot must not contain duplicates")
        seen.add(id(link))


def _validate_joint_bodies(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    joint: object,
) -> None:
    if not isinstance(joint, (RevoluteJoint, PrismaticJoint)):
        raise TypeError("joint must be a RevoluteJoint or PrismaticJoint")
    _body_index(mechanism, links, joint.point_a.body)
    _body_index(mechanism, links, joint.point_b.body)


def _finite_coordinates(value: object, link_count: int) -> np.ndarray:
    return _finite_state(value, link_count, name="q")


def _finite_state(value: object, link_count: int, *, name: str) -> np.ndarray:
    try:
        state = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric") from error
    expected_shape = (3 * link_count,)
    if state.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"{name} must contain only finite values")
    return state


def _finite_scalar(value: object, *, name: str) -> float:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a numeric scalar") from error
    if array.shape != ():
        raise ValueError(f"{name} must be a scalar")
    result = float(array)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _body_index(
    mechanism: Mechanism, links: tuple[Link, ...], body: _Body
) -> int | None:
    if body is mechanism.ground:
        return None
    for index, link in enumerate(links):
        if body is link:
            return index
    raise ValueError("joint body does not belong to the links snapshot or ground")
