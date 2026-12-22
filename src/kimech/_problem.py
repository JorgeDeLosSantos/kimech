"""Private prepared kinematic problem, reusable across evaluation samples."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._assembly import EquationLayout
from ._constraints import _equations, _finite_driver_sample, _validate_snapshots
from ._drivers import normalize_drivers
from ._geometry_context import GeometryEvaluation, GeometryLayout
from ._scaling import NumericalScaling, build_numerical_scaling
from .driver import KinematicDriver
from .joints import PrismaticJoint, RevoluteJoint
from .model import Link, Mechanism

_Joint = RevoluteJoint | PrismaticJoint


@dataclass(frozen=True, slots=True)
class PreparedProblem:
    """Fixed body/equation order and scaling; states are supplied per call.

    The current permanent snapshot contains R/P joints. Preparation does not
    assert solvability or impose a square system; those are solver concerns.
    """

    links: tuple[Link, ...]
    constraints: tuple[_Joint, ...]
    drivers: tuple[KinematicDriver, ...]
    geometry: GeometryLayout
    equations: EquationLayout
    scaling: NumericalScaling

    @property
    def coordinate_count(self) -> int:
        return self.geometry.coordinate_count

    @property
    def equation_count(self) -> int:
        return self.equations.equation_count

    @property
    def permanent_row_count(self) -> int:
        return self.equations.permanent_row_count

    def _targets(self, sample: object, *, name: str) -> np.ndarray:
        values = _finite_driver_sample(sample, len(self.drivers), name=name)
        return self.equations.targets(values)

    def residual(self, q: np.ndarray, driver_values: object) -> np.ndarray:
        context = GeometryEvaluation(self.geometry, q)
        return self.equations.value(context) - self._targets(
            driver_values, name="driver_values"
        )

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        return self.equations.jacobian(GeometryEvaluation(self.geometry, q))

    def velocity_rhs(self, driver_velocities: object) -> np.ndarray:
        return self._targets(driver_velocities, name="driver_velocity")

    def acceleration_rhs(
        self, q: np.ndarray, q_dot: np.ndarray, driver_accelerations: object,
    ) -> np.ndarray:
        context = GeometryEvaluation(self.geometry, q, q_dot)
        return self._targets(
            driver_accelerations, name="driver_acceleration"
        ) - self.equations.acceleration_bias(context)


def prepare_problem(
    mechanism: Mechanism,
    links: tuple[Link, ...],
    constraints: tuple[_Joint, ...],
    drivers: KinematicDriver | Sequence[KinematicDriver],
) -> PreparedProblem:
    """Prepare an explicit ordered snapshot without consulting future additions."""
    _validate_snapshots(mechanism, links, constraints)
    selected = normalize_drivers(drivers)
    if len({id(constraint) for constraint in constraints}) != len(constraints):
        raise ValueError("constraints snapshot must not contain duplicates")
    for driver in selected:
        if not any(driver.joint is constraint for constraint in constraints):
            raise ValueError("driver joint must be included in the constraints snapshot")

    geometry = GeometryLayout(mechanism, links)
    equations = _equations(constraints, selected)
    scaling = build_numerical_scaling(
        mechanism, links, constraints, selected,
        equation_dimensions=equations.dimensions,
    )
    return PreparedProblem(links, constraints, selected, geometry, equations, scaling)
