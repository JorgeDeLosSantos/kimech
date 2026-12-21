"""Private equation-row layout and deterministic dense assembly."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._evaluators import EquationDimension, Evaluator
from ._geometry_context import GeometryEvaluation


@dataclass(frozen=True, slots=True)
class EquationBlock:
    evaluator: Evaluator
    rows: slice


class EquationLayout:
    """Permanent equation blocks followed by scalar prescribed coordinates.

    Row counts come exclusively from evaluator dimensions. No numerical scaling
    or solver/driver history is stored here.
    """

    __slots__ = ("_blocks", "_dimensions", "_permanent_row_count")

    def __init__(
        self, permanent: Sequence[Evaluator], coordinates: Sequence[Evaluator],
    ) -> None:
        blocks = []
        dimensions = []
        for evaluator in permanent:
            start = len(dimensions)
            dimensions.extend(evaluator.dimensions)
            blocks.append(EquationBlock(evaluator, slice(start, len(dimensions))))
        permanent_rows = len(dimensions)
        for evaluator in coordinates:
            if len(evaluator.dimensions) != 1:
                raise ValueError("prescribed coordinate evaluator must have one equation")
            start = len(dimensions)
            dimensions.extend(evaluator.dimensions)
            blocks.append(EquationBlock(evaluator, slice(start, len(dimensions))))
        self._blocks = tuple(blocks)
        self._dimensions = tuple(dimensions)
        self._permanent_row_count = permanent_rows

    @property
    def blocks(self) -> tuple[EquationBlock, ...]:
        return self._blocks

    @property
    def dimensions(self) -> tuple[EquationDimension, ...]:
        return self._dimensions

    @property
    def equation_count(self) -> int:
        return len(self.dimensions)

    @property
    def permanent_row_count(self) -> int:
        return self._permanent_row_count

    def value(self, context: GeometryEvaluation) -> np.ndarray:
        result = np.empty(self.equation_count)
        for block in self.blocks:
            values = block.evaluator.value(context)
            _check_shape(values, result[block.rows].shape, "value")
            result[block.rows] = values
        return result

    def jacobian(self, context: GeometryEvaluation) -> np.ndarray:
        result = np.empty((self.equation_count, context.coordinate_count))
        for block in self.blocks:
            values = block.evaluator.jacobian(context)
            _check_shape(values, result[block.rows].shape, "Jacobian")
            result[block.rows] = values
        return result

    def acceleration_bias(self, context: GeometryEvaluation) -> np.ndarray:
        result = np.empty(self.equation_count)
        for block in self.blocks:
            values = block.evaluator.acceleration_bias(context)
            _check_shape(values, result[block.rows].shape, "acceleration bias")
            result[block.rows] = values
        return result

    def targets(self, prescribed: np.ndarray) -> np.ndarray:
        """Zero permanent targets followed by the supplied driver sample."""
        prescribed = np.asarray(prescribed, dtype=float)
        count = self.equation_count - self.permanent_row_count
        if prescribed.shape != (count,):
            raise ValueError(f"prescribed targets must have shape ({count},)")
        result = np.zeros(self.equation_count)
        result[self.permanent_row_count:] = prescribed
        return result


def _check_shape(values: np.ndarray, expected: tuple[int, ...], name: str) -> None:
    if values.shape != expected:
        raise ValueError(f"evaluator {name} must have shape {expected}, got {values.shape}")
