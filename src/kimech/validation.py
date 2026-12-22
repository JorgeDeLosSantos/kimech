"""Structural mobility and consistency validation."""

from __future__ import annotations

from dataclasses import dataclass

from ._constraint_references import constraint_references, validate_references
from ._evaluators import constraint_evaluator
from .model import Ground, Link, Mechanism


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Lightweight structural validation result."""

    mobility: int
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Whether no structural errors were found."""
        return not self.errors


def _structural_equation_count(mechanism: Mechanism) -> int:
    return sum(
        len(constraint_evaluator(constraint).dimensions)
        for constraint in mechanism.constraints
    )


def structural_mobility(mechanism: Mechanism) -> int:
    """Return nominal mobility, not the numerical nullity at a configuration.

    Subtract the total number of permanent scalar equations from the number
    of planar generalized coordinates. Redundancy and singular geometry are
    not accounted for by this count.
    """
    if not isinstance(mechanism, Mechanism):
        raise TypeError("mechanism must be a Mechanism")
    return mechanism.coordinate_count - mechanism.constraint_equation_count


def validate_mechanism(mechanism: Mechanism) -> ValidationReport:
    """Validate structural consistency without attempting numerical solution."""
    if not isinstance(mechanism, Mechanism):
        raise TypeError("mechanism must be a Mechanism")

    errors: list[str] = []
    warnings: list[str] = []
    links = mechanism.links
    constraints = mechanism.constraints
    equation_count = 0

    if not links:
        warnings.append("mechanism has no mobile links")

    known_bodies: set[Link | Ground] = {mechanism.ground, *links}
    adjacency: dict[Link | Ground, set[Link | Ground]] = {
        body: set() for body in known_bodies
    }

    seen: set[int] = set()
    for index, constraint in enumerate(constraints):
        try:
            equation_count += len(constraint_evaluator(constraint).dimensions)
            if id(constraint) in seen:
                raise ValueError("duplicate constraint identity")
            seen.add(id(constraint))
            references = constraint_references(constraint)
            validate_references(mechanism, links, constraints, references)
        except (TypeError, ValueError) as error:
            errors.append(f"constraint at index {index}: {error}")
            continue

        # A constraint may depend on more than two bodies. Connecting them in
        # this private dependency graph says nothing about independent DOFs.
        bodies = references.bodies
        for body in bodies:
            adjacency[body].update(other for other in bodies if other is not body)

    mobility = 3 * len(links) - equation_count
    reachable = _reachable_from_ground(mechanism.ground, adjacency)
    disconnected = [link.name for link in links if link not in reachable]
    if disconnected:
        names = ", ".join(repr(name) for name in disconnected)
        errors.append(f"mobile links disconnected from ground: {names}")

    if mobility < 0:
        warnings.append(
            "structural mobility estimate is negative; redundant constraints "
            "or an overconstrained topology may be present"
        )

    return ValidationReport(
        mobility=mobility,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _reachable_from_ground(
    ground: Ground,
    adjacency: dict[Link | Ground, set[Link | Ground]],
) -> set[Link | Ground]:
    reachable: set[Link | Ground] = set()
    pending: list[Link | Ground] = [ground]

    while pending:
        body = pending.pop()
        if body in reachable:
            continue
        reachable.add(body)
        pending.extend(adjacency.get(body, ()))

    return reachable
