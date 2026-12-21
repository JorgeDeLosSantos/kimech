"""Public semantic base for permanent kinematic constraints."""

from __future__ import annotations


class Constraint:
    """Permanent ideal kinematic relation between mechanism entities.

    Concrete supported constraints define their own immutable parameters.
    The base class has no numerical evaluation or registration behavior.
    """

    __slots__ = ()

    name: str | None
