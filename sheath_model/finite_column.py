"""Collisionless floating sheath with a fixed inlet in a finite 0 V column."""

from dataclasses import dataclass
import math

import numpy as np

from . import _fixed_native
from .branch import BinnedEmission, FixedReservoir, MaxwellianEmission


@dataclass(frozen=True)
class FiniteColumnSolution:
    branch: str
    z_m: np.ndarray
    potential_v: np.ndarray
    field_v_m: np.ndarray
    escaping_flux_m2_s: float
    minimum_height_m: float
    monotone_max_height_m: float


def solve_finite_column(reservoir: FixedReservoir, emission: MaxwellianEmission | BinnedEmission, height_m: float,
                        *, branch: str | None = None, points: int = 2049, order: int = 80) -> FiniteColumnSolution:
    """Solve B, A, or C at fixed inlet VDF and upper potential 0 V.

    The upper field is free and the wall current is zero. Specify A, B or C to
    search that branch independently. With no branch specified, search the
    monotone branch (C when every emitted electron escapes at 0 V, else B)
    followed by the turning branch when the monotone length cannot reach the
    given height. A finite search gives no uniqueness claim.
    """
    if branch not in (None, "A", "B", "C") or not math.isfinite(height_m) or height_m <= 0:
        raise ValueError("use a positive finite height and branch A, B, C, or None")
    if (points < 129 or order < 24 or not isinstance(emission, (MaxwellianEmission, BinnedEmission))
            or not emission.flux_above(0.0) > 0):
        raise ValueError("use positive Maxwellian or binned emission, at least 129 points and quadrature order >= 24")
    return _fixed_native.column(reservoir, emission, height_m, branch, points, order)
