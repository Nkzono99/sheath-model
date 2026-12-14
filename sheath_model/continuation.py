"""Predictor/corrector continuation in dimensionless solution coordinates."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ContinuationOptions:
    """parameter follows the input path; arclength can follow its simple folds.

    Steps use a path parameter running from 0 to 1 (arclength also includes
    solution coordinates). A root jump exceeding max_root_distance is retried
    with a smaller step. These finite controls do not prove branch completeness.
    """
    method: str = "parameter"
    initial_step: float = .25
    min_step: float = 1e-4
    max_step: float = .5
    max_steps: int = 128
    max_root_distance: float = .75

    def __post_init__(self):
        if self.method not in {"parameter", "arclength"}:
            raise ValueError("continuation method must be parameter or arclength")
        values = (self.min_step, self.initial_step, self.max_step, self.max_root_distance)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("continuation step sizes and root distance must be finite and positive")
        if not self.min_step <= self.initial_step <= self.max_step:
            raise ValueError("require min_step <= initial_step <= max_step")
        if not isinstance(self.max_steps, int) or isinstance(self.max_steps, bool) or self.max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
