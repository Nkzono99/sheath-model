"""Branch-separated equilibrium tables used only to initialize exact solves."""
from dataclasses import dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class AtlasOptions:
    neighbors: int = 8
    max_distance: float = 1.
    interpolate: bool = True
    component_distance: float = .75

    def __post_init__(self):
        if not isinstance(self.neighbors, int) or isinstance(self.neighbors, bool) or self.neighbors < 1:
            raise ValueError("neighbors must be a positive integer")
        if not math.isfinite(self.max_distance) or self.max_distance <= 0:
            raise ValueError("max_distance must be finite and positive")
        if not math.isfinite(self.component_distance) or self.component_distance <= 0:
            raise ValueError("component_distance must be finite and positive")
        if not isinstance(self.interpolate, bool):
            raise ValueError("interpolate must be a bool")


def parameter_key(p):
    """Maxwell-source physics in six dimensionless coordinates.

    log(Te/Tpe), asinh(ue/vthe), log(ui/vthpe), log(mi/me),
    log1p(pressure_factor*Ti/Tpe), log1p(npe/ni).
    """
    from .solver import SheathSolver
    from ._zhao_native import atlas_query
    return atlas_query(SheathSolver(), p, "*")["key"]


def params_from_key(key, reference):
    """Reconstruct equivalent fixed-entry inputs using the query's SI scales."""
    from . import _zhao_native
    return _zhao_native.params_from_key(key, reference)


@dataclass(frozen=True)
class AtlasPoint:
    branch: str
    component: int
    key: tuple[float, ...]
    coordinates: tuple[float, ...]
    # Empty for Maxwellians. Fortran stores normalized bin edges and fractions.
    spectrum_shape: tuple[float, ...] = ()

    def __post_init__(self):
        if (self.branch not in {"A", "B", "C"} or not isinstance(self.component, int) or
                isinstance(self.component, bool) or self.component < 1):
            raise ValueError("invalid atlas branch/component")
        if len(self.key) != 6 or len(self.coordinates) != 3:
            raise ValueError("invalid atlas coordinate dimensions")
        if not all(math.isfinite(v) for v in (*self.key, *self.coordinates, *self.spectrum_shape)):
            raise ValueError("atlas coordinates must be finite")
        if min(self.key[4:]) < 0:
            raise ValueError("negative pressure/source coordinate")
        if self.branch != "A" and self.coordinates[2] != 0:
            raise ValueError("B/C atlas coordinates must have zero padding")


class EquilibriumAtlas:
    """Caller-owned table; an entry is a seed, never an accepted query solution.

    component labels nearby solution families inside an A/B/C type; automatic
    labels use proximity and are not a proof of connectivity. Local linear
    predictions never mix component labels. Blank regions mean that no
    root was stored, not that a root does not exist.
    """
    def __init__(self, points=(), *, options=None):
        self.options = options if options is not None else AtlasOptions()
        if not isinstance(self.options, AtlasOptions):
            raise TypeError("invalid atlas options")
        self._points = list(points)
        if not all(isinstance(point, AtlasPoint) for point in self._points):
            raise TypeError("points must be AtlasPoint objects")
        self.attempts = []

    @property
    def points(self):
        return tuple(self._points)

    def _query(self, params, branch):
        from .solver import SheathSolver
        from ._zhao_native import atlas_query
        return atlas_query(SheathSolver(equilibrium_atlas=self), params, branch)

    def neighbors(self, params, branch):
        indices = self._query(params, branch)["neighbors"]
        return [self._points[int(i)] for i in indices]

    def predictions(self, params, branch):
        """Return encoded predictions and raw neighbors, preserving components."""
        return list(self._query(params, branch)["predictions"].reshape(-1, 3))

    def add(self, result, *, component=None, search=None):
        """Store a root after checking its original equations and profile."""
        from .results import EquilibriumResult
        from .solver import SheathSolver
        from .search import SearchOptions
        from ._zhao_native import atlas_query
        if not isinstance(result, EquilibriumResult):
            raise TypeError("result must be EquilibriumResult")
        solver = SheathSolver(equilibrium_atlas=self, search=SearchOptions() if search is None else search)
        data = atlas_query(solver, result.inputs, result.branch, add=result, component=component)
        if "added" in data:
            row = data["added"]
            self._points.append(AtlasPoint(result.branch, int(row[0]), tuple(row[1:7]), tuple(row[7:])))

    def save(self, path):
        """Write the same versioned text format as the Fortran atlas."""
        lines = [f"SHEATH_EQUILIBRIUM_ATLAS 1 {len(self._points)}"]
        for point in self._points:
            values = (*point.key, *point.coordinates)
            lines.append(f"{point.branch} {point.component} {len(point.spectrum_shape)} "+
                         " ".join(format(value, ".17e") for value in values))
            if point.spectrum_shape:
                lines.append(" ".join(format(value, ".17e") for value in point.spectrum_shape))
        Path(path).write_text("\n".join(lines)+"\n", encoding="ascii")

    @classmethod
    def load(cls, path, *, options=None):
        lines = Path(path).read_text(encoding="ascii").splitlines()
        if not lines:
            raise ValueError("empty atlas")
        header = lines[0].split()
        if len(header) != 3 or header[:2] != ["SHEATH_EQUILIBRIUM_ATLAS", "1"]:
            raise ValueError("unsupported atlas format")
        count = int(header[2])
        if count < 0:
            raise ValueError("invalid atlas point count")
        points = []
        position = 1
        for _ in range(count):
            if position >= len(lines):
                raise ValueError("invalid atlas point count")
            fields = lines[position].split()
            position += 1
            if len(fields) != 12:
                raise ValueError("incomplete atlas point")
            shape_count = int(fields[2])
            if shape_count < 0:
                raise ValueError("invalid spectrum coordinate count")
            values = tuple(float(value) for value in fields[3:])
            shape = ()
            if shape_count:
                if position >= len(lines):
                    raise ValueError("missing spectrum shape")
                shape = tuple(float(value) for value in lines[position].split())
                position += 1
                if len(shape) != shape_count:
                    raise ValueError("invalid spectrum coordinate count")
            points.append(AtlasPoint(fields[0], int(fields[1]), values[:6], values[6:9], shape))
        if position != len(lines):
            raise ValueError("unexpected atlas records")
        return cls(points, options=options)
