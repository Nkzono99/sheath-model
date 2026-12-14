"""Numerical orchestration for independent fixed-entry and Zhao sheath inputs."""
from dataclasses import dataclass, replace
from .params import FixedEntryParams, ZhaoParams
from .search import SearchOptions, SearchFailure
from .continuation import ContinuationOptions
from .atlas import EquilibriumAtlas, AtlasOptions
from .results import EquilibriumResult, CandidateSet, ProfileOptions, SheathProfile
from . import _zhao_native


@dataclass(frozen=True)
class SheathSolver:
    """Reusable configuration, with physical conditions passed to each call.

    Queries read the atlas without changing it or retaining the last root.
    Python supports Maxwell-source J=0; Fortran also supports prescribed fields.
    """
    search: SearchOptions = SearchOptions()
    profile: ProfileOptions = ProfileOptions()
    continuation: ContinuationOptions = ContinuationOptions()
    equilibrium_atlas: EquilibriumAtlas | None = None

    def __post_init__(self):
        for name, kind in (('search', SearchOptions), ('profile', ProfileOptions),
                           ('continuation', ContinuationOptions), ('equilibrium_atlas', EquilibriumAtlas)):
            value = getattr(self, name)
            if name == 'equilibrium_atlas' and value is None:
                continue
            if not isinstance(value, kind):
                raise TypeError(f'{name} must be {kind.__name__}')

    def solve_equilibrium(self, inputs: FixedEntryParams | ZhaoParams, *, branch='auto',
                          initial_guess: EquilibriumResult | None = None) -> EquilibriumResult:
        """First connecting root; an explicit previous result supplements starts."""
        if initial_guess is not None and not isinstance(initial_guess, EquilibriumResult):
            raise TypeError('initial_guess must be EquilibriumResult')
        return _zhao_native.solve(self, inputs, branch, initial_guess)

    def solve_equilibrium_candidates(self, inputs: FixedEntryParams | ZhaoParams, *, branch='auto',
                                     deflation=True, max_roots=16) -> CandidateSet:
        """Located admissible roots; finite per-branch budgets do not prove completeness."""
        if not isinstance(max_roots, int) or isinstance(max_roots, bool) or max_roots < 1:
            raise ValueError('max_roots must be a positive integer')
        return _zhao_native.solve(self, inputs, branch, deflation=deflation, max_roots=max_roots)

    def build_profile(self, equilibrium: EquilibriumResult) -> SheathProfile:
        """Reconstruct an existing root without running another root search."""
        if not isinstance(equilibrium, EquilibriumResult):
            raise TypeError('equilibrium must be EquilibriumResult')
        return _zhao_native.build_profile(self, equilibrium)

    def solve_profile(self, inputs: FixedEntryParams | ZhaoParams, *, branch='auto',
                      initial_guess: EquilibriumResult | None = None) -> SheathProfile:
        return self.build_profile(self.solve_equilibrium(inputs, branch=branch, initial_guess=initial_guess))

    def build_equilibrium_atlas(self, parameters, *, branches=('A', 'B', 'C'), options=None,
                                deflation=False) -> EquilibriumAtlas:
        """Build a new map, retrying holes using later neighbors; attached map is unchanged."""
        atlas = EquilibriumAtlas(options=options if options is not None else AtlasOptions())
        worker = replace(self, equilibrium_atlas=atlas)
        if not isinstance(deflation, bool):
            raise ValueError('deflation must be a bool')
        branches = tuple(branches)
        if not branches or any(branch not in {'A', 'B', 'C'} for branch in branches):
            raise ValueError('branches must contain A/B/C')
        inputs = tuple(parameters)
        pending = [(index, branch) for index in range(len(inputs)) for branch in branches]
        records = {}
        for _ in range(len(pending)+1):
            size_before = len(atlas.points)
            failed = []
            for index, branch in pending:
                try:
                    if deflation:
                        found = worker.solve_equilibrium_candidates(inputs[index], branch=branch)
                        if not found.candidates:
                            raise SearchFailure('finite search found no admissible root', found.diagnostics)
                        results, diagnostics = found.candidates, found.diagnostics
                    else:
                        result = worker.solve_equilibrium(inputs[index], branch=branch)
                        results, diagnostics = (result,), result.diagnostics
                    for result in results:
                        atlas.add(result, search=self.search)
                    status = 'accepted'
                except SearchFailure as exc:
                    diagnostics = exc.diagnostics
                    status = 'excluded' if diagnostics.excluded['ABC'.index(branch)] else 'unresolved'
                    if status == 'unresolved':
                        failed.append((index, branch))
                if (index, branch) in records:
                    diagnostics.include(records[index, branch]['diagnostics'])
                records[index, branch] = dict(index=index, branch=branch, status=status, diagnostics=diagnostics)
            if not failed or len(atlas.points) == size_before:
                break
            pending = failed
        atlas.attempts = [records[index, branch] for index in range(len(inputs)) for branch in branches]
        return atlas
