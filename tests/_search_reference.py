"""Reference algorithms for the synthetic residuals in test_search and test_atlas.

The native solvers have corresponding callback tests in test/test_numerics.f90 and test/test_atlas.f90.
"""
from dataclasses import replace
import math
import numpy as np


def solve_guarded_system(residual, start, options, diagnostics, k):
    """Newton/LM with central or domain-aware one-sided differences.

    Invalid callback states are None. Small steps and least-squares stationary
    points are never accepted without satisfying the equation residuals.
    """
    def evaluate(y):
        diagnostics.evaluations[k] += 1
        f = residual(y)
        if f is None or not np.all(np.isfinite(f)):
            return None
        return np.asarray(f, dtype=float)

    y = np.asarray(start, dtype=float).copy()
    f = evaluate(y)
    if f is None:
        return y, math.inf, False
    norm = float(np.max(np.abs(f)))

    def accept(direction):
        for backtrack in range(options.max_backtracks):
            trial = y + (0.5**backtrack)*direction
            ft = evaluate(trial)
            if ft is not None and np.max(np.abs(ft)) < norm:
                return trial, ft
        return None

    for iteration in range(options.max_iterations+1):
        diagnostics.best_residual[k] = min(diagnostics.best_residual[k], norm)
        if norm <= options.residual_tolerance:
            return y, norm, True
        if iteration == options.max_iterations:
            break
        jac = np.empty((len(y), len(y)))
        for column in range(len(y)):
            h = np.finfo(float).eps**(1/3)*max(1., abs(y[column]))
            yp, ym = y.copy(), y.copy()
            yp[column] += h
            ym[column] -= h
            fp, fm = evaluate(yp), evaluate(ym)
            if fp is not None and fm is not None:
                jac[:, column] = (fp-fm)/(2*h)
            elif fp is not None:
                jac[:, column] = (fp-f)/h
            elif fm is not None:
                jac[:, column] = (f-fm)/h
            else:
                return y, norm, False
        accepted = None
        if options.method != "lm":
            try:
                accepted = accept(np.linalg.solve(jac, -f))
            except np.linalg.LinAlgError:
                pass
        if options.method == "lm" or (options.method == "auto" and accepted is None):
            normal = jac.T@jac
            diagonal = np.maximum(np.diag(normal), 1e-12)
            damping = 1e-3
            for _ in range(options.max_backtracks):
                try:
                    direction = np.linalg.solve(normal+damping*np.diag(diagonal), -jac.T@f)
                    accepted = accept(direction)
                except np.linalg.LinAlgError:
                    pass
                if accepted is not None:
                    diagnostics.lm_steps[k] += 1
                    break
                damping *= 10
        if accepted is None:
            break
        y, f = accepted
        norm = float(np.max(np.abs(f)))
        diagnostics.iterations[k] += 1
    diagnostics.best_residual[k] = min(diagnostics.best_residual[k], norm)
    return y, norm, False


def continue_guarded_system(residual, start, search, options, diagnostics, k, *, accept=None):
    """Follow F(y,t)=0 from t=0 to t=1, returning an exactly corrected end root.

    The callback returns None outside its domain. accept(y,t) checks each
    corrected root; intermediate states are not evidence for a final root.
    """
    local = replace(search, method="newton" if search.method in {"auto", "bracket"} else search.method,
                    use_default_guesses=False)
    y = np.asarray(start, dtype=float).copy()
    t, step = 0., options.initial_step
    previous = None
    tangent = np.r_[np.zeros(len(y)), 1.]

    def valid_root(value, parameter):
        diagnostics.evaluations[k] += 1
        f = residual(value, parameter)
        valid = f is not None and np.all(np.isfinite(f))
        if valid and parameter == 1.:
            diagnostics.best_residual[k] = min(diagnostics.best_residual[k], float(np.max(np.abs(f))))
        return (valid and np.max(np.abs(f)) <= local.residual_tolerance and
                (accept is None or accept(value, parameter)))

    def correct(callback, prediction, at_target=False):
        best = diagnostics.best_residual[k]
        result = solve_guarded_system(callback, prediction, local, diagnostics, k)
        if not at_target:
            diagnostics.best_residual[k] = best
        return result

    if not valid_root(y, t):
        return y, False
    for _ in range(options.max_steps):
        if options.method == "parameter":
            trial_t = min(1., t+step)
            prediction = y.copy()
            if previous is not None and t != previous[1]:
                prediction += (trial_t-t)/(t-previous[1])*(y-previous[0])
            trial, _, success = correct(lambda v: residual(v, trial_t), prediction, at_target=trial_t == 1.)
        else:
            z = np.r_[y, t]
            f0 = residual(y, t)
            jac = np.zeros((len(y), len(z)))
            success = f0 is not None
            for column in range(len(z)):
                h = np.finfo(float).eps**(1/3)*max(1., abs(z[column]))
                zp, zm = z.copy(), z.copy()
                zp[column] += h
                zm[column] -= h
                fp, fm = residual(zp[:-1], zp[-1]), residual(zm[:-1], zm[-1])
                diagnostics.evaluations[k] += 2
                if fp is not None and fm is not None:
                    jac[:, column] = (fp-fm)/(2*h)
                elif fp is not None:
                    jac[:, column] = (fp-f0)/h
                elif fm is not None:
                    jac[:, column] = (f0-fm)/h
                else:
                    success = False
                    break
            if not success or not np.all(np.isfinite(jac)):
                return y, False
            try:
                next_tangent = np.linalg.solve(np.vstack((jac, tangent)), np.r_[np.zeros(len(y)), 1.])
            except np.linalg.LinAlgError:
                return y, False
            next_tangent /= np.linalg.norm(next_tangent)
            prediction = z+step*next_tangent

            def augmented(value):
                f = residual(value[:-1], value[-1])
                return None if f is None else np.r_[f, np.dot(value-prediction, next_tangent)]

            corrected, _, success = correct(augmented, prediction)
            trial, trial_t = corrected[:-1], corrected[-1]
            success = success and np.linalg.norm(trial-y) <= options.max_root_distance
            if success and (t-1.)*(trial_t-1.) <= 0 and trial_t != t:
                end_prediction = y+(1.-t)/(trial_t-t)*(trial-y)
                end, _, end_ok = correct(lambda v: residual(v, 1.), end_prediction, at_target=True)
                if end_ok and np.linalg.norm(end-y) <= options.max_root_distance and valid_root(end, 1.):
                    diagnostics.continuation_steps[k] += 1
                    return end, True
                success = False
        success = (success and np.linalg.norm(trial-y) <= options.max_root_distance and
                   valid_root(trial, trial_t))
        if not success:
            diagnostics.continuation_retries[k] += 1
            step *= .5
            if step < options.min_step:
                return y, False
            continue
        previous = (y.copy(), t)
        y, t = trial, trial_t
        if options.method == "arclength":
            tangent = next_tangent
        diagnostics.continuation_steps[k] += 1
        if t == 1.:
            return y, True
        step = min(options.max_step, step*1.5)
    return y, False


def find_guarded_roots(residual, starts, search, diagnostics, k, *, max_roots=16, deflation=True, known_roots=(),
                       atlas_flags=None, origins=None):
    """Finite multistart/shifted-deflation search; verify the original equations.

    Coordinates must be dimensionless. Known roots are removed only from the
    search residual. No successful deflated solve bypasses the original check.
    """
    if not isinstance(max_roots, int) or isinstance(max_roots, bool) or max_roots < 1:
        raise ValueError("max_roots must be a positive integer")
    if not isinstance(deflation, bool):
        raise ValueError("deflation must be a bool")
    roots = [np.asarray(root).copy() for root in known_roots]
    initial_count = len(roots)

    def modified(value):
        raw = residual(value)
        if raw is None or not np.all(np.isfinite(raw)):
            return None
        if not deflation or not roots:
            return raw
        log_factor = 0.
        for root in roots:
            distance2 = float(np.dot(value-root, value-root))
            if distance2 < 1e-20:
                return None
            log_factor += math.log1p(1./distance2)
        if log_factor > 200.:
            return None
        return raw*math.exp(log_factor)

    for index, start in enumerate(starts):
        while diagnostics.starts[k] < search.max_starts and len(roots) < max_roots:
            diagnostics.starts[k] += 1
            if atlas_flags is not None and atlas_flags[index]:
                diagnostics.atlas_starts[k] += 1
            value, _, success = solve_guarded_system(modified, start, search, diagnostics, k)
            diagnostics.evaluations[k] += 1
            raw = residual(value)
            if not success or raw is None or not np.all(np.isfinite(raw)):
                diagnostics.unconverged[k] += 1
                break
            norm = float(np.max(np.abs(raw)))
            diagnostics.best_residual[k] = min(diagnostics.best_residual[k], norm)
            if norm > search.residual_tolerance or any(np.linalg.norm(value-root) < 1e-6 for root in roots):
                break
            roots.append(value.copy())
            if origins is not None:
                origins.append(index)
            if not deflation:
                break
            diagnostics.deflations[k] += 1
    return roots[initial_count:]
