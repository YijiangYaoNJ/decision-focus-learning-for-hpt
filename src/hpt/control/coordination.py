"""Short-horizon HPT coordination on one or several whole PV paths."""

from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from hpt.control.observations import feature
from hpt.physics.metrics import CAP, phase_power


class ResidualPaths:
    """Pick two observed errors from similar training histories, keeping space and time together."""

    def __init__(self, features, residuals):
        self.tree = cKDTree(features)
        self.errors = residuals
        self.rank = (residuals @ CAP).mean(axis=1)

    def scenarios(self, history, forecast):
        _, ids = self.tree.query(feature(history), k=64)
        # Nearest-rank 10th and 90th percentiles of mean aggregate PV error.
        low, high = ids[np.argsort(self.rank[ids], kind="stable")[[6, 57]]]
        deviations = self.errors[[low, high]]
        return np.clip(forecast[None] + deviations, 0, 1), (int(low), int(high))


def _step(method, qp, x, old, y, jac, radius, limit=0.25):
    """LP or regularized QP with the same linearization and change bounds."""
    margin, J = y[1:], jac[1:]
    lower = np.maximum.reduce([-1 - x, old - limit - x, np.full_like(x, -radius)])
    upper = np.minimum.reduce([1 - x, old + limit - x, np.full_like(x, radius)])
    guard = 2e-5
    if method == "SLP":
        result = linprog(
            jac[0],
            -J,
            margin - guard,
            bounds=list(zip(lower, upper)),
            method="highs",
            options={"presolve": True},
        )
        return (x + result.x if result.success else None), str(result.status)
    # Reuse the original QP and include the cumulative trust box as linear rows.
    eye = np.eye(len(x))
    linear = np.vstack((jac, eye, -eye))
    values = np.r_[y, x - old + limit + guard, old - x + limit + guard]
    return qp(x, values, linear, radius)


def sequential(
    plant,
    old,
    history,
    path,
    margin,
    started,
    method,
    details,
    scenarios,
    *,
    qp,
    reserve=None,
    limit=0.25,
):
    """One command, current-state Jacobian, exact AC acceptance for every scenario second."""
    paths = np.vstack((history[-1], path))
    if method == "RobustQP":
        extra, ids = scenarios.scenarios(history, path)
        details["neighbors"] = ids
        paths = np.vstack((paths, extra.reshape(-1, 6)))
    powers, idx = np.unique(phase_power(paths), axis=0, return_inverse=True)
    idx = idx.ravel()
    n = 2 * plant.m.original_n
    best, best_kw = old, np.inf
    details.update(
        first_s=None, first_kw=None, best_s=None, best_kw=None, values=0, jacobians=0
    )

    def evaluate(a):
        nonlocal best, best_kw
        extra = {"_leg_features": True} if reserve is not None else {}
        rows, v, _ = plant.evaluate(a, powers, _audit=True, **extra)
        # The nominal average remains the economic objective even under stress trajectories.
        loss = float(rows[idx[:6], 0].mean())
        y = np.r_[loss, rows[:, 1:].min(axis=0)]
        y[1 : 1 + n] -= margin
        if reserve is not None:
            y[-112:-18] -= reserve
        elapsed = perf_counter() - started
        details["values"] += 1
        if (
            elapsed < 4.8
            and min(y[1:]) >= 0
            and abs(a - old).max() <= limit + 1e-9
            and abs(a).max() <= 1.000000001
        ):
            if details["first_s"] is None and abs(a - old).max() > 1e-6:
                details.update(first_s=elapsed, first_kw=loss)
            if loss < best_kw:
                best, best_kw = a.copy(), loss
                details.update(best_s=elapsed, best_kw=loss)
        return y, v[:, idx[0]]

    x = old.copy()
    radius = 0.15
    status = "iteration_limit"
    try:
        y, v = evaluate(x)
        for _ in range(8):
            if perf_counter() - started >= 4.8:
                status = "budget"
                break
            jac = (
                plant.jac(x, powers[idx[0]], v, leg_features=True)
                if reserve is not None
                else plant.jac(x, powers[idx[0]], v)
            )
            details["jacobians"] += 1
            trial, why = _step(method, qp, x, old, y, jac, radius, limit)
            if trial is None and reserve is not None and radius < limit:
                # A small local trust region can prevent recovery from an unsafe start.
                trial, why = _step(method, qp, x, old, y, jac, limit, limit)
            if trial is None:
                status = "subproblem: " + why
                break
            if abs(trial - x).max() < 2e-4:
                status = "small_step"
                break

            # Reject poor linear predictions. Retain all feasible AC trial incumbents.
            def merit(row):
                return row[0] + 1e6 * max(0.0, 2e-5 - row[1:].min())

            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                if perf_counter() - started >= 4.8:
                    break
                a = x + alpha * (trial - x)
                new, v_new = evaluate(a)
                if merit(new) < merit(y) - 1e-5:
                    x, y, v = a, new, v_new
                    break
            else:
                radius *= 0.5
                if radius < 0.01:
                    status = "small_radius"
                    break
    except ArithmeticError:
        status = "ArithmeticError"
    return best, status
