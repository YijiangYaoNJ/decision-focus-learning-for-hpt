"""Common first/anytime feasible-command search for the two AC-OPF backends."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .clock import CHANGE, PERIOD

LIMIT = float(PERIOD)


class StopSolve(Exception):
    pass


class MarginProblem:
    def __init__(
        self,
        plant,
        old,
        powers,
        weights,
        proxy,
        certify,
        t0,
        *,
        anytime=False,
        step_limit=0.25,
    ):
        self.step_limit = step_limit
        self.plant, self.old, self.powers, self.weights, self.certify = (
            plant,
            old,
            powers,
            weights,
            certify,
        )
        self.proxy = proxy
        self.t0 = t0
        self.first = self.changed = np.nan
        self.command = old
        self.x = self.data = self.dx = self.j = None
        self.nvalue = self.njac = 0
        self.anytime = anytime
        self.best_kw, self.best_s, self.first_kw = np.inf, np.nan, np.nan
        # The external 5 s clock always includes driver teardown and forecast.
        self.limit = LIMIT - 0.2 if anytime else LIMIT

    def check(self):
        if (
            not self.anytime and np.isfinite(self.changed)
        ) or perf_counter() - self.t0 >= self.limit:
            raise StopSolve()

    def evaluate(self, x):
        self.check()
        if self.x is None or not np.array_equal(x, self.x):
            self.data = self.proxy.evaluate(x, self.powers)
            self.nvalue += 1
            self.x = x.copy()
            if (
                self.data[:, 1:].min() >= 0
                and np.max(abs(x - self.old)) <= self.step_limit + 1.0e-9
                and np.max(abs(x)) <= 1.000000001
                and self.certify(x)
            ):
                duration = perf_counter() - self.t0
                if duration < self.limit:
                    if not np.isfinite(self.first):
                        self.first = duration
                    kw = float(self.weights @ self.data[:, 0])
                    if self.anytime and kw < self.best_kw:
                        self.command, self.best_kw, self.best_s = x.copy(), kw, duration
                    if np.max(abs(x - self.old)) > CHANGE:
                        if not np.isfinite(self.changed):
                            self.changed, self.first_kw = duration, kw
                        if not self.anytime:
                            self.command, self.best_kw, self.best_s = (
                                x.copy(),
                                kw,
                                duration,
                            )
                            raise StopSolve()
        return self.data

    def derivatives(self, x):
        self.evaluate(x)
        if self.dx is None or not np.array_equal(x, self.dx):
            parts = []
            for i, p in enumerate(self.powers):
                self.check()
                start = self.proxy.voltages[:, i] if self.anytime else None
                parts.append(self.plant.jac(x, p, start))
            self.j = np.stack(parts)
            self.dx = x.copy()
            self.njac += 1
        return self.j

    def objective(self, x):
        return float(self.weights @ self.evaluate(x)[:, 0])

    def gradient(self, x):
        return self.weights @ self.derivatives(x)[:, 0, :]

    def constraints(self, x):
        return self.evaluate(x)[:, 1:].ravel()

    def jacobian(self, x):
        return self.derivatives(x)[:, 1:, :].reshape(-1, 54).ravel()

    def intermediate(self, *args):
        return perf_counter() - self.t0 < self.limit and (
            self.anytime or not np.isfinite(self.changed)
        )

    def solve(self, kind):
        lo = np.maximum(-1.0, self.old - self.step_limit)
        hi = np.minimum(1.0, self.old + self.step_limit)
        status = "stopped"
        try:
            initial = self.constraints(self.old)
            # Identical explicit scenario inequalities and AC finite differences.
            if kind == "IPOPT":
                from .ipopt_backend import solve

                options = dict(
                    print_level=0,
                    sb="yes",
                    max_iter=45,
                    hessian_approximation="limited-memory",
                    tol=1e-4,
                    bound_relax_factor=0.0,
                    bound_push=1e-9,
                    bound_frac=1e-9,
                    max_wall_time=self.limit,
                )
                end, status = solve(
                    self,
                    self.old,
                    lo,
                    hi,
                    np.full(len(initial), 2e-5),
                    np.full(len(initial), 1e19),
                    options,
                )
                self.evaluate(end)
            else:
                sol = minimize(
                    self.objective,
                    self.old,
                    jac=self.gradient,
                    method="SLSQP",
                    bounds=list(zip(lo, hi)),
                    constraints=[
                        dict(
                            type="ineq",
                            fun=lambda x: self.constraints(x) - 2e-5,
                            jac=lambda x: self.jacobian(x).reshape(-1, 54),
                        )
                    ],
                    options=dict(maxiter=45, ftol=1e-4),
                )
                status = str(sol.message)
                self.evaluate(sol.x)
        except StopSolve:
            status = (
                "budget"
                if self.anytime
                else ("issued" if np.isfinite(self.changed) else "deadline")
            )
        except ArithmeticError:
            if not self.anytime:
                raise
            status = "ArithmeticError"
        return status


class ScenarioOPF(MarginProblem):
    """Full nonlinear AC constraints with row generation under the dispatch clock.

    Every IPOPT trial is evaluated on every distinct second. Only the
    currently selected inequalities enter the KKT system. Add omitted
    violations and re-solve before claiming convergence. Incumbents must
    pass *all* constraints even when the time limit interrupts a solve.
    """

    guard = 2e-5

    def __init__(self, plant, old, powers, margin, started, *, first_new=False):
        unique, inv = np.unique(powers, axis=0, return_inverse=True)
        weights = np.bincount(inv.ravel()[:6], minlength=len(unique)) / 6.0
        super().__init__(
            plant,
            old,
            unique,
            weights,
            self,
            lambda _: True,
            started,
            anytime=True,
            step_limit=2.0,
        )
        self.margin = margin
        self.first_new = first_new
        self.nominal = np.flatnonzero(weights)
        self.cache = {}
        self.disk_path = int(inv.ravel()[0])

    def evaluate(self, x):
        self.check()
        if self.x is None or not np.array_equal(self.x, x):
            options = dict(_audit=True, _leg_features=True, check_budget=self.check)
            try:
                rows, self.voltages, _ = self.plant.evaluate(x, self.powers, **options)
            except ArithmeticError:
                rows, self.voltages, _ = self.plant.evaluate(
                    x, self.powers, relaxation=0.5, max_iterations=1500, **options
                )
            rows[:, 1 : 1 + 2 * self.plant.m.original_n] -= self.margin
            self.data = rows
            self.x = x.copy()
            self.cache.clear()
            self.nvalue += 1
            elapsed = perf_counter() - self.t0
            if (
                elapsed < self.limit
                and rows[:, 1:].min() >= 0
                and np.abs(x).max() <= 1.0
                and np.isfinite(rows).all()
            ):
                loss = float(self.weights @ rows[:, 0])
                if not np.isfinite(self.first):
                    self.first = elapsed
                if not np.isfinite(self.changed) and np.max(abs(x - self.old)) > CHANGE:
                    self.changed = elapsed
                    if self.first_new:
                        self.command, self.best_kw, self.best_s = (
                            x.copy(),
                            loss,
                            elapsed,
                        )
                        raise StopSolve()
                if loss < self.best_kw:
                    self.command, self.best_kw, self.best_s = x.copy(), loss, elapsed
        return self.data

    def _derivative(self, i):
        self.check()
        if i not in self.cache:
            self.cache[i] = self.plant.jac(
                self.x,
                self.powers[i],
                self.voltages[:, i],
                leg_features=True,
                check_budget=self.check,
            )
            self.njac += 1
        return self.cache[i]

    def gradient(self, x):
        self.evaluate(x)
        return sum(self.weights[i] * self._derivative(i)[0] for i in self.nominal)

    def constraints(self, x):
        return self.evaluate(x)[self.indices]

    def jacobian(self, x):
        self.evaluate(x)
        i, j = self.indices
        out = np.empty((len(i), 54))
        for k in np.unique(i):
            use = i == k
            out[use] = self._derivative(k)[j[use]]
        return out.ravel()

    def optimize(self):
        from .ipopt_backend import solve

        x = self.old.copy()
        status = "budget"
        try:
            initial = self.evaluate(x)
            # Start with the tightest scenario per monitored row and all
            # control disks (which are identical across scenarios).
            active = np.zeros_like(initial, dtype=bool)
            j = np.arange(1, initial.shape[1] - 18)
            limit = np.where(j <= 2 * self.plant.m.original_n, 0.01, 0.20)
            j = j[initial[:, j].min(0) < limit]
            active[initial[:, j].argmin(0), j] = True
            active[self.disk_path, -18:] = True
            while True:
                self.check()
                self.indices = np.nonzero(active)
                n = len(self.indices[0])
                options = dict(
                    print_level=0,
                    sb="yes",
                    max_iter=45,
                    hessian_approximation="limited-memory",
                    tol=1e-4,
                    bound_relax_factor=0.0,
                    bound_push=1e-9,
                    bound_frac=1e-9,
                    mu_strategy="adaptive",
                    max_wall_time=max(0.001, self.limit - (perf_counter() - self.t0)),
                )
                x, code = solve(
                    self,
                    x,
                    -np.ones(54),
                    np.ones(54),
                    np.full(n, self.guard),
                    np.full(n, 1e19),
                    options,
                )
                rows = self.evaluate(x)
                missing = (rows < self.guard) & ~active
                missing[:, 0] = False
                missing[:, -18:] = False
                if not missing.any() or code not in ("0", "1"):
                    status = "exit_" + code
                    if code in ("0", "1") and rows[:, 1:].min() >= 0:
                        status = "converged" if code == "0" else "acceptable"
                    break
                active |= missing
        except StopSolve:
            status = (
                "first" if self.first_new and np.isfinite(self.changed) else "budget"
            )
        except ArithmeticError:
            status = "ac_error"
        outcome = (
            "none"
            if not np.isfinite(self.best_kw)
            else "hold"
            if np.max(abs(self.command - self.old)) <= CHANGE
            else "new"
        )
        return self.command, status + "/" + outcome
