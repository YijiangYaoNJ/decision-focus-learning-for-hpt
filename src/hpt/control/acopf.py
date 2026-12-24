"""Common first/anytime feasible-command search for both IPOPT release policies."""

from time import perf_counter

import numpy as np

from .clock import CHANGE, PERIOD

LIMIT = float(PERIOD)


class StopSolve(Exception):
    pass


class ScenarioOPF:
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
        self.plant, self.old, self.powers, self.weights = plant, old, unique, weights
        self.t0 = started
        self.limit = LIMIT - 0.2  # allow for solver teardown within the 5 s clock
        self.first = self.changed = self.best_s = np.nan
        self.best_kw = np.inf
        self.command = old
        self.x = None
        self.nvalue = self.njac = 0
        self.margin = margin
        self.first_new = first_new
        self.nominal = np.flatnonzero(weights)
        self.cache = {}
        self.disk_path = int(inv.ravel()[0])

    def check(self):
        if perf_counter() - self.t0 >= self.limit:
            raise StopSolve()

    def intermediate(self, *args):
        return perf_counter() - self.t0 < self.limit

    def objective(self, x):
        return float(self.weights @ self.evaluate(x)[:, 0])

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
