"""Causal six-HPT feedback controllers. Each instance belongs to one trajectory."""

from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from hpt.control.observations import local_features
from hpt.physics.metrics import phase_power
from hpt.physics.safety import disk


def local_error(frame, previous, history):
    return -local_features(frame, previous, history)[:, 9:12].reshape(18) / 20


class IncrementalGain:
    def __init__(self, calibration):
        self.gain = calibration["gain"]

    def propose(self, frame, previous, history, forecast):
        error = local_error(frame, previous, history)
        return disk(0.9 * previous + (self.gain * error[:, None]).ravel())[0]


class OnlineFeedback:
    """One normalized primal step and a projected dual update per issue cycle."""

    def __init__(self, calibration):
        self.dual = None
        self.frame = None

    def propose(self, frame, previous, history, forecast):
        pv = phase_power(history[-1])
        y = frame.evaluate(previous, pv)[0]
        # Cache only within an unchanged load/tap frame; every cycle measures margins.
        if self.frame is not frame or np.max(np.abs(previous - self.anchor)) > 0.10:
            self.j = frame.jac(previous, pv, None)
            self.frame, self.anchor = frame, previous.copy()
        margins = y[1:].copy()
        n = 2 * frame.m.original_n
        margins[:n] = (margins[:n] - 0.003) * 20
        if self.dual is None:
            self.dual = np.zeros_like(margins)
        self.dual = np.clip(self.dual - 2 * margins, 0, 10)
        multipliers = self.dual.copy()
        multipliers[:n] *= 20
        direction = self.j[1:].T @ multipliers - self.j[0] / 50
        return disk(
            previous + 0.06 * direction / max(1, np.linalg.norm(direction, np.inf))
        )[0]


class ChanceOPF:
    """AC-OPF with empirical simultaneous voltage-error bands; no test residuals."""

    def __init__(self, calibration):
        self.band = calibration["band"]

    def propose(self, frame, previous, history, forecast):
        # Realized replay uses current PV followed by four unknown future seconds.
        pv = phase_power(np.vstack((history[-1], forecast[:4])).mean(axis=0))
        deadline = perf_counter() + 4.8
        last_x = last_y = jac_x = jac_y = None
        best = None
        best_loss = np.inf

        def value(a):
            nonlocal last_x, last_y, best, best_loss
            if perf_counter() >= deadline:
                raise TimeoutError
            if last_x is None or not np.array_equal(a, last_x):
                last_y = frame.evaluate(a, pv)[0].copy()
                last_y[1 : 1 + len(self.band)] -= self.band
                last_x = a.copy()
                if min(last_y[1:]) >= 0 and last_y[0] < best_loss:
                    best, best_loss = a.copy(), last_y[0]
            return last_y

        def jac(a):
            nonlocal jac_x, jac_y
            if perf_counter() >= deadline:
                raise TimeoutError
            if jac_x is None or not np.array_equal(a, jac_x):
                jac_y = frame.jac(a, pv, None)
                jac_x = a.copy()
            return jac_y

        try:
            result = minimize(
                lambda a: value(a)[0],
                previous,
                jac=lambda a: jac(a)[0],
                bounds=[(-1.0, 1.0)] * 54,
                method="SLSQP",
                constraints=[
                    dict(
                        type="ineq",
                        fun=lambda a: value(a)[1:] - 2e-5,
                        jac=lambda a: jac(a)[1:],
                    )
                ],
                options=dict(maxiter=45, ftol=1e-4),
            )
            value(result.x)
        except (TimeoutError, ArithmeticError):
            pass
        if best is None:
            raise ArithmeticError("No feasible calibrated AC-OPF iterate")
        return best


METHODS = {"ofo": OnlineFeedback, "gain": IncrementalGain, "chance_opf": ChanceOPF}
