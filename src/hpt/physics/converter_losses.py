"""Per-phase kW on the feeder side. Coefficients are proxies, not HPT measurements."""

import numpy as np
from scipy.optimize import nnls

LOAD = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
EFF = np.array([1.0, 0.96, 0.985, 0.986, 0.982, 0.976, 0.97, 0.964, 0.957])


def converter_heat_ratio(utilization):
    """G0 reference loss curve, also used to fit the series current coefficients."""
    return np.where(
        utilization <= 1,
        np.interp(utilization, LOAD, LOAD * (1 / EFF - 1)),
        utilization * (1 / EFF[-1] - 1),
    )


# SAM CEC inverters 2019-03-05, at nominal Vdc. Pso, Pdco (W), C0 (1/W).
# AEG Protect MPV.015.01 [480V], Chint CPS SCA50KTL-DO/US-480 [480V].
CEC = {
    15: (84.761833, 15553.791992, -8.700064e-7),
    50: (96.110573, 50831.488281, -1.443925e-7),
}


def fit_curve(shunt_kva=None):
    """Nonnegative least squares at nominal voltage, unity PF, 2-100% output."""
    x = LOAD[1:]
    if shunt_kva is None:
        # G03 Fig. 6 approximation at rated series injection voltage.
        y = converter_heat_ratio(x)
    else:
        start, rated, c = CEC[shunt_kva]
        pac = 1000 * shunt_kva
        a = pac / (rated - start) - c * (rated - start)
        # Invert Sandia Pac = a*(Pdc-Pso) + C0*(Pdc-Pso)^2 on its operating branch.
        y = start / pac + 2 * x / (a + np.sqrt(a * a + 4 * c * pac * x)) - x
    design = np.column_stack((np.ones_like(x), x, x * x))
    coef, _ = nnls(design, y)
    return coef, design @ coef - y


class ConverterLoss:
    """One shared law for scalar (site,phase) and batched (...,sample) AC solves."""

    def __init__(self, model):
        self.port = model.port
        self.shared = model.shared_port.sites
        self.delta = model.delta_sites
        # The internal nodes connect ONLY the transformer and the series source.
        # Their KCL gives the same series current at equilibrium without dividing
        # the initial uncompensated voltage difference by a milliohm impedance.
        self.terminals = []
        internal = set(model.primary.flat)
        sources = set(model.lp) | set(model.lm) | set(model.scenarios["high"][0])
        if internal & sources or len(internal) != model.primary.size:
            raise ValueError("Internal HPT nodes must be isolated from injections")
        connected = [
            i for i, (ids, _, _) in enumerate(model.parts) if internal.intersection(ids)
        ]
        if set(connected) != {model.sites[name][0] for name in model.site_names}:
            raise ValueError("Unexpected connection at a series interface")
        for name, nodes in zip(model.site_names, model.primary, strict=True):
            index = model.sites[name][0]
            ids = model.parts[index][0]
            low = slice(len(ids) // 2, len(ids) // 2 + 3)
            if not np.array_equal(ids[low], nodes):
                raise ValueError("Unexpected transformer terminal order")
            self.terminals.append((index, ids, low))
        self.se = fit_curve()[0]
        fits = {kw: fit_curve(kw)[0] for kw in CEC}
        self.sh = np.stack([fits[round(s)] for s in 3 * self.port[:, 0]]).T[:, :, None]
        if not np.allclose(self.port[:, 0] * 3, np.round(self.port[:, 0] * 3)):
            raise ValueError("No shunt current calibration for this rating")
        # Series current is the AC-referred conductor current at maximum injection.
        self.series_base = (
            1000
            * self.port
            / (model.cfg["series_limit_pu"] * model.bases[model.primary])
        )
        volts = model.bases[model.secondary].copy()
        volts[self.delta] = 480.0
        self.shunt_port = getattr(model, "shunt_port", self.port)
        self.shunt_base = 1000 * self.shunt_port / volts

    def series_current(self, v, matrices):
        return np.stack(
            [-(matrices[i][low] @ v[ids]) for i, ids, low in self.terminals]
        )

    def parts(self, se, sh, current, line, voltage):
        batch = se.ndim == 3
        rated = self.port[..., None] if batch else self.port
        x = abs(current) / (self.series_base[..., None] if batch else self.series_base)
        a, b, c = self.se
        series = rated * (a + x * (b + c * x))
        # Delta devices see branch currents, not the difference of two branches.
        amps = abs(line)
        u = voltage[self.delta]
        amps[self.delta] = abs(1000 * sh[self.delta] / (u - np.roll(u, -1, axis=1)))
        y = amps / (self.shunt_base[..., None] if batch else self.shunt_base)
        a, b, c = self.sh[..., None] if batch else self.sh
        shunt_rating = self.shunt_port[..., None] if batch else self.shunt_port
        shunt = shunt_rating * (a + y * (b + c * y))
        # One neutral leg per retrofitted site. Fixed overhead is already per converter.
        sites = self.shared
        n = abs(line[sites].sum(axis=1, keepdims=True))
        n /= self.shunt_base[sites, :1, None] if batch else self.shunt_base[sites, :1]
        neutral = np.zeros_like(se.real[:, :1])
        neutral[sites] = shunt_rating[sites] * n * (b[sites] + c[sites] * n)
        return series, shunt, neutral

    def update(self, previous, relaxation, *args):
        series, shunt, neutral = self.parts(*args)
        # Equal allocation preserves the existing per-phase DC closure.
        new = series + shunt + neutral / 3
        diff = new - previous
        residual = np.max(abs(diff))
        if not np.isfinite(residual):
            raise ArithmeticError("Nonfinite converter dissipation")
        return previous + relaxation * diff, residual, (series, shunt, neutral)
