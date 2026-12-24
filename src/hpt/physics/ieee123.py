"""Locked IEEE123 feeder, sparse AC equilibrium and converter losses."""

import gzip
import json
import os
import pickle
from contextvars import ContextVar
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from hpt.config import DATA, ROOT, sha
from hpt.physics.converter_losses import ConverterLoss, converter_heat_ratio
from hpt.physics.shared_port import SharedPVPort

ZERO = np.zeros(54)
NEXT_PHASE = np.array([1, 2, 0])
PREV_PHASE = np.array([2, 0, 1])


# Only the optional PV feature retry path enters this context. The default
# reproduces the archived iteration and all original stopping tests.
_watch_pv_retry = ContextVar("watch_pv_retry", default=False)
_scalar_prefixes = ContextVar("scalar_prefixes", default=None)


class _FullStepWatch:
    """Yield a stalled, reversing full-step attempt to the original retry chain."""

    def __init__(self):
        self.peaks = []
        self.previous_step = None

    def check(self, iteration, error, v, vn, bases, tolerance):
        turn = iteration % 64
        if turn == 62:
            self.previous_step = vn - v
        elif turn == 63:
            step = vn - v
            index = np.unravel_index(np.argmax(abs(step) / bases), step.shape)
            last, now = self.previous_step[index], step[index]
            scale = abs(last) * abs(now)
            reversing = scale > 0 and (last.conjugate() * now).real < -0.9 * scale
            self.peaks.append((float(error), reversing))
            if len(self.peaks) >= 3:
                (a, ra), (b, rb), (c, rc) = self.peaks[-3:]
                if (
                    ra
                    and rb
                    and rc
                    and min(a, b, c) > max(1e-4, 1e4 * tolerance)
                    and b >= 0.9 * a
                    and c >= 0.9 * b
                ):
                    raise ArithmeticError(
                        "PV full-step voltage corrections keep reversing without decay"
                    )


class SixHPT:
    action_dim = 54
    converter_loss = None
    shared_port = None
    ac_backend = "reference"

    @property
    def shunt_port(self):
        return getattr(self, "_shunt_port", self.port)

    def _set_shared_shunt_kva(self, kva):
        """G3 sensitivities only. Preserve series, windings and the normalized loss fit."""
        if self.shared_port is None or kva not in (45, 50, 55):
            raise ValueError("Expected a G3 sensitivity rating")
        sites = self.shared_port.sites
        self._shunt_port = self.port.copy()
        self._shunt_port[sites] = kva / 3
        self.shared_port.phase_rating_a = (
            1000 * self.shunt_port[sites, 0] / (480 / np.sqrt(3))
        )
        self.converter_loss = ConverterLoss(self)

    def _factor(self, taps):
        rows, cols, vals = [], [], []
        matrices = []
        it = iter(taps)
        for ids, mats, ctrl in self.parts:
            mat = mats[next(it) + 16] if ctrl else mats[0]
            matrices.append(mat)
            r, c = np.nonzero(mat)
            keep = (ids[r] >= 0) & (ids[c] >= 0)
            rows.extend(ids[r[keep]])
            cols.extend(ids[c[keep]])
            vals.extend(mat[r[keep], c[keep]])
        if self.ratings is not None:
            for a, b, sign in (
                (self.primary, self.primary, 1),
                (self.secondary, self.secondary, 1),
                (self.primary, self.secondary, -1),
                (self.secondary, self.primary, -1),
            ):
                rows.extend(a.ravel())
                cols.extend(b.ravel())
                vals.extend((sign / self.z).ravel())
        y = coo_matrix((vals, (rows, cols)), shape=(self.n, self.n)).tocsc()
        return splu(y), matrices

    def solve(
        self,
        slot,
        action=ZERO,
        scenario=None,
        taps=None,
        start=None,
        demand_kva=None,
        generation_kw=None,
        tolerance=3e-10,
        max_iterations=100,
        relaxation=1.0,
        settled_steps=1,
    ):
        if not isinstance(slot, (int, np.integer)) or not 0 <= slot < 35040:
            raise ValueError("slot must be a zero-based integer in the QSTS year")
        taps = tuple([0] * len(self.regs) if taps is None else taps)
        if len(taps) != len(self.regs) or any(
            not isinstance(x, (int, np.integer)) or abs(x) > 16 for x in taps
        ):
            raise ValueError("Expected one integer tap in [-16,16] per regulator")
        a = np.asarray(action, float)
        if (
            a.shape not in {(54,), (6, 3, 3)}
            or not np.isfinite(a).all()
            or abs(a).max() > 1 + 1e-12
        ):
            raise ValueError("Expected 54 normalized coordinates in [-1,1]")
        if self.ratings is None and a.any():
            raise ValueError("No HPT installed")
        a = a.reshape(6, 3, 3)
        c = a[:, :, 0] + 1j * a[:, :, 1]
        c = self.cfg["series_limit_pu"] * c / np.maximum(1, abs(c))
        lu, mats = self.factor(taps)
        v = np.r_[self.nominal if start is None else start, 0j]
        src = self.parts[self.source][0][:3]
        ys = mats[self.source][:3, :3]
        source_i = ys @ self.nominal[src]
        shared = self.shared_port
        if scenario is None:
            scenario = "high" if shared is not None else "native"
        if shared is not None and scenario != "high":
            raise ValueError("Shared ports require the high-PV array layout")
        pv_node, pv = self.scenarios[scenario]
        gen = pv[slot] if generation_kw is None else np.asarray(generation_kw, float)
        nominal_load = (
            self.series[slot] if demand_kva is None else np.asarray(demand_kva, complex)
        )
        if gen.shape != pv.shape[1:] or not np.isfinite(gen).all() or (gen < 0).any():
            raise ValueError("Expected nonnegative available PV kW per connected phase")
        if (
            nominal_load.shape != self.series.shape[1:]
            or not np.isfinite(nominal_load).all()
        ):
            raise ValueError("Expected nominal complex load kVA per connection")
        settled = 0
        reuse = self.ac_backend != "reference"
        if reuse:
            rhs_template = np.zeros(self.n + 1, complex)
            rhs_template[src] = source_i
            pv_base = self.bases[pv_node]
            if self.ratings is not None:
                q = a[:, :, 2] * self.shunt_port
            if shared is not None:
                ac_fraction, dc, clipped = shared.allocate(gen, np.ones_like(gen))
        law = self.converter_loss
        # The historical retry prefix stores voltage only, not internal DC power.
        prefixes = _scalar_prefixes.get() if law is None else None
        heat_kw = 0.0
        dc_error = 0.0
        reusable = (
            prefixes is not None
            and relaxation == 1.0
            and settled_steps == 1
            and max_iterations in (250, 1500)
        )
        guarded = _watch_pv_retry.get()
        watch = (
            _FullStepWatch()
            if guarded and relaxation == 1.0 and max_iterations >= 1500
            else None
        )
        first_iteration = 0
        early_reversal = False
        if reusable:
            # The scope contains one stationary feature request. Include the
            # actual initial phasors and numerical factor, not just a slot ID.
            key = (
                id(lu),
                taps,
                tolerance,
                guarded,
                scenario,
                a.tobytes(),
                nominal_load.tobytes(),
                gen.tobytes(),
                v.tobytes(),
            )
            prefix = prefixes.get(key)
            if prefix is not None and max_iterations == 1500:
                saved_v, sampled_peaks, early_reversal = prefix
                if early_reversal:
                    raise ArithmeticError(
                        "PV full-step voltage corrections keep reversing without decay"
                    )
                v[:] = saved_v
                first_iteration = 250
                if watch is not None:
                    watch.peaks = list(sampled_peaks)
            elif guarded and max_iterations == 250:
                # Observe the long-attempt watchdog without terminating the
                # short attempt. Both limits keep their own original rules.
                watch = _FullStepWatch()
        for iteration in range(first_iteration, max_iterations):
            if reuse:
                rhs = rhs_template.copy()
            else:
                rhs = np.zeros(self.n + 1, complex)
                rhs[src] = source_i
            vl = v[self.lp] - v[self.lm]
            u = abs(vl) / self.lbase
            # DSS model 8 uses the nominal admittance beyond the normal voltage range.
            zip_factor = 0.3 * u * u + 0.3 * u + 0.4
            for boundary, mask in ((0.85, u < 0.85), (1.2, u > 1.2)):
                zip_factor[mask] = (0.3 * boundary**2 + 0.3 * boundary + 0.4) * (
                    u[mask] / boundary
                ) ** 2
            demand = nominal_load * zip_factor
            il = np.conj(1000 * demand / vl)
            np.add.at(rhs, self.lp, -il)
            np.add.at(rhs, self.lm, il)
            pv_pu = abs(v[pv_node]) / (pv_base if reuse else self.bases[pv_node])
            actual_gen = gen * (pv_pu / np.clip(pv_pu, 0.9, 1.1)) ** 2
            if shared is not None:
                if reuse:
                    actual_gen *= ac_fraction
                else:
                    actual_gen, dc, clipped = shared.allocate(gen, actual_gen)
            np.add.at(rhs, pv_node, np.conj(1000 * actual_gen / v[pv_node]))
            if self.ratings is not None:
                ref_v = v[self.primary].copy()
                for j in self.delta_sites:
                    ref_v[j] -= ref_v[j].mean()
                e = c * ref_v
                current = (
                    (v[self.primary] + e - v[self.secondary]) / self.z
                    if law is None
                    else law.series_current(v, mats)
                )
                se = e * current.conj() / 1000
                if not reuse:
                    q = a[:, :, 2] * self.shunt_port
                if reuse:
                    series_current = e / self.z
                    np.add.at(rhs, self.primary, -series_current)
                else:
                    np.add.at(rhs, self.primary, -e / self.z)
                sh = se.real - 1j * q
                if shared is not None:
                    sh[shared.sites] -= dc
                if law is not None:
                    sh += heat_kw
                sh_current = np.conj(1000 * sh / v[self.secondary])
                for j in self.delta_sites:
                    u = v[self.secondary[j]]
                    # A-B, B-C and C-A shunt branches; no connection to ground.
                    branch = np.conj(
                        1000
                        * sh[j]
                        / (u - (u[NEXT_PHASE] if reuse else np.roll(u, -1)))
                    )
                    sh_current[j] = branch - (
                        branch[PREV_PHASE] if reuse else np.roll(branch, 1)
                    )
                if law is not None:
                    heat_kw, dc_error, parts = law.update(
                        heat_kw,
                        relaxation,
                        se,
                        sh,
                        current,
                        sh_current,
                        v[self.secondary],
                    )
                np.add.at(
                    rhs,
                    self.secondary,
                    (series_current if reuse else e / self.z) - sh_current,
                )
            vn = lu.solve(rhs[:-1])
            error = np.max(abs(vn - v[:-1]) / self.bases)
            if watch is not None and iteration % 64 >= 62:
                try:
                    watch.check(iteration, error, v[:-1], vn, self.bases, tolerance)
                except ArithmeticError:
                    if not reusable or max_iterations != 250:
                        raise
                    early_reversal = True
                    watch = None
            settled = settled + 1 if error < tolerance and dc_error < 1e-9 else 0
            if relaxation == 1.0 or settled >= settled_steps:
                v[:-1] = vn
            else:
                v[:-1] += relaxation * (vn - v[:-1])
            if settled >= settled_steps:
                break
        else:
            if reusable and max_iterations == 250:
                prefixes[key] = (
                    v.copy(),
                    tuple(watch.peaks) if watch is not None else (),
                    early_reversal,
                )
            raise ArithmeticError(f"AC iteration failed at slot {slot}, error {error}")
        grid = np.sum(v[src] * np.conj(source_i - ys @ v[src])) / 1000
        pv_kw = actual_gen.sum()
        if shared is not None:
            pv_kw += dc.sum()
        result = dict(
            v=v[:-1].copy(),
            pu=abs(v[:-1]) / self.bases,
            grid=grid,
            load_kw=demand.real.sum(),
            pv_kw=pv_kw,
            taps=taps,
            network_kw=grid.real - demand.real.sum() + pv_kw,
            iterations=iteration + 1,
        )
        flow = []
        for site in self.site_names:
            i, _, _ = self.sites[site]
            ids = self.parts[i][0]
            currents = mats[i] @ v[ids]
            terminal = slice(len(ids) // 2, len(ids) // 2 + 3)
            flow.append(-v[ids[terminal]] * currents[terminal].conj() / 1000)
        result["site_kva"] = np.array(flow)
        result["heat_kw"] = 0.0
        if self.ratings is not None:
            main = (
                np.maximum(abs(v[self.primary]), abs(v[self.secondary]))
                * abs(current)
                / (1000 * self.ratings)
            )
            ports = np.array([abs(se) / self.port, abs(sh) / self.shunt_port])
            if law is None:
                heat_kw = converter_heat_ratio(ports) * self.port
            else:
                se_kw, sh_kw, neutral_kw = parts
                heat_kw = se_kw + sh_kw + neutral_kw / 3
                result.update(
                    series_heat_kw=se_kw,
                    shunt_heat_kw=sh_kw,
                    neutral_heat_kw=neutral_kw,
                    dc_residual_kw=dc_error,
                )
                result["network_kw"] -= heat_kw.sum()
            if shared is not None:
                result["port_kva_util"] = ports
                ports, leg, neutral = shared.utilization(ports, sh_current)
                result.update(
                    external_pv_kw=actual_gen,
                    dc_pv_kw=dc,
                    pv_clipped_kw=clipped,
                    leg_current_a=sh_current[shared.sites],
                    phase_leg_util=leg,
                    neutral_util=neutral,
                )
            result.update(
                main=main,
                ports=ports,
                series_kva=se,
                shunt_kva=sh,
                heat_kw=float(heat_kw.sum()),
                winding_kw=float((abs(current) ** 2 * self.z.real).sum() / 1000),
            )
        result["loss_kw"] = result["network_kw"] + result["heat_kw"]
        return result


def plant_model(topology="G0"):
    """Load the published feeder or the approved three-station shared PV port retrofit."""
    if topology not in ("G0", "G3"):
        raise ValueError("topology must be G0 or G3")
    lock = json.loads(((DATA / "feeder") / "lock.json").read_text())
    file = (DATA / "feeder") / "feeder.pkl.gz"
    assert sha(file) == lock["feeder"]
    with gzip.open(file, "rb") as src:
        model = SixHPT.__new__(SixHPT)
        model.__dict__.update(pickle.load(src))
    model.factor = lru_cache(maxsize=32)(model._factor)
    model.ac_backend = os.environ.get("HPT_AC_BACKEND", "reference")
    if model.ac_backend not in ("reference", "cpu", "cuda"):
        raise ValueError(f"Unsupported HPT_AC_BACKEND: {model.ac_backend}")
    if model.ac_backend == "cuda" and not os.environ.get("HPT_AC_BENCHMARK"):
        raise ValueError(
            "CUDA AC is benchmark-only pending agreement of training gradients; use cpu or reference."
        )
    if model.ac_backend != "reference":
        from hpt.physics.ac_factors import checked_factors

        model.factor = checked_factors(model)
    model.topology = topology
    if topology != "G0":
        config = json.loads((ROOT / "configs/shared_pv_port.json").read_text())
        model.shared_port = SharedPVPort(model, config)
        model.converter_loss = ConverterLoss(model)
    return model
