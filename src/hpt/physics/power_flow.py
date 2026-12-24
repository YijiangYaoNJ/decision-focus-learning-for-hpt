"""Scalar and batched AC responses on one fixed-tap operating point."""

import numpy as np

from hpt.physics.ieee123 import (
    NEXT_PHASE,
    PREV_PHASE,
    _FullStepWatch,
    _watch_pv_retry,
    converter_heat_ratio,
)


def _action_steps(x):
    h = 1e-3
    return np.where(x > 1 - h, -h, h)


class Snapshot:
    def __init__(self, model, slot, taps, pv):
        self.model, self.slot, self.taps, self.pv = model, slot, taps, pv
        self.keep = np.ones(model.original_n, bool)
        self.keep[model.secondary[0]] = False
        self.last_x = self.last_y = self.last_v = None
        self.jx = self.jac = None
        self.calls = 0
        self.rejected_flows = 0

    def evaluate(
        self, x, start=None, *, max_iterations=250, relaxation=1.0, settled_steps=1
    ):
        self.calls += 1
        m = self.model
        s = m.solve(
            self.slot,
            x,
            "high",
            self.taps,
            start=start,
            generation_kw=self.pv,
            tolerance=1e-8,
            max_iterations=max_iterations,
            relaxation=relaxation,
            settled_steps=settled_steps,
        )
        v = np.r_[s["v"], 0j]
        lv = v[m.secondary[0]]
        pu = np.r_[s["pu"][: m.original_n][self.keep], abs(lv - np.roll(lv, -1)) / 480]
        main = []
        for j, name in enumerate(m.site_names):
            ids, mats, _ = m.parts[m.sites[name][0]]
            u = v[ids]
            if j == 0:
                hv = (u[:3] - np.roll(u[:3], -1)) * (0.48 / 4.16)
                sec = u[4:7] - np.roll(u[4:7], -1)
                current = (hv - sec) / (
                    m.cfg["main_z_pu"][j] * 480**2 / (1000 * m.ratings[j, 0])
                )
                powers = np.r_[abs(hv * current), abs(sec * current)]
            else:
                powers = abs(u * (mats[0] @ u))
            main.extend(powers / (1000 * m.ratings[j, 0]))
        disk = (x.reshape(18, 3)[:, :2] ** 2).sum(1)
        margins = np.r_[
            pu - 0.95,
            1.05 - pu,
            1 - np.square(main),
            1 - s["ports"].ravel() ** 2,
            1 - disk,
        ]
        return np.r_[s["loss_kw"], margins], s

    def settled(self, x, start, *, first_failed=False):
        """Retry the same scalar equations and undamped residual from the supplied voltage."""
        if not first_failed:
            try:
                return self.evaluate(x, start)
            except ArithmeticError:
                pass
        for damping in (1.0, 0.5, 0.25, 0.1):
            try:
                return self.evaluate(x, start, max_iterations=1500, relaxation=damping)
            except ArithmeticError:
                continue
        raise ArithmeticError(
            f"Scalar AC residual did not reach 1e-8 at slot {self.slot}"
        )

    def at(self, x):
        if self.last_x is None or not np.array_equal(x, self.last_x):
            try:
                self.last_y, s = self.evaluate(x, self.last_v)
                self.last_v = s["v"]
            except ArithmeticError:
                if self.last_y is None:
                    raise
                self.rejected_flows += 1
                self.last_y = np.r_[1e7, np.full(len(self.last_y) - 1, -1.0)]
            self.last_x = x.copy()
        return self.last_y

    def derivative(self, x):
        if self.jx is None or not np.array_equal(x, self.jx):
            y = self.at(x)
            # One-sided physical perturbations, inward at scalar bounds.
            h = _action_steps(x)
            columns = []
            for i, step in enumerate(h):
                trial = x.copy()
                trial[i] += step
                try:
                    value, _ = self.evaluate(trial, self.last_v)
                except ArithmeticError:
                    trial[i] -= 2 * step
                    if abs(trial[i]) > 1:
                        raise
                    step = -step
                    value, _ = self.evaluate(trial, self.last_v)
                columns.append((value - y) / step)
            self.jac = np.stack(columns, axis=1)
            self.jx = x.copy()
        return self.jac


class BatchAC:
    def __init__(self, model, slot, taps):
        self.m, self.slot, self.taps = model, slot, taps
        self.lu, self.mats = model.factor(tuple(taps))
        self.cuda_factor = None
        self.src = model.parts[model.source][0][:3]
        self.ys = self.mats[model.source][:3, :3]
        self.source = self.ys @ model.nominal[self.src]
        self.nodes = model.scenarios["high"][0]
        self.keep = np.ones(model.original_n, bool)
        self.keep[model.secondary[0]] = False

    def evaluate(
        self,
        action,
        generation,
        start=None,
        *,
        max_iterations=250,
        relaxation=1.0,
        settled_steps=1,
        _audit=False,
        _loss_parts=False,
        _leg_features=False,
        _phasors=False,
        _equipment=False,
        check_budget=None,
    ):
        m = self.m
        A = np.asarray(action).reshape(-1, 54)
        G = np.asarray(generation).reshape(-1, 18)
        k = max(len(A), len(G))
        a = np.broadcast_to(A, (k, 54)).T.reshape(6, 3, 3, k)
        gen = np.broadcast_to(G, (k, 18)).T
        shared = getattr(m, "shared_port", None)
        law = getattr(m, "converter_loss", None)
        heat_kw = dc_error = 0.0
        if shared is not None and (not np.isfinite(gen).all() or (gen < 0).any()):
            raise ValueError("Expected nonnegative available PV kW per connected phase")
        c = a[:, :, 0] + 1j * a[:, :, 1]
        c = m.cfg["series_limit_pu"] * c / np.maximum(1, abs(c))
        shunt_port = getattr(m, "shunt_port", m.port)
        q = a[:, :, 2] * shunt_port[:, :, None]
        init = m.nominal if start is None else start
        v = np.zeros((m.n + 1, k), complex)
        v[:-1] = np.broadcast_to(np.asarray(init).reshape(m.n, -1), (m.n, k))
        settled = 0
        reuse = getattr(m, "ac_backend", "reference") != "reference"
        linear = self.lu
        if reuse:
            lu, matrices = m.factor(tuple(self.taps))
            if lu is not self.lu:
                self.lu, self.mats = lu, matrices
                self.src = m.parts[m.source][0][:3]
                self.ys = matrices[m.source][:3, :3]
                self.source = self.ys @ m.nominal[self.src]
                self.cuda_factor = None
            linear = lu
            if m.ac_backend == "cuda" and k >= 32:
                from hpt.physics.ac_factors import CudaFactor

                if self.cuda_factor is None:
                    self.cuda_factor = CudaFactor(lu)
                linear = self.cuda_factor
            rhs_template = np.zeros_like(v)
            rhs_template[self.src] = self.source[:, None]
            pv_base = m.bases[self.nodes, None]
            if shared is not None:
                ac_fraction, dc, _ = shared.allocate(gen, np.ones_like(gen))
        watch = (
            _FullStepWatch()
            if _watch_pv_retry.get() and relaxation == 1.0 and max_iterations >= 1500
            else None
        )
        for iteration in range(max_iterations):
            if check_budget is not None and iteration % 4 == 0:
                check_budget()
            if reuse:
                rhs = rhs_template.copy()
            else:
                rhs = np.zeros_like(v)
                rhs[self.src] = self.source[:, None]
            vl = v[m.lp] - v[m.lm]
            u = abs(vl) / m.lbase[:, None]
            b = np.clip(u, 0.85, 1.2)
            demand = (
                m.series[self.slot, :, None]
                * (0.3 * b * b + 0.3 * b + 0.4)
                * (u / b) ** 2
            )
            il = np.conj(1000 * demand / vl)
            np.add.at(rhs, m.lp, -il)
            np.add.at(rhs, m.lm, il)
            u = abs(v[self.nodes]) / (pv_base if reuse else m.bases[self.nodes, None])
            actual = gen * (u / np.clip(u, 0.9, 1.1)) ** 2
            if shared is not None:
                if reuse:
                    actual *= ac_fraction
                else:
                    actual, dc, _ = shared.allocate(gen, actual)
            np.add.at(rhs, self.nodes, np.conj(1000 * actual / v[self.nodes]))
            ref = v[m.primary].copy()
            ref[0] -= ref[0].mean(axis=0)
            e = c * ref
            z = m.z[:, :, None]
            current = (
                (v[m.primary] + e - v[m.secondary]) / z
                if law is None
                else law.series_current(v, self.mats)
            )
            se = e * current.conj() / 1000
            sh = se.real - 1j * q
            if shared is not None:
                sh[shared.sites] -= dc
            if law is not None:
                sh += heat_kw
            ish = np.conj(1000 * sh / v[m.secondary])
            lv = v[m.secondary[0]]
            shifted = lv[NEXT_PHASE] if reuse else np.roll(lv, -1, axis=0)
            branch = np.conj(1000 * sh[0] / (lv - shifted))
            ish[0] = branch - (
                branch[PREV_PHASE] if reuse else np.roll(branch, 1, axis=0)
            )
            if law is not None:
                heat_kw, dc_error, parts = law.update(
                    heat_kw, relaxation, se, sh, current, ish, v[m.secondary]
                )
            np.add.at(rhs, m.primary, -e / z)
            np.add.at(rhs, m.secondary, e / z - ish)
            vn = linear.solve(rhs[:-1])
            err = np.max(abs(vn - v[:-1]) / m.bases[:, None])
            if watch is not None and iteration % 64 >= 62:
                watch.check(iteration, err, v[:-1], vn, m.bases[:, None], 1e-8)
            settled = settled + 1 if err < 1e-8 and dc_error < 1e-9 else 0
            if relaxation == 1.0 or settled >= settled_steps:
                v[:-1] = vn
            else:
                v[:-1] += relaxation * (vn - v[:-1])
            if settled >= settled_steps:
                break
        else:
            raise ArithmeticError("Batch AC did not settle")
        grid = (
            v[self.src] * (self.source[:, None] - self.ys @ v[self.src]).conj()
        ).real.sum(0) / 1000
        network = grid - demand.real.sum(0) + actual.sum(0)
        if shared is not None:
            network += dc.sum(axis=(0, 1))
        ports = np.stack(
            (abs(se) / m.port[:, :, None], abs(sh) / shunt_port[:, :, None])
        )
        if law is None:
            heat = converter_heat_ratio(ports) * m.port[None, :, :, None]
            total = network + heat.sum(axis=(0, 1, 2))
        else:
            total = network  # Grid balance already includes both converters.
        if shared is not None:
            combined, phase_leg, neutral_leg = shared.utilization(ports, ish)
            if not _leg_features:
                ports = combined
        lv = v[m.secondary[0]]
        pu = np.vstack(
            (
                (abs(v[: m.original_n]) / m.bases[: m.original_n, None])[self.keep],
                abs(lv - np.roll(lv, -1, axis=0)) / 480,
            )
        )
        main = []
        winding = []
        for j, name in enumerate(m.site_names):
            ids, mats, _ = m.parts[m.sites[name][0]]
            term = v[ids]
            if j == 0:
                hv = (term[:3] - np.roll(term[:3], -1, axis=0)) * (0.48 / 4.16)
                low = term[4:7] - np.roll(term[4:7], -1, axis=0)
                iw = (hv - low) / (
                    m.cfg["main_z_pu"][j] * 480**2 / (1000 * m.ratings[j, 0])
                )
                powers = np.vstack((abs(hv * iw), abs(low * iw)))
            else:
                powers = abs(term * (mats[0] @ term))
            main.append(powers / (1000 * m.ratings[j, 0]))
            if _equipment:
                power = (
                    np.vstack((hv, low)) * np.tile(iw.conj(), (2, 1))
                    if j == 0
                    else term * (mats[0] @ term).conj()
                )
                winding.append(power / (1000 * m.ratings[j, 0]))
        disk = (a[:, :, :2] ** 2).sum(2).reshape(18, k)
        rows = np.vstack(
            (
                total,
                pu - 0.95,
                1.05 - pu,
                1 - np.vstack(main) ** 2,
                1 - ports.reshape(36, k) ** 2,
                1 - disk,
            )
        ).T
        if _leg_features:
            # Observation only. Retain each shared neutral exactly once, separate
            # from kVA and phase current. The AC evaluator still scores combined.
            rows = np.column_stack(
                (
                    rows[:, :-18],
                    1 - phase_leg.reshape(-1, k).T ** 2,
                    1 - neutral_leg.reshape(-1, k).T ** 2,
                    rows[:, -18:],
                )
            )
        if _equipment:
            if not _leg_features or _phasors:
                raise ValueError(
                    "Equipment phasors require separate phase and neutral rows"
                )
            # Read-only normalized complex quantities, ordered exactly like the 94 margins.
            leg = ish[shared.sites] / shared.phase_rating_a[:, None, None]
            z = np.vstack(
                (
                    *winding,
                    (se / m.port[:, :, None]).reshape(18, k),
                    (sh / shunt_port[:, :, None]).reshape(18, k),
                    leg.reshape(-1, k),
                    leg.sum(1) / shared.neutral_ratio,
                )
            ).T
            rows = np.column_stack((rows, z.real, z.imag))
        if _phasors:
            # Optional observations only. Same order and normalization as the 12 leg rows.
            leg = ish[shared.sites] / shared.phase_rating_a[:, None, None]
            z = np.vstack((leg.reshape(-1, k), leg.sum(1) / shared.neutral_ratio)).T
            rows = np.column_stack((rows, z.real, z.imag))
        if _loss_parts:
            if law is None:
                parts = heat[0], heat[1], np.zeros_like(heat[0, :, :1])
            return (
                rows,
                np.stack([p.sum(axis=(0, 1)) for p in parts], axis=1),
                iteration + 1,
            )
        if _audit:
            return rows, v[:-1].copy(), iteration + 1
        return rows

    def jac(
        self,
        x,
        pv,
        v,
        *,
        leg_features=False,
        phasors=False,
        equipment=False,
        check_budget=None,
    ):
        extra = {"_leg_features": True} if leg_features else {}
        if check_budget is not None:
            extra["check_budget"] = check_budget
        if equipment:
            extra["_equipment"] = True
        if phasors:
            if not leg_features:
                raise ValueError("Leg rows required with current phasors")
            extra["_phasors"] = True
        step = _action_steps(x)
        cmd = np.vstack((x, x + np.diag(step)))
        try:
            y = self.evaluate(cmd, pv, v, **extra)
        except ArithmeticError:
            try:
                # Small voltage errors are amplified by division by the action step.
                # Settle the base and all perturbed states before taking their difference.
                y = self.evaluate(
                    cmd,
                    pv,
                    v,
                    max_iterations=1500,
                    relaxation=0.5,
                    settled_steps=12,
                    **extra,
                )
            except ArithmeticError:
                if leg_features:
                    # Keep the individual phase/neutral rows. The scalar snapshot
                    # combines them, so retry the identical perturbations in batch.
                    for damping in (0.25, 0.1):
                        try:
                            y = self.evaluate(
                                cmd,
                                pv,
                                v,
                                max_iterations=1500,
                                relaxation=damping,
                                settled_steps=12,
                                **extra,
                            )
                            break
                        except ArithmeticError:
                            continue
                    else:
                        # Independent perturbations need not settle on the same
                        # iteration. Never replace a failed column or drop a row.
                        print(f"AC split retry at slot {self.slot}", flush=True)
                        columns = []
                        for index, action in enumerate(cmd):
                            for damping in (0.5, 0.25, 0.1, 0.05):
                                try:
                                    row = self.evaluate(
                                        action,
                                        pv,
                                        v,
                                        max_iterations=1500,
                                        relaxation=damping,
                                        settled_steps=12,
                                        **extra,
                                    )
                                    break
                                except ArithmeticError:
                                    continue
                            else:
                                raise ArithmeticError(
                                    f"Unsettled leg derivative at slot {self.slot}, column {index}"
                                )
                            columns.append(row)
                        y = np.vstack(columns)
                        print(f"AC split settled at slot {self.slot}", flush=True)
                else:
                    snap = Snapshot(self.m, self.slot, self.taps, pv)
                    y = np.stack(
                        [
                            snap.evaluate(
                                action,
                                v,
                                max_iterations=1500,
                                relaxation=0.25,
                                settled_steps=12,
                            )[0]
                            for action in cmd
                        ]
                    )
        return ((y[1:] - y[0]) / step[:, None]).T


class ProposalPowerFlow:
    """Retry difficult, unexecuted proposals using the same AC residual tolerance."""

    def __init__(self, plant):
        self.plant = plant
        self.m = plant.m

    def evaluate(
        self,
        action,
        power,
        *,
        start=None,
        max_iterations=250,
        _loss_parts=False,
        _leg_features=False,
        _phasors=False,
        _equipment=False,
    ):
        extra = {}
        if _equipment:
            extra["_equipment"] = True
        if _phasors:
            extra["_phasors"] = True
        if _loss_parts:
            extra["_loss_parts"] = True
        if _leg_features:
            extra["_leg_features"] = True
        try:
            return self.plant.evaluate(
                action, power, start=start, max_iterations=max_iterations, **extra
            )
        except ArithmeticError:
            if max_iterations < 1500:
                raise
        for relaxation in (0.5, 0.25, 0.1):
            try:
                return self.plant.evaluate(
                    action,
                    power,
                    start=start,
                    max_iterations=1500,
                    relaxation=relaxation,
                    **extra,
                )
            except ArithmeticError:
                continue
        raise ArithmeticError("Proposal AC residual did not reach 1e-8 with damping")
