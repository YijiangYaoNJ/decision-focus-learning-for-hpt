"""FP64 implicit gradients of the IEEE123 G3 current-injection fixed point.

One instance belongs to one immutable training feeder. Switching a regulator
changes the numeric factors. Only the linear injection map is cached.
"""

import numpy as np
import torch

from .ac_factors import checked_factors


def _ll(v):
    return v - v.roll(-1, -1)


def _replace_first(x, first):
    return torch.cat((first.unsqueeze(-2), x[..., 1:, :]), -2)


def _max_per_case(x):
    return x.abs().flatten(1).amax(1)


class TensorAC:
    def __init__(self, m, device):
        if (
            list(m.delta_sites) != [0]
            or m.primary.shape != (6, 3)
            or m.converter_loss is None
        ):
            raise ValueError(
                "Expected G3 with delta first, five wye HPTs and current losses"
            )
        self.model = m
        self.device = device
        self.factor = checked_factors(m)
        self.operators = {}
        self.nodes = np.asarray(m.scenarios["high"][0])
        law, shared = m.converter_loss, m.shared_port
        keep = np.ones(m.original_n, bool)
        keep[m.secondary[0]] = False
        for key in (
            "port",
            "ratings",
            "primary",
            "secondary",
            "lp",
            "lm",
            "z",
            "bases",
            "lbase",
            "nominal",
        ):
            setattr(self, key, self.tensor(getattr(m, key)))
        self.bus = self.tensor(np.flatnonzero(keep))
        self.pv = self.tensor(self.nodes)
        self.pv_base = self.bases[self.pv]
        self.terminals = self.tensor(np.stack([ids for _, ids, _ in law.terminals]))
        self.src = self.tensor(m.parts[m.source][0][:3])
        self.limit = m.cfg["series_limit_pu"]
        self.delta_z = m.cfg["main_z_pu"][0] * 480**2 / (1000 * m.ratings[0, 0])
        self.series_base = self.tensor(law.series_base)
        self.shunt_base = self.tensor(law.shunt_base)
        self.se_coeff = self.tensor(law.se).unbind()
        self.sh_coeff = self.tensor(law.sh).unbind()
        weight = np.zeros((6, 1))
        weight[shared.sites, 0] = 1 / shared.phase_rating_a
        self.amp_weight = self.tensor(weight)
        self.neutral_ratio = shared.neutral_ratio
        self.mask = self.amp_weight > 0
        # Rows of the linear map are the physical injection locations. The
        # last (ground) row is eliminated only after accumulating all columns.
        nload = len(m.lp)
        mat = np.zeros((m.n + 1, nload + 54), np.complex128)
        loc = np.arange(nload)
        mat[m.lp, loc] = -1
        mat[m.lm, loc] += 1
        loc = nload + np.arange(18)
        mat[self.nodes, loc] = 1
        mat[m.primary.ravel(), loc + 18] = -1
        mat[m.secondary.ravel(), loc + 18] = 1
        mat[m.secondary.ravel(), loc + 36] = -1
        self.injections = mat[:-1]

    def tensor(self, array):
        return torch.as_tensor(np.asarray(array), device=self.device)

    def _operator(self, taps):
        m = self.model
        lu, stamps = self.factor(tuple(taps))
        if lu not in self.operators:
            src = m.parts[m.source][0][:3]
            ys = stamps[m.source][:3, :3]
            source = ys @ m.nominal[src]
            rhs = np.zeros(m.n, complex)
            rhs[src] = source
            term = np.stack([stamps[i] for i, _, _ in m.converter_loss.terminals])
            if len(self.operators) >= 32:
                self.operators.pop(next(iter(self.operators)))
            self.operators[lu] = tuple(
                self.tensor(t)
                for t in (
                    lu.solve(self.injections).T.copy(),
                    lu.solve(rhs),
                    ys,
                    source,
                    term,
                )
            )
        return self.operators[lu]

    def prepare(self, frames, generation, *, columns=5):
        """Pack independent five-second targets, including the original DC split."""
        m = self.model
        if any(f.m is not m for f in frames):
            raise ValueError("Mixed feeder instances")
        gen = np.asarray(generation, dtype=np.float64)
        if (
            gen.shape != (len(frames), columns, 18)
            or not np.isfinite(gen).all()
            or gen.min() < 0
        ):
            raise ValueError("Expected five nonnegative PV samples per phase")
        ac, dc, _ = m.shared_port.allocate(gen.reshape(-1, 18).T, gen.reshape(-1, 18).T)
        moved = np.zeros((6, 3, gen.shape[0] * columns))
        moved[m.shared_port.sites] = dc
        operators = {}
        mapped = []
        for f in frames:
            key = tuple(f.taps)
            if key not in operators:
                operators[key] = self._operator(f.taps)
            mapped.append(operators[key])
        if len(operators) == 1:
            op, v0, ys, source, mats = [
                t.expand(len(frames), *t.shape) for t in mapped[0]
            ]
        else:
            op, v0, ys, source, mats = [
                torch.stack(col) for col in zip(*mapped, strict=True)
            ]
        load = m.series[[f.slot for f in frames]]
        return (
            op,
            v0[:, None],
            ys,
            source[:, None],
            mats[:, None],
            self.tensor(load[:, None]),
            self.tensor(ac.T.reshape(gen.shape)),
            self.tensor(moved.T.reshape(-1, columns, 3, 6).swapaxes(-1, -2)),
        )

    def _terminal(self, v, mats):
        padded = torch.cat((v, torch.zeros_like(v[..., :1])), -1)
        term = padded[..., self.terminals]
        return term, (mats * term.unsqueeze(-2)).sum(-1)

    def _step(self, x, command, data, *, score=False, separate_legs=False):
        """State includes dissipation. Its derivative also enters the DC balance."""
        v, heat = x
        op, v0, ys, source, mats, base, pv, dc = data
        vl = v[..., self.lp] - v[..., self.lm].masked_fill(self.lm < 0, 0.0)
        mag = vl.abs() / self.lbase
        b = mag.clamp(0.85, 1.2)
        demand = base * (0.3 * b * b + 0.3 * b + 0.4) * (mag / b).square()
        vp = v[..., self.pv]
        mag = vp.abs() / self.pv_base
        actual = pv * (mag / mag.clamp(0.9, 1.1)).square()
        c, q = command
        ref = v[..., self.primary]
        first = ref[..., 0, :]
        ref = _replace_first(ref, first - first.mean(-1, keepdim=True))
        e = self.limit * c * ref
        current = -self._terminal(v, mats)[1][..., 4:7]
        se = e * current.conj() / 1000
        sh = torch.complex(se.real + heat - dc, -q * self.port)
        lv = v[..., self.secondary]
        branch = (1000 * sh[..., 0, :] / _ll(lv[..., 0, :])).conj()
        line = _replace_first((1000 * sh / lv).conj(), branch - branch.roll(1, -1))
        neutral = line.sum(-1, keepdim=True).abs()
        xs = current.abs() / self.series_base
        yl = _replace_first(line.abs(), branch.abs()) / self.shunt_base
        n = neutral * self.mask / self.shunt_base[:, :1]
        a0, b0, c0 = self.se_coeff
        a1, b1, c1 = self.sh_coeff
        new_heat = self.port * (
            a0 + xs * (b0 + c0 * xs) + a1 + yl * (b1 + c1 * yl) + n * (b1 + c1 * n) / 3
        )
        inj = torch.cat(
            (
                (1000 * demand / vl).conj(),
                (1000 * actual / vp).conj(),
                (e / self.z).flatten(2),
                line.flatten(2),
            ),
            -1,
        )
        vn = v0 + torch.bmm(inj, op)
        if not score:
            return vn, new_heat

        vs = vn[..., self.src]
        grid = (vs * (source - torch.bmm(vs, ys.transpose(1, 2))).conj()).real.sum(
            -1
        ) / 1000
        loss = grid - demand.real.sum(-1) + actual.sum(-1) + dc.sum((-2, -1))
        pu = torch.cat(
            (
                vn[..., self.bus].abs() / self.bases[self.bus],
                _ll(vn[..., self.secondary[0]]).abs() / 480,
            ),
            -1,
        )
        term, amps = self._terminal(vn, mats)
        hv = _ll(term[..., 0, :3]) * (0.48 / 4.16)
        low = _ll(term[..., 0, 4:7])
        iw = (hv - low) / self.delta_z
        delta = torch.cat(((hv * iw).abs(), (low * iw).abs()), -1) / (
            1000 * self.ratings[0, 0]
        )
        main = (term[..., 1:, :] * amps[..., 1:, :]).abs() / (1000 * self.ratings[1:])
        legs = torch.maximum(line.abs(), neutral / self.neutral_ratio) * self.amp_weight
        ports = torch.maximum(sh.abs() / self.port, legs)
        util = torch.cat(
            (
                delta,
                main.flatten(2),
                (se.abs() / self.port).flatten(2),
                ports.flatten(2),
            ),
            -1,
        )
        if separate_legs:
            ids = self.model.shared_port.sites
            util = torch.cat(
                (
                    util[..., :-18],
                    (sh.abs() / self.port).flatten(2),
                    (line.abs() * self.amp_weight)[..., ids, :].flatten(2),
                    (neutral / self.neutral_ratio * self.amp_weight)[..., ids, 0],
                ),
                -1,
            )
        disk = c.abs().square().flatten(2).expand(-1, v.shape[1], -1)
        rows = torch.cat(
            (loss.unsqueeze(-1), pu - 0.95, 1.05 - pu, 1 - util.square(), 1 - disk), -1
        )
        return vn, new_heat, rows

    def _solve(self, frames, commands, generation, steps):
        """Common FP64 forward solve for training VJPs and detached physical probes."""
        data = self.prepare(frames, generation)
        u = commands.detach().to(self.device, torch.float64).requires_grad_()
        if u.shape != (len(frames), 54):
            raise ValueError("Expected a 54-vector per frame")
        # The actuator clips each scalar and projects the series pair onto
        # the unit disk. Use the symmetric subgradient at exact saturation.
        a = u.reshape(-1, 1, 6, 3, 3)
        one = u.new_ones(())
        a = torch.minimum(one, torch.maximum(-one, a))
        c = torch.complex(a[..., 0], a[..., 1])
        norm = c.abs()
        norm = torch.where((norm - 1).abs() < 1e-14, one + (norm - norm.detach()), norm)
        command = c / torch.maximum(one, norm), a[..., 2]
        with torch.no_grad():
            v = self.nominal.expand(len(u), 5, -1)
            h = u.new_zeros(len(u), 5, 6, 3)
            active = torch.ones(len(u), dtype=torch.bool, device=self.device)
            iterations = torch.zeros_like(active, dtype=torch.long)
            for iteration in range(steps):
                vn, hn = self._step((v, h), command, data)
                iterations += active
                ok = (_max_per_case((vn - v) / self.bases) < 1e-8) & (
                    _max_per_case(hn - h) < 1e-9
                )
                active = active & ~ok
                # Keep the state *before* the accepted iteration. Score the
                # accepted update below, as in BatchAC.evaluate.
                v = torch.where(active[:, None, None], vn, v)
                h = torch.where(active[:, None, None, None], hn, h)
                if iteration % 4 == 3 and not active.any():
                    break
            v = torch.where(active[:, None, None], self.nominal, v)
            h = torch.where(active[:, None, None, None], 0.0, h)

        return u, v, h, command, data, active, iterations

    @torch.no_grad()
    def probe(self, frames, commands, generation, *, separate_legs=False):
        _, v, h, cmd, data, failed, _ = self._solve(frames, commands, generation, 64)
        rows = self._step((v, h), cmd, data, score=True, separate_legs=separate_legs)[2]
        return rows, failed | ~torch.isfinite(rows).all((1, 2))

    def linearize(self, frames, commands, generation):
        """One primal, bound to its own VJP. Do not retain it across parameter updates."""
        solved = self._solve(frames, commands, generation, 64)
        _, v, h, cmd, data, failed, _ = solved
        with torch.no_grad():
            rows = self._step((v, h), cmd, data, score=True)[2]
        return (
            rows,
            failed | ~torch.isfinite(rows).all((1, 2)),
            lambda fn, retain=False: self._adjoint(solved, fn, 80, retain),
        )

    @torch.no_grad()
    def feature_bank(self, frames, commands, power, *, start=None):
        """BatchAC-compatible per-frame convergence over all 13 or 55 columns."""
        n, b, _ = power.shape
        data = self.prepare(frames, power, columns=b)
        a = self.tensor(commands).double().reshape(n, -1, 6, 3, 3)
        c = torch.complex(a[..., 0], a[..., 1])
        action = c / c.abs().clamp_min(1), a[..., 2]
        v = (self.nominal if start is None else start).expand(n, b, -1)
        h = a.new_zeros(n, b, 6, 3)
        active = torch.ones(n, device=self.device, dtype=torch.bool)
        for step in range(250):
            vn, hn = self._step((v, h), action, data)
            active &= ~(
                (_max_per_case((vn - v) / self.bases) < 1e-8)
                & (_max_per_case(hn - h) < 1e-9)
            )
            v = torch.where(active[:, None, None], vn, v)
            h = torch.where(active[:, None, None, None], hn, h)
            if step % 4 == 3 and not active.any():
                break
        if active.any():
            raise ArithmeticError("Use the original per-case damped feature solver")
        vn, _, rows = self._step((v, h), action, data, score=True, separate_legs=True)
        if not torch.isfinite(rows).all():
            raise ArithmeticError("Invalid feature bank")
        return rows, vn

    def feedback(
        self, frames, commands, generation, score, *, steps=64, adjoint_steps=80
    ):
        """Return each example's gradient. Reject unsettled states for CPU replay."""
        return self._adjoint(
            self._solve(frames, commands, generation, steps), score, adjoint_steps
        )

    def _adjoint(
        self, solved, score, adjoint_steps, retain=False, *, separate_legs=False
    ):
        u, v, h, command, data, active, iterations = solved
        state = v.requires_grad_(), h.requires_grad_()
        vn, hn, rows = self._step(
            state, command, data, score=True, separate_legs=separate_legs
        )
        fields = score(rows)
        cost = fields[:, 0].sum()
        rhs = torch.autograd.grad(cost, state, retain_graph=True)
        # Fixed-point transpose solve in real coordinates. PyTorch implements
        # the corresponding real VJP for complex phasors and a real scalar loss.
        lam = rhs
        for j in range(adjoint_steps):
            jt = torch.autograd.grad((vn, hn), state, lam, retain_graph=True)
            new = tuple(c + d for c, d in zip(rhs, jt, strict=True))
            if j % 4 == 3 or j == adjoint_steps - 1:
                error = torch.stack(
                    [
                        _max_per_case(a - b) / (1 + _max_per_case(a))
                        for a, b in zip(lam, new, strict=True)
                    ]
                ).amax(0)
                if (error < 1e-10).all():
                    break
                if j == adjoint_steps - 1:
                    break
            lam = new
        (grad,) = torch.autograd.grad(
            (cost, vn, hn), u, (torch.ones_like(cost), *lam), retain_graph=retain
        )
        failed = (
            active
            | ~(error < 1e-10)
            | ~torch.isfinite(grad).all(1)
            | ~torch.isfinite(fields).all(1)
        )
        return (
            grad,
            fields.detach(),
            dict(
                failed=failed,
                iterations=iterations,
                adjoint_steps=j + 1,
                residual=error.detach(),
                rows=rows.detach(),
                voltage=vn.detach(),
            ),
        )
