"""Per-limit physical penalties, temporal credit assignment and AC adjoints."""

import numpy as np
import torch

from hpt.physics.power_flow import BatchAC, ProposalPowerFlow
from hpt.physics.safety import disk


def peak_weights(peak, fraction):
    """Empirical upper-tail CVaR, including a fractional observation at the cutoff."""
    mass = peak.numel() * fraction
    ranks = torch.arange(peak.numel(), device=peak.device, dtype=peak.dtype)
    weights = (mass - ranks).clamp(0, 1) / fraction
    return torch.zeros_like(peak).scatter(
        0, peak.detach().argsort(descending=True, stable=True), weights
    )


def smooth_cost(
    rows,
    n,
    dual,
    tau,
    alpha,
    *,
    tail_weight=0.0,
    tail_fraction=None,
    peak_scale=None,
    local_weight=0.0,
):
    # t=0 is held by the previous command. This constant is supplied by
    # the caller and cannot differentiate through the newly proposed action.
    v = -rows[:, :, 1 : 1 + n].amin(-1)
    o = (1 - rows[:, :, 1 + n : -18].amin(-1)).clamp_min(1.0e-12).sqrt() - 1
    area = v.relu().mean(1)
    peak = o.relu().amax(1)
    voltage = (1 - torch.exp(-v.relu() / 0.0005)).mean(1)
    duration = (1 - torch.exp(-o.relu() / 0.002)).mean(1)
    tail = tau + (peak - tau).relu() / (1 - alpha)
    pieces = torch.stack((voltage, area / 0.005, duration, tail / 0.05), 1)
    power = rows[:, :, 0].mean(1)
    cost = power / 100 + pieces @ dual
    if tail_fraction is not None:
        # Use the five-second maximum on each trajectory before ranking states.
        if peak_scale is None:
            peak_scale = peak_weights(peak, tail_fraction)
        cost = cost + peak_scale * (peak - tau).relu() / 0.05
    if tail_weight:
        # Last lead still belongs to this command at a one-second release lag.
        severities = ((o - tau).relu() / 0.05).square()
        cost = cost + tail_weight * (severities.sum(1) + severities[:, -1]) / (
            o.shape[1] + 1
        )
    fields = (
        power,
        (v > 0).double().sum(1),
        area * 5,
        (o > 1e-7).double().sum(1),
        peak,
        tail,
    )
    if local_weight:
        # Separate phase and neutral limits. Charge each active row across the
        # hold, including its own temporal peak and end-of-hold headroom.
        limits = rows[:, :, 1 + n : -18]
        assert limits.shape[-1] == 94
        usage = (1.0 - limits).clamp_min(1.0e-12).sqrt()
        excess = (usage - 1.0).relu() / 0.01
        end = ((usage[:, -1] - 0.99).relu() / 0.01).square()
        local = local_weight * (
            excess.mean(1) + excess.amax(1).square() + 0.25 * end
        ).sum(1)
        cost = cost + local
        fields = (*fields, local)
    return torch.stack((cost, *fields), 1)


def tail_frame(frame, idx):
    # Windows start on a quarter hour; only the last covered second can cross.
    if (int(idx) + 1) % 180:
        return frame
    return BatchAC(frame.m, frame.slot + 1, frame.taps)


def replay(frame, idx, u, power, *, legs=False):
    def solve(f, p):
        return ProposalPowerFlow(f).evaluate(
            u, p, max_iterations=1500, _leg_features=legs
        )

    end = tail_frame(frame, idx)
    if frame is end:
        return solve(frame, power)
    return np.vstack((solve(frame, power[:4]), solve(end, power[4:])))


def adjoint(
    engine,
    frames,
    idx,
    commands,
    power,
    dual,
    tau,
    alpha,
    *,
    project,
    tail_weight=0.0,
    tail_fraction=None,
    local_weight=0.0,
):
    """Single forward solve, with extra blocks only for transitions to a new load."""
    n = 2 * frames[0].m.original_n
    tails = [tail_frame(f, i) for f, i in zip(frames, idx, strict=True)]
    cross = [i for i, f in enumerate(frames) if tails[i] is not f]
    size = len(frames)
    stack = frames + [tails[i] for i in cross]
    ix = list(range(size)) + cross
    batch = power[ix].copy()
    for j, i in enumerate(cross):
        batch[size + j] = power[i, -1]
        batch[i, -1] = power[i, -2]
    solution = engine._solve(stack, torch.from_numpy(commands[ix]), batch, 64)

    def score(y):
        states = y[:size]
        if cross:
            states = states.clone()
            states[cross, -1] = y[size:, -1]
        z = smooth_cost(
            states,
            n,
            dual.to(states.device),
            tau,
            alpha,
            tail_weight=tail_weight,
            tail_fraction=tail_fraction,
            local_weight=local_weight,
        )
        return torch.cat([z, z.new_zeros(len(cross), z.shape[1])])

    legs = bool(local_weight)
    full, z, info = engine._adjoint(
        solution, score, 80, retain=project, separate_legs=legs
    )
    failed = info["failed"].clone()
    energy = full.clone()
    if project and ((z[:size, 2:6] > 0).any() or (legs and (z[:size, 7] > 0).any())):

        def loss(y):
            return score(y)[:, 1:2] / 100

        energy, _, aux = engine._adjoint(solution, loss, 80, separate_legs=legs)
        failed |= aux["failed"]
    for j, i in enumerate(cross):
        full[i] += full[size + j]
        energy[i] += energy[size + j]
        failed[i] |= failed[size + j]
    full, energy, z, failed = (v.detach().cpu() for v in (full, energy, z, failed))
    scale = None
    if tail_fraction is not None and failed[:size].any():
        # A replacement can also change other samples' ranks. Recompute their
        # adjoints if their tail coefficients change, keeping the full batch.
        peaks = z[:size, 5].clone()
        initial = peak_weights(peaks, tail_fraction)
        for i in np.flatnonzero(failed[:size].numpy()):
            y = torch.from_numpy(replay(frames[i], idx[i], commands[i], power[i])[None])
            peaks[i] = smooth_cost(y, n, dual, tau, alpha)[0, 5]
        scale = peak_weights(peaks, tail_fraction)
        failed[:size] |= scale != initial
    for i in np.flatnonzero(failed[:size].numpy()):
        f, u, p = frames[i], commands[i], power[i]
        y = torch.tensor(replay(f, idx[i], u, p, legs=legs)[None], requires_grad=True)
        val = smooth_cost(
            y,
            n,
            dual,
            tau,
            alpha,
            tail_weight=tail_weight,
            tail_fraction=tail_fraction,
            peak_scale=None if scale is None else scale[i],
            local_weight=local_weight,
        )
        dy = torch.autograd.grad(val[0, 0], y)[0][0].numpy()
        jac = np.stack(
            [
                (tails[i] if t == 4 else f).jac(u, p[t], None, leg_features=legs)
                for t in range(5)
            ]
        )
        full[i] = torch.from_numpy(np.einsum("ij,ijk->k", dy, jac))
        energy[i] = torch.from_numpy(jac[:, 0].mean(0) / 100)
        z[i] = val[0].detach()
    g = full[:size].numpy()
    energy = energy[:size].numpy()
    safety = g - energy
    dot = (energy * safety).sum(1)
    norm = np.square(safety).sum(1)
    conflict = (dot < 0) & (norm > 1e-16)
    if project:
        g = (
            g
            - np.where(conflict, dot / np.maximum(norm, 1.0e-16), 0.0)[:, None] * safety
        )
    if not np.isfinite(g).all() or not torch.isfinite(z).all():
        raise FloatingPointError("Nonfinite held-action gradient")
    return g, z[:size].numpy(), int(failed[:size].sum()), int(conflict.sum())


def coordination_target(frame, idx, command, old, power, cfg):
    """Offline only. Local minimum-change QP, accepting only AC-feasible labels."""
    from scipy.optimize import minimize

    end = tail_frame(frame, idx)
    radius = cfg["teacher_radius"]
    lo = np.maximum.reduce([command - radius, old - 0.45, np.full(54, -1.0)])
    hi = np.minimum.reduce([command + radius, old + 0.45, np.ones(54)])
    if (lo > hi).any():
        return None, "bounds"
    u = command.copy()
    try:
        for k in range(cfg["teacher_steps"] + 1):
            y = replay(frame, idx, u, power)
            if not np.isfinite(y).all():
                return None, "nonfinite"
            if y[:, 1:].min() >= -1.0e-10:
                return (u, "accepted") if k else (None, "safe")
            if k == cfg["teacher_steps"]:
                break
            # Separate phase and neutral currents for the local linear model.
            # Cold verification above uses the exact original combined constraints.
            cuts, limits = [], []
            energy = np.zeros(54)
            for t, p in enumerate(power):
                f = end if t == 4 else frame
                state, v, _ = f.evaluate(
                    u, p[None], max_iterations=1500, _audit=True, _leg_features=True
                )
                jac = f.jac(u, p, v[:, 0], leg_features=True)
                energy += jac[0] / len(power)
                active = state[0, 1:] < 0.002
                cuts.append(jac[1:][active])
                limits.append(2.0e-5 - state[0, 1:][active])
            A, b = np.vstack(cuts), np.concatenate(limits)
            shift = u - command + cfg["teacher_energy"] * energy
            # Closest feasible move to the proposal, with a first-order loss term.
            sol = minimize(
                lambda d: (0.5 * d @ d + shift @ d, d + shift),
                np.zeros(54),
                jac=True,
                bounds=list(zip(lo - u, hi - u)),
                method="SLSQP",
                constraints=[
                    dict(type="ineq", fun=lambda d: A @ d - b, jac=lambda d: A)
                ],
                options=dict(maxiter=16, ftol=1.0e-10),
            )
            if not np.isfinite(sol.x).all():
                return None, "numerical"
            u = disk(u + sol.x)[0]
            if (u < lo - 1.0e-8).any() or (u > hi + 1.0e-8).any():
                return None, "bounds"
    except ArithmeticError:
        return None, "ac_error"
    return None, "unverified"
