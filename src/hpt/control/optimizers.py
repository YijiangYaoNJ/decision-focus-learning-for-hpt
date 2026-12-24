"""Classical comparators under the same measurements and dispatch clock."""

from time import perf_counter

import numpy as np
import osqp
from scipy.sparse import csc_matrix, eye, vstack

from hpt.physics.metrics import phase_power
from hpt.physics.power_flow import ProposalPowerFlow, Snapshot
from hpt.physics.safety import disk

from .clock import CHANGE


def qp(x, y, J, radius, restore=False):
    # Linearized constraints with a small common numerical guard. Voltage and
    # utilization safety is independently verified on the nonlinear network.
    guard = 2e-5
    A = vstack([csc_matrix(J[1:]), eye(54)], format="csc")
    lo = np.r_[guard - y[1:], np.maximum(-radius, -1 - x)]
    hi = np.r_[np.full(len(y) - 1, np.inf), np.minimum(radius, 1 - x)]
    prob = osqp.OSQP()
    prob.setup(
        P=eye(54, format="csc") * 10,
        q=np.zeros(54) if restore else J[0],
        A=A,
        l=lo,
        u=hi,
        verbose=False,
        eps_abs=2e-6,
        eps_rel=2e-6,
        max_iter=5000,
        polishing=True,
    )
    r = prob.solve()
    if r.info.status_val not in (1, 2):
        return None, r.info.status
    return np.clip(x + r.x, -1, 1), r.info.status


class Deadline(Exception):
    pass


class FirstOffer(Exception):
    pass


def local_droop(plant, old, state, deadband=0.02):
    """Raw local rule before any optional comparison with the old command."""
    v = state["v"][plant.m.secondary].copy()
    v[0] -= v[0].mean()
    err = 1 - abs(v) / plant.m.bases[plant.m.secondary] / (
        1 + 0.1 * old.reshape(6, 3, 3)[:, :, 0]
    )
    step = np.sign(err) * np.maximum(abs(err) - deadband, 0.0)
    a = np.zeros((6, 3, 3))
    a[:, :, 0] = np.clip(6 * step, -1, 1)
    a[:, :, 2] = np.clip(2 * step, -0.25, 0.25)
    return a.ravel()


def sequential_point(arm, plant, old, past, path, margin):
    """Current-state sensitivity control or first feasible, changed sequential-QP command."""
    first_change = CHANGE
    fixed = old
    start = perf_counter()

    def check():
        if perf_counter() - start >= 5:
            raise Deadline()

    events = []
    pv = phase_power(past[-1])
    f = Snapshot(plant.m, plant.slot, plant.taps, pv)
    Jx = J = None

    def derivative(x):
        nonlocal Jx, J
        check()
        if Jx is None or not np.array_equal(Jx, x):
            f.at(x)
            J = plant.jac(x, pv, f.last_v)
            Jx = x.copy()
        return J

    weather = np.atleast_2d(pv)
    if arm == "scenario":
        weather = phase_power(np.vstack((past[-1], path)))
    weather, weights = np.unique(weather, axis=0, return_counts=True)
    rows = {}
    voltage_rows = 2 * (plant.m.original_n - 3 + 3)
    best_key = None

    def evaluate(x):
        nonlocal best_key
        check()
        key = x.tobytes()
        if key in rows:
            return rows[key]
        if arm == "scenario":
            y = plant.evaluate(x, weather)
            value = np.r_[np.average(y[:, 0], weights=weights), y[:, 1:].min(0)]
        else:
            value = f.at(x)
        physical_ok = min(value[1:]) >= 0
        if margin:
            value = value.copy()
            value[1 : 1 + voltage_rows] -= margin
        score = (max(0.0, -min(value[1 : 1 + voltage_rows])), value[0])
        if physical_ok and (
            best_key is None
            or score[0] < best_key[0] - 1e-9
            or (abs(score[0] - best_key[0]) <= 1e-9 and score[1] < best_key[1] - 1e-7)
        ):
            # A cold single-case acceptance check independent of the batch model.
            actual, _ = f.evaluate(x)
            if min(actual[1:]) >= 0:
                events.append((perf_counter() - start, x.copy(), value[0]))
                best_key = score
                if first_change is not None and np.max(abs(x - old)) > first_change:
                    raise FirstOffer()
        rows[key] = value
        return value

    status = "finished"
    try:
        y = evaluate(old)

        alt = evaluate(fixed)
        x = events[-1][1] if events else (old if min(y[1:]) >= min(alt[1:]) else fixed)
        if arm in ("sensitivity", "scenario"):
            # Common-Jacobian successive QP; each line-search point is rescored
            # on every distinct future using nonlinear AC (including current PV).
            for _ in range(8 if arm == "scenario" else 1):
                y = evaluate(x)
                gradient = derivative(x)
                if arm == "sensitivity":
                    gradient = gradient.copy()
                    gradient[0] = (
                        10 * x
                    )  # minimum absolute effort under linearized limits
                trial, status = qp(
                    x, y, gradient, 1, restore=arm != "sensitivity" and min(y[1:]) < 0
                )
                if trial is None or np.max(abs(trial - x)) < 2e-4:
                    break
                merit = lambda z: z[0] + 1e6 * max(0, 2e-5 - min(z[1:]))
                for alpha in (1, 0.5, 0.25, 0.125, 0.0625):
                    proposal = x + alpha * (trial - x)
                    if merit(evaluate(proposal)) < merit(y) - 1e-5:
                        x = proposal
                        break
                else:
                    break
    except (Deadline, ArithmeticError, FirstOffer) as err:
        status = type(err).__name__
    due = [e for e in events if e[0] <= 5]
    return (due[-1][1] if due else old), status


def classical_offer(arm, frame, old, h, pred, net, margin, started, timings):
    """Share the frozen seven PV paths, without any learned feasible region."""
    from hpt.control import graph_margin, joint_region
    from hpt.control.coordination import sequential

    models, scale = net
    pv, _ = graph_margin.uncertain_paths(
        *models, h, pred, frame, old, ProposalPowerFlow(frame)
    )
    reserve = np.repeat([0.002, 0.006, 0.010], [46, 36, 12])
    if arm in ("AnalyticSOCP", "EnhancedSOCP"):
        obs = None if arm == "AnalyticSOCP" else {}
        params = joint_region.analytic_cones(
            frame, old, phase_power(pv), reserve, observations=obs
        )
        if obs is not None:
            params = graph_margin.analytic_shunt_guards(params, old, obs, scale)
        cmd, status, _ = joint_region.solve(old, *params, margin, compact=True)
        cmd = disk(cmd)[0]
    elif arm in ("ACOPF", "FirstIPOPT"):
        from .acopf import ScenarioOPF

        problem = ScenarioOPF(
            frame, old, phase_power(pv), margin, started, first_new=arm == "FirstIPOPT"
        )
        cmd, status = problem.optimize()
        if timings is not None:
            timings[:] = [problem.changed, problem.best_s]
    else:
        info = {}
        cmd, status = sequential(
            frame,
            old,
            h,
            pv[1:],
            margin + 0.0015 * scale,
            started,
            "MarginQP",
            info,
            None,
            qp=qp,
            reserve=reserve * scale,
            limit=0.45,
        )
        if timings is not None:
            timings[:] = [info["first_s"], info["best_s"]]
        status += "/" + (
            "none"
            if info["best_s"] is None
            else "hold"
            if np.max(abs(cmd - old)) <= 1.0e-6
            else "new"
        )
    return cmd, status, 1.0, float(np.max(abs(cmd - old)))
