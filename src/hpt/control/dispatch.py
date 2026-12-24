"""One shared graph-to-cone map for inference and decision-focused training."""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from hpt.control import graph_margin as graph
from hpt.control import joint_region as region
from hpt.control.region_risk import EQUIPMENT, residual_bank
from hpt.data.panel import INPUTS, WEIGHTS, context, settings
from hpt.physics.metrics import phase_power
from hpt.physics.power_flow import ProposalPowerFlow
from hpt.physics.safety import disk


@lru_cache(6)
def weather(fold=-1):
    head = graph.Quantiles().double()
    states = torch.load(WEIGHTS / "quantiles.pt", map_location="cpu", weights_only=True)
    head.load_state_dict(states[fold])
    return residual_bank(INPUTS / "bank.npz", fold), head.eval()


def model(arm, seed, role="selected", checkpoint=None):
    """S9 reuses S8 weights with preventive shunt cones; S13 and S14 start at S12."""
    source = "S8" if arm == "S9" else arm
    if checkpoint is None:
        index = pd.read_csv(WEIGHTS / "index.csv")
        entry = index[
            (index.model == source) & (index.seed == seed) & (index.role == role)
        ]
        state = torch.load(
            WEIGHTS / entry.file.item(), weights_only=True, map_location="cpu"
        )
    else:
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if "model" in state:
            if state["arm"] != arm or state["seed"] != seed:
                raise ValueError("checkpoint mismatch")
            state = state["model"]
    plant, _ = context()
    sites = plant.shared_port.sites
    cfg = settings()
    base = graph.SplitRegion(sites).double()
    head = graph.ConvexCorrection("D").double()
    head.port = graph.ScenarioCapacity(sites, cfg["capacity_floor"]).double()
    head.residual = graph.RiskResidual(plant).double()
    if arm in ("S12", "S13", "S14"):
        head.row_reserve = graph.RowReserve().double()
    if arm in ("S13", "S14"):
        head.sharing = graph.DirectionalSharing().double()
    if arm == "S14":
        head.slack_prices = cfg["split_slack"]
    net = torch.nn.ModuleList([base, head])
    net.load_state_dict(state, strict=True)
    return net.eval()


def tangent(frame, old, pv, *, scenarios=False, warm=None, leg_data=None):
    power = phase_power(pv)
    extra = {"_phasors": True} if leg_data is not None else {}
    try:
        if warm is None:
            rows, v, _ = frame.evaluate(
                old, power, _audit=True, _leg_features=True, **extra
            )
        else:
            # Preserve the original ordering and all seven trajectories, even at clipping.
            _, first, inv = np.unique(
                pv, axis=0, return_index=True, return_inverse=True
            )
            rows, v, _ = frame.evaluate(
                old,
                power[first],
                warm.get("start"),
                _audit=True,
                _leg_features=True,
                **extra,
            )
            inv = inv.ravel()
            rows, v = rows[inv], v[:, inv]
        start = v[:, 0]
    except ArithmeticError:
        rows = ProposalPowerFlow(frame).evaluate(
            old, power, max_iterations=1500, _leg_features=True, **extra
        )
        start = None
    jac = frame.jac(
        old, power[0], start, leg_features=True, **({"phasors": True} if extra else {})
    )
    if extra:
        leg_data.update(
            phasor=rows[:, -24:].reshape(-1, 2, 12).transpose(0, 2, 1),
            current_j=jac[-24:].reshape(2, 12, 54).transpose(1, 0, 2),
        )
        rows, jac = rows[:, :-24], jac[:-24]
        np.testing.assert_allclose(
            1 - (leg_data["phasor"] ** 2).sum(2), rows[:, -30:-18], atol=1e-9
        )
    a = 1 + 2 * frame.m.original_n
    base = rows[:6].min(0)
    x, basis = region.region_inputs(
        frame.m.shared_port.sites, old, pv[:6], base[a:-18], jac[a:-18]
    )
    if scenarios:
        return x, basis, rows.min(0), jac, rows
    return x, basis, base, jac


def features(
    frame,
    old,
    hist,
    pred,
    models,
    *,
    full=False,
    port=None,
    risk_input=None,
    leg_data=None,
):
    ac = ProposalPowerFlow(frame)
    pv, _ = graph.uncertain_paths(
        *models, hist, pred, frame, old, ac, risk_input=risk_input
    )
    _, basis, base, jac, rows = tangent(
        frame, old, pv, scenarios=True, leg_data=leg_data
    )
    x, _, edges = graph.graph_features(frame.m.shared_port.sites, hist, rows, jac)
    if full:
        if risk_input is not None:
            risk_input["ac_rows"] = rows
        if port is not None:
            return x, edges, base, jac, basis, rows[:, EQUIPMENT][:, port.rows]
        return x, edges, base, jac, basis
    return x, edges, jac[EQUIPMENT], basis


@torch.no_grad()
def dispatch_region(frame, old, h, pred, net, margin, *, prevention=None, audit=None):
    base, head, models = net
    port = getattr(head, "port", None)
    info = {} if hasattr(head, "residual") else None
    legs = {} if prevention == "S11" else None
    x, edge, m, J, B, *extra = features(
        frame,
        old,
        h,
        pred,
        models,
        full=True,
        port=port,
        risk_input=info,
        leg_data=legs,
    )
    reserve = None
    if info is not None:
        reserve, capacity = head.residual.protection(
            *(
                torch.from_numpy(info[k][None]).double()
                for k in ("aux", "weather", "dp")
            ),
            torch.from_numpy(x[None]),
            torch.from_numpy(old[None]),
            torch.from_numpy(extra[0][None]),
            port,
        )
    params = graph.cone_rows(
        base,
        head,
        torch.from_numpy(x[None]),
        torch.from_numpy(edge[None]),
        m,
        J,
        B,
        reserve,
        anchored=legs is not None,
    )
    if port is not None:
        protected = (
            capacity
            if info is not None
            else port(torch.from_numpy(extra[0][None]), torch.from_numpy(old[None]))
        )[0]
        params = port.append(params, old, J, extra[0][0], protected)
    if legs is not None:
        shunt = info["ac_rows"][:, EQUIPMENT][:, 64:82]
        params = graph.current_cones(
            params, old, J, **legs, shunt_now=shunt[0], shunt_min=shunt.min(0)
        )
    elif prevention:
        rows = info["ac_rows"]
        params = graph.preventive_cones(params, old, J, rows[:, EQUIPMENT])

    u, status, slack = _solve_region(head, old, params, margin, J, x)
    if audit is not None:
        # Diagnostic only. Nothing in this branch modifies the chosen command.
        if hasattr(head, "slack_prices"):
            params, local = graph.split_limits(
                params, old, J, x, port, head.slack_prices
            )
            audit["groups"] = local[0]
        inputs = [
            torch.from_numpy(info[k][None]).double() for k in ("aux", "weather", "dp")
        ]
        low, high = head.residual.bounds(
            *inputs, torch.from_numpy(x[None]), torch.from_numpy(old[None])
        )
        audit.update(
            params=params,
            slack=slack,
            low=low[0].numpy(),
            high=high[0].numpy(),
            rows=info["ac_rows"],
            reserve=reserve[0].numpy(),
            delta=u - old,
        )
    return disk(u)[0], status, 1.0, np.max(abs(u - old))


def _solve_region(head, old, params, margin, J, x, *, tape=None):
    local = None
    if hasattr(head, "slack_prices"):
        params, local = graph.split_limits(
            params, old, J, x, head.port, head.slack_prices
        )
    return region.solve(old, *params, margin, tape=tape, compact=True, local=local)
