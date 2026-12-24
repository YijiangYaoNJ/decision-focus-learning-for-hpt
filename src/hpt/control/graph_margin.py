"""Prediction-conditioned graph margins. All features are available before issuance."""

import numpy as np
import torch
from torch import nn

from hpt.physics.metrics import CAP, phase_power

from .joint_region import layout
from .observations import feature
from .region_risk import EQUIPMENT, row_features


class Quantiles(nn.Module):
    """Ordered residual quantiles on top of the common, frozen TCN point head."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 90))

    def forward(self, x):
        p = x[..., 18:].reshape(*x.shape[:-1], 5, 6)
        mid, lo, hi = self.head(x).reshape(*p.shape, 3).unbind(-1)
        center = p + 0.045 * mid.tanh()
        return torch.stack(
            (
                center - 0.06 * nn.functional.softplus(lo),
                center,
                center + 0.06 * nn.functional.softplus(hi),
            ),
            -1,
        ).clamp(0, 1)


def uncertain_paths(
    bank, head, h, point, frame, old, ac, *, warm=None, risk_input=None
):
    ctx = feature(h)
    x = torch.from_numpy(np.r_[ctx, point.ravel()]).double()
    q = head(x).detach().numpy()
    _, ids = bank.tree.query(ctx, k=64)
    residual = bank.errors[ids]
    # Transform entire historical trajectories with a common rank-preserving
    # piecewise linear calibration per station/lead. Retain the joint copula.
    a, b, c = np.quantile(residual, [0.05, 0.5, 0.95], axis=0)
    center = q[..., 1]
    slope = np.where(
        residual >= b,
        (q[..., 2] - center) / np.maximum(c - b, 0.002),
        (center - q[..., 0]) / np.maximum(b - a, 0.002),
    )
    paths = np.clip(center + (residual - b) * np.clip(slope, 0.5, 3.0), 0.0, 1.0)
    change = paths - point
    total = (change @ CAP).mean(1)
    local = change.reshape(len(paths), -1)
    opposing = (change.max(2) - change.min(2)).max(1)
    # Determine which complete path stresses a tight equipment row most.
    now = h[-1].astype(float)
    step = np.where(now > 0.99, -0.001, 0.001)
    probes = np.vstack((now, now + np.diag(step)))
    power = phase_power(probes)
    if warm is None:
        m = ac.evaluate(old, power, max_iterations=1500, _leg_features=True)[
            :, EQUIPMENT
        ]
    else:
        try:
            rows, v, _ = frame.evaluate(old, power, _audit=True, _leg_features=True)
            warm["start"] = v[:, 0]
            m = rows[:, EQUIPMENT]
        except ArithmeticError:
            m = ac.evaluate(old, power, max_iterations=1500, _leg_features=True)[
                :, EQUIPMENT
            ]
    dp = (m[1:] - m[0]) / step[:, None]
    stress = -((paths - now) @ dp) / np.maximum(m[0], 0.02)
    scores = [stress.max((1, 2)), total, -total, local.max(1), -local.min(1), opposing]
    keep = []
    for val in scores:
        val = val.copy()
        val[keep] = -np.inf
        keep.append(int(val.argmax()))
    if risk_input is not None:
        # Fixed ordering follows the six weather channels, not device IDs.
        linked = np.abs(dp).argmax(1)
        recent = np.diff(h[-11:], axis=0)
        moves = np.abs(recent).max(0)
        rates = recent[-1]
        width = np.maximum(np.std(h[-11:], axis=0), moves)
        aux = np.stack(
            (now, ctx[6:12], ctx[12:], rates, width, m[0, linked], np.abs(dp).max(1)),
            axis=-1,
        )
        risk_input.update(
            aux=aux,
            weather=np.stack(
                (point, paths[keep].min(0), paths[keep].max(0), q[..., 0], q[..., 2]),
                axis=-1,
            ),
            dp=dp,
        )
    return np.vstack((now, point, paths[keep].reshape(-1, 6))), q


def graph_features(sites, h, rows, jac):
    x, lower = row_features(sites, h, rows)
    units = layout(tuple(sites))[0]
    coupling = np.square(jac[EQUIPMENT].reshape(94, 6, 9)).sum(-1)
    link = np.zeros((6, 6))
    np.add.at(link, units, coupling)
    link = np.sqrt(link)
    link /= np.maximum(link.sum(1, keepdims=True), 1e-10)
    return x, lower, link


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.Linear(64, 192)
        self.out = nn.Linear(64, 64)
        self.norm = nn.LayerNorm(64)

    def forward(self, x, edge):
        q, k, v = self.map(x).reshape(-1, 6, 3, 4, 16).permute(2, 0, 3, 1, 4)
        logits = (q @ k.transpose(-1, -2)) * 0.25 + 0.45 * torch.log(
            0.01 + edge[:, None]
        )
        y = (logits.softmax(-1) @ v).transpose(1, 2).reshape(-1, 6, 64)
        return self.norm(x + self.out(y))


class GraphMargin(nn.Module):
    """94 rows -> 6 device nodes -> 94 rows, sharing phase/neutral context."""

    channels = 10

    def __init__(self, sites):
        super().__init__()
        owner = torch.from_numpy(layout(tuple(sites))[0]).long()
        self.register_buffer("owner", owner)
        pool = nn.functional.one_hot(owner, 6).T.double()
        self.register_buffer("pool", pool / pool.sum(-1, keepdim=True))
        self.embed = nn.Sequential(nn.Linear(66, 64), nn.SiLU(), nn.Linear(64, 64))
        self.blocks = nn.ModuleList([Attention(), Attention()])
        self.output = nn.Sequential(
            nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, self.channels)
        )
        with torch.no_grad():
            self.output[-1].weight.mul_(0.1)
            self.output[-1].bias.zero_()

    def row_context(self, x, edge):
        local = self.embed(x)
        # Include the most stressed row, even if most phases have slack.
        risk = x[..., 16:21].amin(-1)
        weight = (1.0 + 8.0 * (-risk.clamp_min(0) * 10.0).exp()).unsqueeze(
            -2
        ) * self.pool
        node = (weight / weight.sum(-1, keepdim=True)) @ local
        for block in self.blocks:
            node = block(node, edge)
        return torch.cat((local, node[:, self.owner]), -1)

    def row_output(self, x, edge):
        return self.output(self.row_context(x, edge))

    def forward(self, x, edge):
        raw = self.row_output(x, edge)
        # Keep a causal floor and let higher PV spread enlarge local protection.
        spread = (x[..., 26:31] + x[..., 31:36]).clamp(0.0, 2.0) * 0.1
        # Indices in row_features are 15 ids, now, nominal, change, down, up.
        anchor = 0.006 + 0.10 * spread
        r = (0.0005 + anchor * torch.exp(2.0 * torch.tanh(raw[..., :5]))).clamp_max(0.5)
        offset = 0.04 * torch.tanh(raw[..., 5:6])
        gain = 0.15 + 0.7 * raw[..., 6:7].sigmoid()
        correction = 0.45 * torch.tanh(raw[..., 7:])
        return torch.cat((r, offset, gain, correction), -1)


class SupervisedRegion(GraphMargin):
    """A signed intercept and three nonnegative curvatures per equipment row.

    The graph is evaluated once per operating state. Only the linear action
    model and the three squared projections vary across candidate commands.
    """

    channels = 4

    def physical(self, context, linear, phi):
        raw = self.output(context)
        bias = 0.1 * raw[:, None, :, 0]
        curvature = nn.functional.softplus(raw[:, None, :, 1:])
        return linear + bias - (phi * curvature).sum(-1)

    def forward(self, x, edge, linear, phi):
        return self.physical(self.row_context(x, edge), linear, phi)


class SplitRegion(SupervisedRegion):
    """Forecast-AC margin and a shared-state, nonnegative reserve per equipment row."""

    def __init__(self, sites):
        super().__init__(sites)
        self.reserve = nn.Sequential(nn.Linear(128, 48), nn.SiLU(), nn.Linear(48, 1))
        with torch.no_grad():
            self.reserve[-1].weight.mul_(0.1)
            self.reserve[-1].bias.fill_(-2.0)

    def parts(self, x, edge, linear, phi):
        context = self.row_context(x, edge)
        physical = self.physical(context, linear, phi)
        # The same reserve shifts all candidate margins, preserving concavity in u.
        risk = 0.005 * nn.functional.softplus(self.reserve(context).transpose(1, 2))
        return physical, risk.expand_as(physical)

    def forward(self, x, edge, linear, phi):
        physical, risk = self.parts(x, edge, linear, phi)
        return physical - risk


class ConvexCorrection(nn.Module):
    """Convex violation residual on top of frozen SplitRegion coefficients."""

    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.map = (
            nn.Linear(12, 4)
            if arm == "A"
            else nn.Sequential(nn.Linear(12, 12), nn.SiLU(), nn.Linear(12, 4))
        )
        self.fixed = nn.Parameter(torch.zeros(2)) if arm == "A" else None
        last = self.map if arm == "A" else self.map[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        if arm == "D":
            self.risk_gain = nn.Linear(12, 1)
            nn.init.zeros_(self.risk_gain.weight)
            nn.init.zeros_(self.risk_gain.bias)

    @staticmethod
    def inputs(x, risk):
        nominal = x[..., 16:21].amin(-1)
        spread = x[..., 26:36].amax(-1)
        return torch.cat(
            (
                x[..., :9],
                nominal[..., None],
                spread[..., None],
                risk[:, 0, :, None] * 10,
            ),
            -1,
        )

    def coefficients(self, state):
        b, l, h, k = self.map(state).unbind(-1)
        if self.fixed is not None:
            l, h = self.fixed[0].expand_as(l), self.fixed[1].expand_as(h)
        gain = (
            4 * self.risk_gain(state).squeeze(-1).tanh()
            if self.arm == "D"
            else torch.zeros_like(b)
        )
        return 0.02 * b, 0.1 * l, 0.02 * nn.functional.softplus(h), 0.05 + 0.1 * k, gain

    def forward(self, state, t, physical, risk):
        b, l, h, k, a = (v[:, None, :] for v in self.coefficients(state))
        nominal = physical + b + l * t - h * (-t - k).relu()
        reserve = risk * (1 - a * t).relu() if self.arm == "D" else risk
        return nominal, reserve


class RowReserve(nn.Module):
    """One causal optimistic-error quantile per equipment row. Zero at S9 start."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, context):
        return 0.12 * self.head(context).squeeze(-1).tanh().clamp_min(0.0)

    def pinball(self, context, linear, ac, level):
        # Both terms are squared capacity *margins*, so positive error is unsafe.
        error = (linear - ac).detach().clamp_min(0.0) - self(context)[:, None, :]
        return torch.maximum(level * error, (level - 1.0) * error).mean()


class DirectionalSharing(nn.Module):
    """Price a loss of headroom more heavily where other HPTs can assist."""

    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(132, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, context, x, edge, owner):
        lower = x[..., 16:21] - 0.1 * x[..., 26:31]
        margin = torch.minimum(x[..., 15], lower.amin(-1))
        # The edge i,j measures sensitivity of i's equipment to j's actions.
        local = margin.new_full((len(x), 6), 1.0).scatter_reduce(
            1, owner.expand(len(x), -1), margin, "amin"
        )
        links = edge * (1.0 - torch.eye(6, dtype=edge.dtype, device=edge.device))
        links = links / (0.01 + links.sum(-1, keepdim=True))
        spare = (local / 0.25).clamp(0.0, 1.0)
        stress = torch.sigmoid((0.08 - local) / 0.04)
        assist = (links @ spare.unsqueeze(-1)).squeeze(-1)[:, owner]
        request = (links.transpose(1, 2) @ stress.unsqueeze(-1)).squeeze(-1)[:, owner]
        end_risk = (lower[..., 0] - lower[..., -1]).clamp(0.0, 1.0)
        state = torch.stack((margin, assist, request, end_risk), -1)
        rate = self.gate(torch.cat((context, state), -1)).sigmoid()
        # Two planes meet at zero displacement. Their minimum is concave.
        tight = torch.sigmoid((0.12 - margin) / 0.045)
        charge = tight * (0.5 + assist) * (0.05 + 0.35 * rate[..., 0])
        give = spare[:, owner] * request.clamp_max(1.0) * 0.35 * rate[..., 1]
        pad = tight * (0.003 + 0.035 * rate[..., 2]) * (1 + end_risk)
        return margin, pad, charge, give


class RiskResidual(nn.Module):
    """Continuous, causal interval and AC error heads. No scenario search in backward."""

    def __init__(self, plant):
        super().__init__()
        port = plant.shared_port
        self.register_buffer("owner", torch.as_tensor(layout(tuple(port.sites))[0]))
        self.channels = (port.channels // 3).ravel()
        self.ratio = torch.tensor(
            np.repeat(
                port.pv_phase_kw
                / getattr(plant, "shunt_port", plant.port)[port.sites, 0],
                3,
            )
        )
        self.interval = nn.Sequential(
            nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)
        )
        self.error = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 6))
        for layer in (self.interval[-1], self.error[-1]):
            nn.init.zeros_(layer.bias)
            nn.init.normal_(layer.weight, std=0.01)

    def bounds(self, aux, weather, dp, x, old):
        point, lo, hi, left, right = weather.unbind(-1)
        lead = point.new_tensor([0.2, 0.4, 0.6, 0.8, 1.0])[None, :, None].expand_as(
            point
        )
        # The most PV-sensitive equipment identifies the associated device.
        owner = dp.abs().argmax(2)
        device = self.owner[owner]
        u = old.reshape(-1, 6, 3, 3)
        state = torch.stack(
            (u[..., 2].abs().amax(2), u[..., :2].norm(dim=3).amax(2)), 2
        )
        state = state.gather(1, device[..., None].expand(-1, -1, 2))
        local = torch.cat((aux, state), 2)[:, None].expand(-1, 5, -1, -1)
        slope = (point - aux[:, None, :, 0]).unsqueeze(-1)
        raw = self.interval(torch.cat((local, weather, lead[..., None], slope), 3))
        # Directional scales anchored to old quantiles and recent changes.
        ramp = aux[:, None, :, 4]
        anchor = 0.003 + lead * (1.6 * ramp + 0.40 * aux[:, None, :, 1].abs())
        scale = (1.4 * raw.tanh()).exp()
        low = (point - scale[..., 0] * (anchor + (point - left).relu())).clamp_min(0.0)
        high = (point + scale[..., 1] * (anchor + (right - point).relu())).clamp_max(
            1.0
        )
        return low, high

    def protection(self, aux, weather, dp, x, old, ports, port):
        low, high = self.bounds(aux, weather, dp, x, old)
        point, lo, hi = weather[..., :3].unbind(-1)
        # Across the 94 rows, protect the largest single-site adverse deviation
        # beyond the existing path envelope. Keep the six trajectories intact.
        rise = (high - torch.maximum(hi, point)).relu()
        drop = (torch.minimum(lo, point) - low).relu()
        effect = torch.maximum(
            rise.amax(1)[..., None] * (-dp), drop.amax(1)[..., None] * dp
        )
        reserve = effect.amax(1).clamp(0, 0.45)
        q = old[:, None, port.q]
        p2 = (1 - ports[:, 1:] - q.square()).clamp_min(0).reshape(len(old), 7, 5, 9)
        # A DC array consumes phase kVA. The head adds the part beyond the
        # modeled paths. Use the adverse sign of the observed AC derivative.
        sign = dp[:, self.channels, port.rows]
        tail = torch.where(
            sign[:, None] <= 0, rise[..., self.channels], drop[..., self.channels]
        )
        cap = p2.amax(1).clamp_min(1e-12).sqrt() + tail * self.ratio
        # Use one additional cone per shared phase. Retain all seven path
        # cones even if the local affine approximation changes sign.
        original = port(ports, old).reshape(len(old), 7, 9)
        worst = cap.square().amax(1)
        protected = torch.cat((original, worst[:, None]), 1)
        return reserve, protected.flatten(1)

    def parameters_for(self, context):
        z = self.error(context)
        bias = 0.04 * z[..., 0].tanh()
        gain = 0.3 * z[..., 1].tanh()
        curvature = 0.05 * nn.functional.softplus(z[..., 2:5])
        uncertainty = 0.005 * nn.functional.softplus(z[..., 5])
        return bias, gain, curvature, uncertainty


def envelope(backbone, correction, x, edge, reserve=None, *, anchored=False):
    """Differentiable intercepts, Jacobian multipliers and log curvatures."""
    context = backbone.row_context(x, edge)
    raw = backbone.output(context)
    offset = x[..., 16:21].amin(-1) + 0.1 * raw[..., 0]
    logs = nn.functional.softplus(raw[..., 1:]).log()
    risk = 0.005 * nn.functional.softplus(backbone.reserve(context).squeeze(-1))
    planes = [(offset, torch.ones_like(offset))]
    if correction is not None:
        state = correction.inputs(x, risk[:, None])
        b, l, h, k, a = correction.coefficients(state)
        planes = [(offset + b, 1 + l), (offset + b + h * k, 1 + l + h)]
    if correction is not None and correction.arm == "D":
        planes = planes + [(m - risk, s + risk * a) for m, s in planes]
    else:
        planes = [(m - risk, s) for m, s in planes]
    if reserve is not None:
        bias, gain, curve, uncertainty = correction.residual.parameters_for(context)
        if hasattr(correction, "row_reserve"):
            uncertainty = uncertainty + correction.row_reserve(context)
        planes = [(m + bias - uncertainty - reserve, s + gain) for m, s in planes]
        logs = (logs.exp() + curve).log()
    log_blocks = logs.repeat(1, len(planes), 1)
    if hasattr(correction, "sharing") and reserve is not None:
        minimum, pad, charge, give = correction.sharing(
            context, x, edge, backbone.owner
        )
        # The additional face binds mainly for steps towards a tight limit.
        # Retain the original fitted faces and the fixed equipment guards.
        planes = [(m + give * uncertainty, s) for m, s in planes]
        planes.extend([(minimum - pad, 1.0 + charge), (minimum - pad, 1.0 - give)])
        log_blocks = torch.cat((log_blocks, logs, logs), 1)
    if anchored:
        # S11: retain a physical bound even if every fitted face is optimistic.
        # The down-spread features are 10*(nominal - minimum over paths).
        worst = torch.minimum(
            x[..., 15], (x[..., 16:21] - 0.1 * x[..., 26:31]).amin(-1)
        )
        planes.append((worst - uncertainty - reserve, torch.ones_like(worst)))
        log_blocks = torch.cat((log_blocks, torch.full_like(logs, -40.0)), 1)
    return (
        torch.cat([m for m, _ in planes], 1),
        torch.cat([s for _, s in planes], 1),
        log_blocks,
    )


@torch.no_grad()
def compile_envelope(coeffs, base, jac, basis):
    intercept, slope, logs = (v.detach().numpy() for v in coeffs)
    n = len(intercept) // len(basis)
    gradient = slope[:, None] * np.tile(jac[EQUIPMENT], (n, 1))
    return (
        np.r_[base[:-112], intercept, base[-18:]],
        np.vstack([jac[:-112], gradient, jac[-18:]]),
        np.tile(basis, (n, 1, 1)),
        logs,
    )


@torch.no_grad()
def cone_rows(
    backbone, correction, x, edge, base, jac, basis, reserve=None, *, anchored=False
):
    """Compile the lower envelope of concave quadratics for joint_region.solve."""
    coeffs = tuple(
        y[0]
        for y in envelope(backbone, correction, x, edge, reserve, anchored=anchored)
    )
    return compile_envelope(coeffs, base, jac, basis)


class ScenarioCapacity(nn.Module):
    """Per-path protection of shared PV/shunt kVA, with an exact q disk term.

    m = 1 - p² - q² uses per-phase ratings. p is the magnitude of net
    shunt real power including series, DC PV and converter losses. Its action
    derivative is local to the observed operating point, not an AC guarantee.
    """

    def __init__(self, sites, floor):
        super().__init__()
        phase = (3 * np.asarray(sites)[:, None] + np.arange(3)).ravel()
        self.rows = 64 + phase
        self.q = phase * 3 + 2
        self.floor = floor
        self.calibrate = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.calibrate[-1].weight)
        nn.init.zeros_(self.calibrate[-1].bias)

    def forward(self, m, old):
        # [batch, present + 7 paths x 5 leads, 9 shared phases]
        q = old[:, None, self.q]
        p2 = (1 - m - q.square()).clamp_min(0)
        paths = p2[:, 1:].reshape(len(m), 7, 5, 9)
        now = p2[:, :1, None, :].expand_as(paths)
        point = paths[:, :1].expand_as(paths)
        lead = paths.new_tensor([0.2, 0.4, 0.6, 0.8, 1.0])[
            None, None, :, None
        ].expand_as(paths)
        inputs = torch.stack(
            (now, point, paths, paths - now, q[:, None].abs().expand_as(paths), lead),
            -1,
        )
        gate = (
            self.floor + (1 - self.floor) * self.calibrate(inputs).squeeze(-1).sigmoid()
        )
        # Keep the point path intact. Each stress path has its own cone.
        # At fixed slope the largest adjusted p² dominates the other leads.
        reserve = (paths - point).relu() * gate
        return (point + reserve).amax(2).flatten(1)

    def append(self, params, old, J, current, protected):
        return _shunt_cones(
            params, old, J, current, protected.detach().numpy(), self.rows, self.q
        )


def _shunt_cones(params, old, J, current, p2, rows, indices):
    base, jac, basis, logs = params
    q = old[indices]
    eq = np.eye(54)[indices]
    magnitude = np.sqrt(np.maximum(0, 1 - current - q * q))
    dp = -(J[EQUIPMENT][rows] + 2 * q[:, None] * eq) / (
        2 * np.maximum(magnitude, 0.10)[:, None]
    )
    # ||[sqrt(p2) + dp*d, q + dq]||² <= 1 + equipment slack
    # The two squared rows share the original cone solver and slack.
    extra = np.zeros((len(q), 5, 54))
    extra[:, 0] = dp
    extra[:, 1] = eq
    paths = len(p2) // len(q)
    g = -2 * np.sqrt(p2)[:, None] * np.tile(dp, (paths, 1)) - 2 * np.tile(
        q[:, None] * eq, (paths, 1)
    )
    m = 1 - p2 - np.tile(q * q, paths)
    return (
        np.r_[base[:-18], m, base[-18:]],
        np.vstack([jac[:-18], g, jac[-18:]]),
        np.concatenate((basis, np.tile(extra, (paths, 1, 1)))),
        np.vstack([logs, np.zeros((len(m), 3))]),
    )


def preventive_cones(params, old, J, rows):
    return shunt_guards(params, old, J, rows[0, 64:82], rows[:, 64:82].min(0))


def split_limits(params, old, J, x, port, prices):
    """Append nominal physical proxies separately from the forecast risk faces.

    Existing cone order: graph planes, shared-port path cones, worst shunt.
    New rows use the present and TCN point trajectory only. The shunt
    reactive component is exact, real power uses the local derivative.
    """
    base, jac, basis, logs = params
    n = len(basis)
    faces, rem = divmod(n - 8 * len(port.rows) - 18, 94)
    assert faces == 6 and rem == 0
    risk = np.r_[
        np.tile(np.arange(94), faces), np.tile(port.rows, 8), np.arange(64, 82)
    ]
    nominal = x[:, 15:21].min(1)
    fixed = np.r_[0:64, 82:94]
    # A zero B block is an affine constraint in the common cone representation.
    params = (
        np.r_[base[:-18], nominal[fixed], base[-18:]],
        np.vstack((jac[:-18], J[EQUIPMENT][fixed], jac[-18:])),
        np.concatenate((basis, np.zeros((len(fixed), 5, 54)))),
        np.vstack((logs, np.zeros((len(fixed), 3)))),
    )
    rows = np.arange(64, 82)
    q = np.arange(2, 54, 3)
    p2 = np.maximum(0.0, 1 - nominal[rows] - old[q] ** 2)
    params = _shunt_cones(params, old, J, x[rows, 15], p2, rows, q)
    return params, (np.r_[94 + risk, fixed, rows], prices)


def analytic_shunt_guards(params, old, observations, scale):
    """Deterministic counterpart to port protection, covering all 18 phases.

    At a common local derivative the two endpoints bound squared real power
    on every path. Add a reserve proportional to the observed forecast spread.
    """
    rows = np.arange(64, 82)
    q = np.arange(2, 54, 3)
    m = observations["rows"][:, EQUIPMENT][:, rows]
    p = np.sqrt(np.maximum(0.0, 1 - m - old[q] ** 2))
    low, high = p.min(0), p.max(0)
    pad = scale * (high - low)
    bounds = np.r_[np.maximum(0.0, low - pad), high + pad]
    base, jac, B, logs = _shunt_cones(
        params, old, observations["jac"], m[0], bounds**2, rows, q
    )
    base[-54:-18] -= 0.006
    return base, jac, B, logs


def shunt_guards(params, old, J, now, minimum):
    """Nominal shunt q is exact. The p derivative remains local to the old command."""
    idx = np.arange(64, 82)
    q = np.arange(2, 54, 3)
    p2 = np.maximum(0, 1 - minimum - old[q] ** 2)
    base, jac, basis, logs = _shunt_cones(params, old, J, now, p2, idx, q)
    n = len(basis)
    # Graph outputs cover 94 rows per face. The 8 shared blocks have 9 rows each.
    faces, rem = divmod(n - 8 * 9 - 18, 94)
    assert rem == 0 and faces > 0
    reserve = np.repeat([0.002, 0.006, 0.010], [46, 36, 12])
    base[-18 - n : -18] -= np.r_[np.tile(reserve, faces), np.full(8 * 9 + 18, 0.006)]
    return base, jac, basis, logs


def current_cones(params, old, J, phasor, current_j, shunt_now, shunt_min):
    """Exact squared norm of a local complex-current model in each path/second.

    Use a common 2x54 sensitivity per leg at the observed state. Normalized
    neutral phasors and their derivatives come from the three-phase vector sum.
    Reduce the set per leg using convexity in the complex intercept.
    """
    base, jac, basis, logs = shunt_guards(params, old, J, shunt_now, shunt_min)
    # ||i+D*d||^2 <= 1 - reserve + slack. For fixed d its maximum over
    # the hull of the scenario phasors is attained at a vertex.
    # Preserve the actual phasors, removing only redundant points on each hull.
    from scipy.spatial import ConvexHull, QhullError

    blocks = []
    for i, z in enumerate(phasor[1:].transpose(1, 0, 2)):
        z = np.unique(z, axis=0)
        if len(z) > 3:
            try:
                z = z[ConvexHull(z).vertices]
            except QhullError:
                pass
        blocks.append(z)
    z = np.concatenate(blocks)
    d = np.repeat(current_j, [len(b) for b in blocks], axis=0)
    m = 1.0 - 0.010 - np.square(z).sum(1)
    g = -2 * np.einsum("ni,nij->nj", z, d)
    extra = np.zeros((len(m), 5, 54))
    extra[:, :2] = d
    return (
        np.r_[base[:-18], m, base[-18:]],
        np.vstack([jac[:-18], g, jac[-18:]]),
        np.concatenate((basis, extra)),
        np.vstack([logs, np.zeros((len(m), 3))]),
    )


def face_adjoint(tape, upstream):
    """Adjoint of the regularized active-face KKT system, including disk and soft slacks."""
    x, z, n = tape["d"], tape["z"], tape["lin"]
    B, G, M = tape["B"], tape["G"], tape["M"]
    d = x[:54]
    p = B @ d
    g = G - 2 * np.einsum("ij,ijk->ik", p, B)
    cols = tape.get("columns", np.full(len(G), 55))
    m = M + G @ d + x[cols] - np.square(p).sum(1)
    # Clarabel SOC normal (lambda, -lambda * u) on each cone.
    soc = z[n + 54 :].reshape(-1, 7)
    lam = np.maximum(soc[:, 0] + soc[:, -1], 0.0)
    a = (tape["old"] + d).reshape(18, 3)[:, :2]
    disk = np.zeros((18, len(x)))
    idx = np.arange(18)
    disk[idx, 3 * idx], disk[idx, 3 * idx + 1] = (-2 * a).T
    mu = np.maximum(z[n : n + 54 : 3] / 2, 0.0)
    cone = np.zeros((len(g), len(x)))
    cone[:, :54] = g
    cone[np.arange(len(g)), cols] = 1.0
    A = np.vstack((tape["linear"], disk, cone))
    slacks = np.r_[tape["slack"], 1 - np.square(a).sum(1), m]
    dual = np.r_[z[:n], mu, lam]
    keep = (dual > 1e-8) & (slacks < 2e-5)
    H = np.diag(np.r_[np.full(54, 10.0), tape.get("slack_hessian", np.ones(2))])
    H[:54, :54] += 2 * B.reshape(-1, 54).T @ (B * lam[:, None, None]).reshape(-1, 54)
    H[np.arange(54), np.arange(54)] += np.repeat(mu, 3) * np.tile([2, 2, 0], 18)
    R = np.maximum(slacks[keep], 1e-12) / dual[keep] + 1e-10
    K = np.block([[H, A[keep].T], [A[keep], -np.diag(R)]])
    adj = np.linalg.solve(K, np.r_[upstream, np.zeros(len(x) - 54 + len(R))])
    w = np.zeros(len(A))
    w[keep] = adj[len(x) :]
    return d.copy(), adj[:54].copy(), lam, w[n + 18 :]


def envelope_pullback(tape, upstream, coeffs, jac, basis, protected=None):
    """Scalar with VJP of the same solved SOCP, including all active planes."""
    d, v, lam, w = face_adjoint(tape, upstream)
    active = np.flatnonzero(tape["active"])
    extra = 0.0
    if protected is not None:
        start = len(coeffs[0])
        k = np.searchsorted(active, start)
        # Fixed kVA/current rows after the trainable port block affect the
        # full KKT adjoint above, but have no direct parameter derivative.
        end = np.searchsorted(active, start + len(protected))
        if end > k:
            # Differentiate both intercept and slope of the added P/Q cones.
            p2 = protected[active[k:end] - start]
            dp = tape["B"][k:end, 0]
            p = p2.clamp_min(1e-16).sqrt()
            h = -p2 - 2 * p * torch.from_numpy(dp @ d)
            hv = -2 * p * torch.from_numpy(dp @ v)
            extra = torch.from_numpy(lam[k:end]) @ hv - torch.from_numpy(w[k:end]) @ h
        active, lam, w = active[:k], lam[:k], w[:k]
    rows = active % len(basis)
    b = torch.from_numpy(basis[rows])
    j = torch.from_numpy(jac[EQUIPMENT][rows])
    d, v = torch.from_numpy(d), torch.from_numpy(v)
    intercept, slope, logs = (c[active] for c in coeffs)
    scale = logs[:, [0, 0, 1, 1, 2]].exp()
    p = b @ d
    h = intercept + slope * (j @ d) - (scale * p.square()).sum(1)
    hv = slope * (j @ v) - 2 * (scale * p * (b @ v)).sum(1)
    return torch.from_numpy(lam) @ hv - torch.from_numpy(w) @ h + extra
