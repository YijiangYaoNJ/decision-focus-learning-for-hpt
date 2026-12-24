"""A state-conditioned, convex local model of joint HPT capability."""

from functools import lru_cache

import numpy as np


@lru_cache(None)
def layout(sites):
    # Same row order as BatchAC(..., _leg_features=True), excluding disks.
    units = np.r_[
        np.repeat(np.arange(6), [6, 8, 8, 8, 8, 8]),
        np.repeat(np.arange(6), 3),
        np.repeat(np.arange(6), 3),
        np.repeat(sites, 3),
        sites,
    ]
    kinds = np.repeat(np.arange(5), [46, 18, 18, 9, 3])
    phase = np.r_[
        np.tile(np.arange(3), 2),
        np.tile(np.arange(4), 10),
        np.tile(np.arange(3), 15),
        [3] * 3,
    ]
    rows = np.arange(len(units))
    col = units * 9 + np.minimum(phase, 2) * 3
    # Four local factors plus a state-dependent projection over all 54 actions.
    basis = np.zeros((94, 5, 54))
    q = np.choose(kinds, [0.15, 0.03, 1.0, 1.0, 1.0])
    series = np.choose(kinds, [0.1, 0.6, 0.12, 0.12, 0.12])
    basis[rows, 0, col + 2] = q
    basis[rows, 2, col] = series
    basis[rows, 3, col + 1] = series
    for r in rows[phase == 3]:
        # Re/Im components of a balanced phase rotation for neutral current.
        # These are features, not substitutions for the unbalanced AC equations.
        dq = units[r] * 9 + np.arange(3) * 3 + 2
        angle = 2 * np.pi * np.arange(3) / 3
        basis[r, 0, dq] = q[r] * np.cos(angle)
        basis[r, 1, dq] = q[r] * np.sin(angle)
        basis[r, 2:4] = 0
    return units, kinds, phase, basis


def region_inputs(sites, old, pv, margin, jac):
    unit, kind, phase, base = layout(tuple(sites))
    factors = base.copy()
    factors[:, 4] = 0.35 * jac / (2 * np.sqrt(np.maximum(0.03, 1 - margin[:, None])))
    own = jac.reshape(94, 6, 9)[np.arange(94), unit]
    change = pv[1:] - pv[0]
    context = np.r_[
        pv[0], change.min(0), change.max(0), np.linalg.norm(old.reshape(6, 9), axis=1)
    ]
    x = np.column_stack(
        (
            np.eye(5)[kind],
            np.eye(4)[phase],
            unit / 5,
            margin,
            old.reshape(6, 9)[unit],
            own,
            np.linalg.norm(jac, axis=1),
            np.broadcast_to(context, (94, len(context))),
        )
    )
    return x, factors


def regressors(probes, basis):
    projected = np.square(
        (basis.reshape(-1, 54) @ probes.T).T.reshape(len(probes), len(basis), 5)
    )
    return np.stack(
        (projected[:, :, :2].sum(-1), projected[:, :, 2:4].sum(-1), projected[:, :, 4]),
        axis=-1,
    )


@lru_cache(64)
def _structure(lin, n):
    import clarabel as cl
    from scipy.sparse import diags

    D = diags(np.r_[np.full(54, 10.0), 1.0, 1.0], format="csc")
    cones = [cl.NonnegativeConeT(lin)] + [cl.SecondOrderConeT(3) for _ in range(18)]
    cones.extend(cl.SecondOrderConeT(7) for _ in range(n))
    opt = cl.DefaultSettings()
    opt.verbose = False
    opt.max_threads = 1
    opt.tol_gap_abs = opt.tol_gap_rel = opt.tol_feas = 1.0e-8
    return D, cones, opt


def analytic_cones(frame, old, powers, reserve, *, prune=True, observations=None):
    """Use affine complex power/current, with the same tangent at every path.

    For each observed or forecast state z, impose ||z + Dd||² <= 1-r+s.
    Only D is shared. Each state keeps its own complex intercept. Flatten the
    path and equipment axes to reuse the learned controller's cone solver.
    """
    from hpt.physics.power_flow import ProposalPowerFlow

    options = dict(_leg_features=True, _equipment=True)
    try:
        raw, v, _ = frame.evaluate(old, powers, _audit=True, **options)
        initial = v[:, 0]
    except ArithmeticError:
        raw = ProposalPowerFlow(frame).evaluate(
            old, powers, max_iterations=1500, **options
        )
        initial = None
    J = frame.jac(old, powers[0], initial, leg_features=True, equipment=True)
    rows = raw[:, :-188]
    z = raw[:, -188:].reshape(-1, 2, 94).transpose(0, 2, 1)
    D = J[-188:].reshape(2, 94, 54).transpose(1, 0, 2)
    m = 1.0 - np.square(z).sum(2)
    if not np.allclose(m, rows[:, -112:-18], atol=1e-9, rtol=0):
        raise ArithmeticError("Inconsistent AC equipment observations")
    keep = np.ones_like(m, dtype=bool)
    if prune:
        # D is shared across time. Norm squared is convex, so its maximum
        # occurs at a vertex of the complex intercepts' 2D convex hull.
        from scipy.spatial import ConvexHull, QhullError

        for i, points in enumerate(z.transpose(1, 0, 2)):
            try:
                vertices = ConvexHull(points).vertices
            except QhullError:
                continue  # Collinear or degenerate. Keep every point.
            keep[:, i] = False
            keep[vertices, i] = True
    cols = np.nonzero(keep)[1]
    g = -2 * np.einsum("ij,ijk->ik", z[keep], D[cols])
    n = len(cols)
    basis = np.zeros((n, 5, 54))
    basis[:, :2] = D[cols]
    base = rows.min(0)
    jac = J[:-188]
    if observations is not None:
        observations.update(rows=rows, jac=jac)
    return (
        np.r_[base[:-112], (m - reserve)[keep], base[-18:]],
        np.vstack((jac[:-112], g, jac[-18:])),
        basis,
        np.zeros((n, 3)),
    )


def _local_cost(slack, active):
    """Only allocate slack columns for rows not certified redundant by the box.

    A group is one device/phase/limit within either the physical or risk
    family. Repeated faces of that *same* limit share its epigraph.
    """
    codes, prices = slack
    keys, back = np.unique(codes[active], return_inverse=True)
    family = keys // 94
    costs = np.asarray(prices, dtype=float)
    # Each family has a peak cost. Every active limit also pays L1 + L2.
    q = np.r_[200.0, costs[:, 0], costs[family, 1]]
    h = np.r_[1.0, 1.0, 1.0, costs[family, 2]]
    return q, h, 57 + back, family


def solve(old, base, jac, basis, logs, margin, *, tape=None, compact=False, local=None):
    """Single SOCP, no candidate check. Clarabel uses A*x+s=b with s in K."""
    import clarabel as cl
    from scipy.sparse import csc_matrix

    n = len(basis)
    eq = slice(-18 - n, -18)
    voltage = slice(1, -18 - n)
    guard = 2.0e-5
    radius = 0.45
    lo, hi = np.maximum(-radius, -1 - old), np.minimum(radius, 1 - old)
    # Keep every potentially active row. The sup-norm trust box bounds
    # the largest possible linear and squared terms, irrespective of sign.
    v = base[voltage] - margin - guard
    j = jac[voltage]
    if compact:
        center, width = (hi + lo) / 2, (hi - lo) / 2
        active = v + j @ center <= np.abs(j) @ width + 1.0e-12
    else:
        active = v <= radius * np.abs(j).sum(1)
    v, j = v[active], j[active]
    m = base[eq] - guard
    g = jac[eq]
    b = basis * np.exp(0.5 * logs[:, [0, 0, 1, 1, 2], None])
    if compact:
        bound = (
            np.abs(g) @ width
            - g @ center
            + np.square(np.abs(b @ center) + np.abs(b) @ width).sum(1)
            + 1.0e-12
        )
    else:
        bound = radius * np.abs(g).sum(1) + radius**2 * np.square(np.abs(b).sum(2)).sum(
            1
        )
    active = m <= bound
    m, g, b = m[active], g[active], b[active]
    # d[54], voltage slack, equipment epigraph(s), optional local slacks.
    # Infeasible local starts remain optimizable. Slacks are not subtracted
    # from any observed violation or overload during the physical replay.
    if local is None:
        q, h, columns, family = (
            np.array([200.0, 200.0]),
            np.ones(2),
            np.full(len(m), 55),
            None,
        )
    else:
        q, h, columns, family = _local_cost(local, active)
    size = 54 + len(q)
    voltage_start = 108 + len(q) + (0 if family is None else len(family))
    lin = voltage_start + len(v)
    start = lin + 54
    A = np.zeros((start + 7 * len(m), size))
    rhs = np.zeros(len(A))
    A[:54, :54] = np.eye(54)
    A[54:108, :54] = -np.eye(54)
    rhs[:108] = np.r_[hi, -lo]
    A[108 : 108 + len(q), 54:] = -np.eye(len(q))
    if family is not None:
        ix = np.arange(len(family))
        rows = 108 + len(q) + ix
        A[rows, 57 + ix] = 1.0
        A[rows, 55 + family] = -1.0
    A[voltage_start:lin, :54] = -100 * j
    A[voltage_start:lin, 54] = -1
    rhs[voltage_start:lin] = 100 * v
    # Exact normalized series disks at the new command.
    phase = np.arange(54) % 3 != 2
    ix = np.flatnonzero(phase)
    A[lin + ix + 1, ix] = -1
    rhs[lin:start:3] = 1
    rhs[lin + ix + 1] = old[ix]
    # t=m+g*d+s.  ||(2*B*d, t-1)|| <= t+1 iff t >= ||B*d||².
    C = A[start:].reshape(len(m), 7, size)
    C[:, 0, :54] = -g
    C[np.arange(len(m)), 0, columns] = -1
    C[:, 1:6, :54] = -2 * b
    C[:, 6] = C[:, 0]
    rhs[start::7], rhs[start + 6 :: 7] = 1 + m, m - 1
    factory = _structure if compact else _structure.__wrapped__
    D, cones, opt = factory(lin, len(m))
    if local is not None:
        from scipy.sparse import diags

        D = diags(np.r_[np.full(54, 10.0), h], format="csc")
    prob = cl.DefaultSolver(D, np.r_[jac[0], q], csc_matrix(A), rhs, cones, opt)
    sol = prob.solve()
    if str(sol.status) not in {"Solved", "AlmostSolved"}:
        raise ArithmeticError("joint SOCP " + str(sol.status))
    move = np.asarray(sol.x)
    if not np.isfinite(move).all():
        raise ArithmeticError("non-finite joint SOCP solution")
    if tape is not None:
        # Expose the very same primal/dual point to the training-only VJP.
        tape.update(
            d=move,
            active=active,
            z=np.asarray(sol.z),
            lin=lin,
            linear=-A[:lin],
            slack=rhs[:lin] - A[:lin] @ move,
            B=b,
            G=g,
            M=m,
            old=old,
            columns=columns,
            slack_hessian=h,
        )
    return old + move[:54], str(sol.status), move[54:]
