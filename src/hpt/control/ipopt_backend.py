"""IPOPT bridge with a checked C callback path for interrupted derivative evaluations."""

import ctypes as ct
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def backend():
    direct = os.environ.get("HPT_IPOPT_DIRECT", "1") == "1"
    try:
        if not direct:
            import cyipopt

            return cyipopt, "cyipopt " + cyipopt.__version__
    except ModuleNotFoundError as exc:
        if exc.name != "cyipopt" or os.name != "nt":
            raise
    import casadi

    root = Path(casadi.__file__).parent
    header = (root / "include/coin-or/IpoptConfig.h").read_text()
    version = re.search(r'#define IPOPT_VERSION "([^"]+)"', header)[1]
    if not version.startswith("3.14.") or re.search(
        r"^#define IPOPT_(INT64|SINGLE)", header, re.M
    ):
        raise RuntimeError("Use cyipopt for this IPOPT ABI")
    library = "libipopt-3.dll" if os.name == "nt" else "libipopt.so.3"
    return ct.CDLL(
        str(root / library)
    ), f"IPOPT {version} (CasADi {casadi.__version__} C API)"


def solve(problem, x0, lo, hi, lower, upper, options):
    solver, _ = backend()
    # V4 long-trajectory recovery. SPRAL in the bundled Linux build can abort
    # the process during cleanup. Keep the original selection for other runs.
    if os.environ.get("HPT_IPOPT_LINEAR", "mumps") == "mumps":
        options = dict(options, linear_solver="mumps")
    if hasattr(solver, "Problem"):
        nlp = solver.Problem(len(x0), len(lower), problem, lo, hi, lower, upper)
        try:
            for k, v in options.items():
                nlp.add_option(k, v)
            x, info = nlp.solve(x0)
            return x, str(info["status"])
        finally:
            nlp.close()
    return _c_solve(solver, problem, x0, lo, hi, lower, upper, options)


def _c_solve(lib, problem, x0, lo, hi, lower, upper, options):
    # IpStdCInterface.h, double precision, 32-bit indices. Never unwind through C.
    I, D, B, V = ct.c_int, ct.c_double, ct.c_bool, ct.c_void_p
    P, J = ct.POINTER(D), ct.POINTER(I)
    vector = lambda ptr, size: np.ctypeslib.as_array(ptr, shape=(size,))
    x, lo, hi, lower, upper = [
        np.array(a, dtype=np.float64, order="C", copy=True)
        for a in (x0, lo, hi, lower, upper)
    ]
    n, m = len(x), len(lower)
    failures = []

    def callback(*args):
        def bind(fn):
            @ct.CFUNCTYPE(B, *args)
            def wrapped(*params):
                if failures:
                    return False
                try:
                    fn(*params)
                    return True
                except BaseException as exc:
                    failures.append(exc)
                    return False

            return wrapped

        return bind

    @callback(I, P, B, P, V)
    def objective(n, p, new, out, user):
        out[0] = problem.objective(vector(p, n))

    @callback(I, P, B, P, V)
    def gradient(n, p, new, out, user):
        vector(out, n)[:] = problem.gradient(vector(p, n))

    @callback(I, P, B, I, P, V)
    def constraints(n, p, new, m, out, user):
        vector(out, m)[:] = problem.constraints(vector(p, n))

    @callback(I, P, B, I, I, J, J, P, V)
    def jacobian(n, p, new, m, nz, ir, jc, out, user):
        if out:
            vector(out, nz)[:] = problem.jacobian(vector(p, n))
        else:
            vector(ir, nz).reshape(m, n)[:] = np.arange(m)[:, None]
            vector(jc, nz).reshape(m, n)[:] = np.arange(n)

    @callback(I, P, B, D, I, P, B, I, J, J, P, V)
    def hessian(*_):
        raise RuntimeError("Exact Hessian requested with limited memory enabled")

    @ct.CFUNCTYPE(B, I, I, D, D, D, D, D, D, D, D, I, V)
    def intermediate(*args):
        if failures:
            return False
        try:
            return bool(problem.intermediate(*args[:-1]))
        except BaseException as exc:
            failures.append(exc)
            return False

    lib.CreateIpoptProblem.restype = V
    lib.CreateIpoptProblem.argtypes = [I, P, P, I, P, P, I, I, I, V, V, V, V, V]
    ptr = lambda a: a.ctypes.data_as(P)
    handle = V(
        lib.CreateIpoptProblem(
            n,
            ptr(lo),
            ptr(hi),
            m,
            ptr(lower),
            ptr(upper),
            m * n,
            0,
            0,
            objective,
            constraints,
            gradient,
            jacobian,
            hessian,
        )
    )
    if not handle:
        raise RuntimeError("Failed creating IPOPT problem")
    try:
        if hasattr(problem, "intermediate"):
            lib.SetIntermediateCallback.argtypes = [V, V]
            lib.SetIntermediateCallback.restype = B
            if not lib.SetIntermediateCallback(handle, intermediate):
                raise RuntimeError("IPOPT rejected progress callback")
        for k, v in options.items():
            if isinstance(v, str):
                fn, arg = lib.AddIpoptStrOption, v.encode()
            elif isinstance(v, int):
                fn, arg = lib.AddIpoptIntOption, I(v)
            else:
                fn, arg = lib.AddIpoptNumOption, D(v)
            fn.restype = B
            if not fn(handle, k.encode(), arg):
                raise ValueError(f"IPOPT rejected {k}")
        lib.IpoptSolve.argtypes = [V, P, P, P, P, P, P, V]
        code = lib.IpoptSolve(handle, ptr(x), None, None, None, None, None, None)
        if failures:
            raise failures[0]
        if code <= -10:
            raise RuntimeError(f"IPOPT initialization or API error {code}")
        return x, str(code)
    finally:
        lib.FreeIpoptProblem.restype = None
        lib.FreeIpoptProblem(handle)
