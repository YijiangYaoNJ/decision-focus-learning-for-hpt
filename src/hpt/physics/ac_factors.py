"""Numeric reuse for repeated current-injection solves on one feeder."""

import hashlib
from functools import lru_cache

import numpy as np


def checked_factors(model):
    # The public feeder object contains mutable arrays. A tap key alone cannot
    # detect an in-place edit of a winding, a primitive stamp, or a terminal.
    @lru_cache(maxsize=32)
    def cached(taps, fingerprint):
        return model._factor(taps)

    def get(taps):
        h = hashlib.blake2b(digest_size=16)
        h.update(np.int64(model.n).tobytes())
        positions = iter(taps)
        for ids, matrices, controlled in model.parts:
            stamp = matrices[next(positions) + 16] if controlled else matrices[0]
            h.update(np.ascontiguousarray(ids))
            h.update(np.ascontiguousarray(stamp))
        if model.ratings is not None:
            for value in (model.primary, model.secondary, model.z):
                h.update(np.ascontiguousarray(value))
        return cached(taps, h.digest())

    get.cache_clear = cached.cache_clear
    get.cache_info = cached.cache_info
    return get


class CudaFactor:
    """Use the same SuperLU numeric factors and permutations for many RHS."""

    def __init__(self, lu):
        import torch

        self.torch = torch
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.lower = torch.as_tensor(lu.L.toarray(), device=self.device)
        self.upper = torch.as_tensor(lu.U.toarray(), device=self.device)
        self.rows = torch.as_tensor(np.argsort(lu.perm_r), device=self.device)
        self.cols = torch.as_tensor(lu.perm_c.astype(np.int64), device=self.device)

    def solve(self, rhs):
        t = self.torch
        ordered = t.as_tensor(rhs, device=self.device).index_select(0, self.rows)
        y = t.linalg.solve_triangular(
            self.lower, ordered, upper=False, unitriangular=True
        )
        x = t.linalg.solve_triangular(self.upper, y, upper=True)
        return x.index_select(0, self.cols).cpu().numpy()
