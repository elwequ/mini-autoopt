"""Общие проверки входных данных численных модулей."""

from numbers import Integral, Real

import numpy as np


def validate_horizon(N):
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, Integral) or N < 1:
        raise ValueError("N must be a positive integer")
    return int(N)


def validate_bounds(mu, L):
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
           for v in (mu, L)):
        raise ValueError("mu and L must be real numbers")
    mu, L = float(mu), float(L)
    if not (np.isfinite(mu) and np.isfinite(L) and 0 < mu < L):
        raise ValueError("Expected finite 0 < mu < L")
    return mu, L


def validate_steps(steps, N=None):
    if steps is None:
        raise ValueError("Steps are required")
    try:
        raw = np.asarray(steps)
        if raw.dtype.kind not in "iuf":
            raise ValueError("Steps must be real numbers")
        steps = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Steps must be real numbers") from exc
    if steps.ndim != 1 or steps.size == 0:
        raise ValueError("Steps must be a non-empty 1D array")
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0):
        raise ValueError("Steps must be finite and positive")
    if N is not None and len(steps) != validate_horizon(N):
        raise ValueError("Number of steps must equal N")
    return steps.copy()


def validate_grid_size(grid_size):
    if (isinstance(grid_size, (bool, np.bool_))
            or not isinstance(grid_size, Integral) or grid_size < 2):
        raise ValueError("grid_size must be an integer >= 2")
    return int(grid_size)


def require_finite(values):
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite numerical result")
    return values
