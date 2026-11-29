'''оценка алгоритмов. реализованы вычисления математических величин'''

import numpy as np

from src.validation import (validate_bounds, validate_grid_size,
                            validate_horizon, validate_steps, require_finite)


class QuadraticFunctionEvaluator:
    """Оценка GD на классе квадратичных функций: mu I <= A <= L I.

    Максимумы на сетке приближённые, не гарантированные верхние оценки.
    """

    def __init__(self, steps=None, mu=None, L=None, N=None):
        self.mu, self.L = validate_bounds(mu, L)
        self.steps = validate_steps(steps, N) if steps is not None else None
        self.N = (validate_horizon(N) if N is not None else
                  len(self.steps) if self.steps is not None else None)
        if self.N is None:
            raise ValueError("Provide steps or N")

    def worst_case_error(self, grid_size=10_001):
        return float(self.prefix_errors(grid_size)[-1])

    def prefix_errors(self, grid_size=10_001):
        if self.steps is None:
            raise ValueError("Steps are required for prefix_errors")
        lambdas = np.linspace(self.mu, self.L, validate_grid_size(grid_size))
        # Матрица N x M множителей 1 - h_j * lambda_i.
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = 1.0 - self.steps[:, None] * lambdas[None, :]
            prefix_polys = np.cumprod(matrix, axis=0)
        return require_finite(np.max(np.abs(prefix_polys), axis=1))

    def optimal_errors(self):
        """Теоретические оптимумы R_k* для k = 1, ..., N."""
        k = np.arange(1, self.N + 1)
        x = 1.0 + 2.0 * self.mu / (self.L - self.mu)
        z = k * np.arccosh(x)
        # 1/cosh(z) = 2 exp(-z)/(1+exp(-2z)); избегаем overflow cosh.
        t = np.exp(-z)
        errors = 2.0 * t / (1.0 + t * t)
        if not np.all(np.isfinite(errors)) or np.any(errors <= 0):
            raise ValueError("R_k* cannot be represented in float64")
        return errors

    def optimal_error(self):
        return float(self.optimal_errors()[-1])

    def prefix_ratios(self, grid_size=10_001):
        """R_k/R_k* для всех префиксов; используется также в greedy."""
        with np.errstate(over="ignore", invalid="ignore"):
            ratios = self.prefix_errors(grid_size) / self.optimal_errors()
        return require_finite(ratios)

    def anytime_score(self, grid_size=10_001):
        return float(np.max(self.prefix_ratios(grid_size)))
