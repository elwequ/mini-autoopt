'''алгоритмы оптимизации:
Градиентный спуск с переменными шагами.
Векторизованное вычисление полинома ошибки.
Генерацию оптимальных постоянных шагов и шагов Чебышёва.
Случайный и жадный поиск перестановок шагов Чебышёва.
Численную оптимизацию методами Powell и Differential Evolution.
Multistart для Powell и защиту от ухудшения начального решения.
Подсчёт вычислительного бюджета поиска.'''

import numpy as np
from scipy.optimize import differential_evolution, minimize

from src.evaluator import QuadraticFunctionEvaluator
from src.validation import (validate_bounds, validate_grid_size,
                            validate_horizon, validate_steps, require_finite)


class QuadraticFunctionOptimizer:
    """f(x) = 1/2 x^T A x - b^T x, A symmetric positive definite."""

    def __init__(self, A=None, b=None, x0=None, steps=None,
                 lambdas=None, mu=None, L=None, N=None, grid_size=10_001):
        self.A, self.b, self.x0 = A, b, x0
        self.steps = validate_steps(steps, N) if steps is not None else None
        self.lambdas = lambdas
        self.mu, self.L = mu, L
        if mu is not None or L is not None:
            self.mu, self.L = validate_bounds(mu, L)
        self.N = (validate_horizon(N) if N is not None else
                  len(self.steps) if self.steps is not None else None)
        self.grid_size = validate_grid_size(grid_size)
        self.reset_statistics()

    def reset_statistics(self):
        """Счётчики поисковых оценок (без финальной проверки результата)."""
        self.n_evaluations = 0
        self.n_prefix_evaluations = 0
        self.solver_runs = []

    def _design_parameters(self):
        mu, L = validate_bounds(self.mu, self.L)
        return mu, L, validate_horizon(self.N)

    def gradient_descent(self):
        steps = validate_steps(self.steps, self.N)
        A, b, x0 = (np.asarray(v, dtype=float) for v in (self.A, self.b, self.x0))
        if (x0.ndim != 1 or x0.size == 0 or b.shape != x0.shape
                or A.shape != (x0.size, x0.size)):
            raise ValueError("Expected A (d,d), b (d,), x0 (d,)")
        for v in (A, b, x0):
            require_finite(v)
        if not np.allclose(A, A.T, rtol=1e-12, atol=1e-12):
            raise ValueError("A must be symmetric")
        x_array = [x0]
        for step in steps:
            with np.errstate(over="ignore", invalid="ignore"):
                x_array.append(x_array[-1] - step * (A @ x_array[-1] - b))
        return require_finite(np.array(x_array))

    def error_polynomial(self):
        steps = validate_steps(self.steps, self.N)
        lambdas = np.asarray(self.lambdas, dtype=float)
        if lambdas.ndim != 1 or not lambdas.size:
            raise ValueError("lambdas must be a non-empty 1D array")
        require_finite(lambdas)
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.prod(1.0 - steps[:, None] * lambdas[None, :], axis=0)
        return require_finite(values)

    def constant_steps(self):
        mu, L, N = self._design_parameters()
        return np.full(N, 2 / (L + mu))

    def chebyshev_steps(self):
        mu, L, N = self._design_parameters()
        k = np.arange(N)
        return 2 / (L + mu - (L - mu) * np.cos((2*k + 1)*np.pi/(2*N)))

    def _evaluate_ratios(self, steps):
        # Для greedy разрешены префиксы; финальный ответ проверяется на N.
        self.n_evaluations += 1
        self.n_prefix_evaluations += len(steps)
        evaluator = QuadraticFunctionEvaluator(steps=steps, mu=self.mu, L=self.L)
        return evaluator.prefix_ratios(self.grid_size)

    def _evaluate_anytime(self, steps):
        return float(np.max(self._evaluate_ratios(steps)))

    def chebyshev_sorted_steps(self):
        return np.sort(self.chebyshev_steps())

    def chebyshev_random_steps(self, n_samples=500, seed=42):
        """Лучшая из n_samples случайных перестановок и sorted baseline."""
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 0:
            raise ValueError("n_samples must be a non-negative integer")
        rng = np.random.default_rng(seed)
        base_steps = self.chebyshev_steps()
        best_steps = np.sort(base_steps)
        best_score = self._evaluate_anytime(best_steps)
        for _ in range(n_samples):
            candidate = rng.permutation(base_steps)
            score = self._evaluate_anytime(candidate)
            if score < best_score:
                best_score, best_steps = score, candidate
        return best_steps

    def chebyshev_greedy_steps(self):
        """При равном J предпочитаем меньшую ошибку текущего префикса."""
        remaining = list(self.chebyshev_steps())
        selected = []
        while remaining:
            best_idx = 0
            best_score = (float("inf"), float("inf"))
            for idx, h in enumerate(remaining):
                ratios = self._evaluate_ratios(np.array(selected + [h]))
                score = (float(np.max(ratios)), float(ratios[-1]))
                if score < best_score:
                    best_score, best_idx = score, idx
            selected.append(remaining.pop(best_idx))
        return np.array(selected, dtype=float)

    def scipy_powell_steps(self, init_strategy="greedy", *, initial_steps=None,
                           maxfev=1500, random_trials=300, seed=42):
        """Локальный Powell, один или несколько стартов; возвращаем лучший кандидат.

        initial_steps: словарь {название: готовая последовательность};
        стоимость её внешней подготовки учитывается вызывающим кодом.
        maxfev — бюджет вызовов SciPy НА ОДИН старт, плюс одна оценка старта.
        """
        mu, L, N = self._design_parameters()
        maxfev = validate_horizon(maxfev)
        bounds = [(1.0 / L, 1.0 / mu)] * N
        if initial_steps is None:
            strategies = {
                "constant": self.constant_steps,
                "chebyshev": self.chebyshev_sorted_steps,
                "greedy": self.chebyshev_greedy_steps,
                "random": lambda: self.chebyshev_random_steps(random_trials, seed),
            }
            names = list(strategies) if init_strategy == "all" else [init_strategy]
            if any(name not in strategies for name in names):
                raise ValueError(f"Unknown initial strategy: {init_strategy}")
            initial_steps = {name: strategies[name]() for name in names}
        if not initial_steps:
            raise ValueError("At least one initial sequence is required")

        best_steps, best_score = None, float("inf")

        def objective(candidate):
            nonlocal best_steps, best_score
            score = self._evaluate_anytime(candidate)
            if score < best_score:
                best_score, best_steps = score, np.array(candidate, copy=True)
            return score

        for name, start in initial_steps.items():
            x0 = validate_steps(start, N)
            if np.any(x0 < 1/L - 1e-14/L) or np.any(x0 > 1/mu + 1e-14/mu):
                raise ValueError("Initial steps must lie within the search bounds")
            x0 = np.clip(x0, 1/L, 1/mu)
            start_score = objective(x0)
            result = minimize(objective, x0, method="Powell", bounds=bounds,
                              options={"maxfev": maxfev})
            self.solver_runs.append({
                "start": name, "start_J_grid": start_score,
                "success": bool(result.success), "nfev": int(result.nfev),
                "message": str(result.message), "final_J_grid": float(result.fun),
            })
        # Даже если Powell завершился неудачно, старт и все посещённые точки учтены.
        return best_steps

    def scipy_de_steps(self, seed=42, maxiter=100, popsize=10):
        """Эвристический глобальный поиск; не гарантия глобального оптимума."""
        mu, L, N = self._design_parameters()
        maxiter, popsize = validate_horizon(maxiter), validate_horizon(popsize)
        best_steps = self.constant_steps()
        best_score = self._evaluate_anytime(best_steps)

        def objective(candidate):
            nonlocal best_steps, best_score
            score = self._evaluate_anytime(candidate)
            if score < best_score:
                best_score, best_steps = score, np.array(candidate, copy=True)
            return score

        result = differential_evolution(objective, [(1/L, 1/mu)] * N,
                                        seed=seed, maxiter=maxiter,
                                        popsize=popsize, polish=False)
        self.solver_runs.append({"success": bool(result.success),
                                 "nfev": int(result.nfev),
                                 "message": str(result.message),
                                 "final_J_grid": float(result.fun)})
        return best_steps
