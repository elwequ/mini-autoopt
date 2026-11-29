'''независимая численная проверка'''

import numpy as np
from scipy.optimize import brentq

from src.evaluator import QuadraticFunctionEvaluator
from src.validation import validate_bounds, validate_steps, require_finite


class QuadraticFunctionVerifier:
    """Независимая от сетки численная проверка максимумов |p_k|.

    Используем критические точки полинома, не раскрывая его коэффициенты.
    Это не формальная верификация и не интервальная сертификация.
    """

    def __init__(self, steps=None, mu=None, L=None, N=None):
        self.mu, self.L = validate_bounds(mu, L)
        self.steps = validate_steps(steps, N)
        self.N = len(self.steps)

    def _verified_error(self, steps):
        # lambda = c + r*t, t in [-1, 1]. Корни p: lambda_i = 1/h_i.
        c = self.mu + (self.L - self.mu) / 2.0
        r = (self.L - self.mu) / 2.0
        with np.errstate(over="ignore", divide="ignore"):
            roots = (1.0 / steps - c) / r

        # Между соседними различными корнями логарифмическая производная
        # p'(t)/p(t) = sum 1/(t - root_i) строго убывает.
        # Поэтому там не более одной критической точки, которую ищем brentq.
        # Кратные корни p сами по себе имеют |p|=0 и максимум не увеличивают.
        internal = np.unique(roots[(roots > -1.0) & (roots < 1.0)])
        boundaries = np.concatenate(([-1.0], internal, [1.0]))
        candidates = [-1.0, 1.0]

        def log_derivative(t):
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                return float(np.sum(1.0 / (t - roots)))

        for left, right in zip(boundaries[:-1], boundaries[1:]):
            # Односторонние пределы в корнях, включая границы отрезка.
            left_is_root = np.any(roots == left)
            right_is_root = np.any(roots == right)

            def derivative_on_interval(t):
                if t == left and left_is_root:
                    return np.inf
                if t == right and right_is_root:
                    return -np.inf
                return log_derivative(t)

            if derivative_on_interval(left) > 0 and derivative_on_interval(right) < 0:
                critical = brentq(derivative_on_interval, left, right,
                                  xtol=1e-15, rtol=1e-14)
                candidates.append(critical)

        lambdas = c + r * np.asarray(candidates)
        lambdas = np.clip(lambdas, self.mu, self.L)
        lambdas[:2] = [self.mu, self.L]  # точные исходные концы
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.prod(1.0 - steps[:, None] * lambdas[None, :], axis=0)
        return float(np.max(np.abs(require_finite(values))))

    def verified_worst_case_error(self):
        return self._verified_error(self.steps)

    def verified_prefix_errors(self):
        return np.array([self._verified_error(self.steps[:k])
                         for k in range(1, self.N + 1)])

    def verified_anytime_score(self):
        # Общая аналитическая формула знаменателя, но независимые максимумы.
        optimal = QuadraticFunctionEvaluator(mu=self.mu, L=self.L,
                                             N=self.N).optimal_errors()
        with np.errstate(over="ignore", invalid="ignore"):
            ratios = self.verified_prefix_errors() / optimal
        return float(np.max(require_finite(ratios)))
