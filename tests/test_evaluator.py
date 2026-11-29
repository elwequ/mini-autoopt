import numpy as np
import pytest
from src.evaluator import QuadraticFunctionEvaluator
from src.optimizer import QuadraticFunctionOptimizer
from src.verifier import QuadraticFunctionVerifier


@pytest.mark.parametrize(
    "mu, L, steps, expected_rn",
    [
        (1.0, 4.0, [0.4], 0.6),
        (1.0, 4.0, [0.4, 0.4], 0.36),
        (1.0, 4.0, [1.0 / 2.0, 1.0 / 3.0], 1.0 / 3.0),
        (1.0, 4.0, [1.0, 1.0 / 4.0], 9.0 / 16.0),
    ],
)
def test_analytic_worst_case_errors(mu, L, steps, expected_rn):
  """Проверка точных аналитических значений R_N для evaluator и verifier."""
  evaluator = QuadraticFunctionEvaluator(steps=steps, mu=mu, L=L, N=len(steps))
  verifier = QuadraticFunctionVerifier(steps=steps, mu=mu, L=L, N=len(steps))

  rn_eval = evaluator.worst_case_error()
  rn_ver = verifier.verified_worst_case_error()

  assert np.isclose(rn_ver, expected_rn, atol=1e-14, rtol=1e-8)
  assert np.isclose(rn_eval, expected_rn, atol=1e-12, rtol=1e-4)


def test_chebyshev_steps_achieve_optimal_error():
  """Для шагов Чебышёва R_N должно совпадать с теоретическим минимумом R_N*."""
  mu, L, N = 1.0, 10.0, 5
  opt = QuadraticFunctionOptimizer(mu=mu, L=L, N=N)
  cheb_steps = opt.chebyshev_steps()

  evaluator = QuadraticFunctionEvaluator(steps=cheb_steps, mu=mu, L=L, N=N)
  verifier = QuadraticFunctionVerifier(steps=cheb_steps, mu=mu, L=L, N=N)

  r_star = evaluator.optimal_error()
  rn_ver = verifier.verified_worst_case_error()
  rn_eval = evaluator.worst_case_error()

  assert np.isclose(rn_ver, r_star, atol=1e-15, rtol=1e-8)
  assert np.isclose(rn_eval, r_star, atol=1e-12, rtol=1e-4)


def test_permutation_invariance_and_anytime_sensitivity():
  """Перестановка шагов не меняет R_N, но может менять anytime score J."""
  mu, L = 1.0, 10.0
  N = 4
  opt = QuadraticFunctionOptimizer(mu=mu, L=L, N=N)
  steps_asc = np.sort(opt.chebyshev_steps())  # от меньших шагов к большим
  steps_desc = steps_asc[::-1]  # от больших шагов к меньшим

  eval_asc = QuadraticFunctionEvaluator(steps=steps_asc, mu=mu, L=L, N=N)
  eval_desc = QuadraticFunctionEvaluator(steps=steps_desc, mu=mu, L=L, N=N)

  ver_asc = QuadraticFunctionVerifier(steps=steps_asc, mu=mu, L=L, N=N)
  ver_desc = QuadraticFunctionVerifier(steps=steps_desc, mu=mu, L=L, N=N)

  # Итоговая ошибка R_N инвариантна к перестановке (от перестановки множителей полином не меняется)
  assert np.isclose(
      ver_asc.verified_worst_case_error(),
      ver_desc.verified_worst_case_error(),
      atol=1e-14, rtol=1e-8,
  )
  assert np.isclose(
      eval_asc.worst_case_error(),
      eval_desc.worst_case_error(),
      atol=1e-14, rtol=1e-8,
  )

  # Промежуточные ошибки R_k и anytime score J зависят от порядка шагов
  j_asc = eval_asc.anytime_score()
  j_desc = eval_desc.anytime_score()
  assert not np.isclose(j_asc, j_desc, atol=1e-2, rtol=0)


@pytest.mark.parametrize(
    "bad_steps",
    [
        [],  # пустая последовательность
        [0.4, 0.0],  # неположительный шаг (0)
        [0.4, -0.1],  # отрицательный шаг
        [0.4, np.nan],  # NaN
        [0.4, np.inf],  # Inf
    ],
)
def test_invalid_steps_validation(bad_steps):
  """Проверка на пустую длину, неположительные шаги, NaN и Inf."""
  for cls in (QuadraticFunctionVerifier, QuadraticFunctionEvaluator):
    with pytest.raises(ValueError):
      cls(steps=bad_steps, mu=1.0, L=4.0, N=len(bad_steps))


@pytest.mark.parametrize("L", [2.0, 10.0, 30.0])
def test_high_degree_chebyshev(L):
  mu, N = 1.0, 15
  steps = QuadraticFunctionOptimizer(mu=mu, L=L, N=N).chebyshev_steps()
  ev = QuadraticFunctionEvaluator(steps=steps, mu=mu, L=L, N=N)
  ver = QuadraticFunctionVerifier(steps=steps, mu=mu, L=L, N=N)
  assert np.isclose(ver.verified_worst_case_error(), ev.optimal_error(), rtol=1e-8, atol=0)


def test_gradient_descent_and_polynomial():
  A, b, x0 = np.diag([2., 8.]), np.array([2., 8.]), np.array([2., 2.])
  steps = [0.2, 0.2]
  opt = QuadraticFunctionOptimizer(A=A, b=b, x0=x0, steps=steps, lambdas=[2, 8])
  np.testing.assert_allclose(opt.gradient_descent(), [[2, 2], [1.6, 0.4], [1.36, 1.36]])
  np.testing.assert_allclose(opt.error_polynomial(), [0.36, 0.36])


def test_prefix_errors_and_anytime_score():
  # Для mu=1, L=4: R_1*=3/5; R_2*=9/41.
  ev = QuadraticFunctionEvaluator(steps=[1/3, 1/2], mu=1, L=4, N=2)
  ver = QuadraticFunctionVerifier(steps=[1/3, 1/2], mu=1, L=4, N=2)
  expected = [2/3, 1/3]
  np.testing.assert_allclose(ev.prefix_errors(), expected, rtol=1e-10)
  np.testing.assert_allclose(ver.verified_prefix_errors(), expected, rtol=1e-10)
  assert ev.anytime_score() == pytest.approx(41/27)
  assert ver.verified_anytime_score() == pytest.approx(41/27)


@pytest.mark.parametrize("mu,L,N", [(0, 4, 2), (4, 4, 2), (5, 4, 2),
                                    (1, np.inf, 2), (1, 4, 0), (1, 4, 3), (1, 4, 2.5)])
def test_invalid_parameters(mu, L, N):
  for cls in (QuadraticFunctionEvaluator, QuadraticFunctionVerifier, QuadraticFunctionOptimizer):
    with pytest.raises(ValueError):
      cls(steps=[0.4, 0.4], mu=mu, L=L, N=N)


def test_grid_can_miss_maximum():
  ev = QuadraticFunctionEvaluator(steps=[1/4, 1], mu=1, L=4)
  ver = QuadraticFunctionVerifier(steps=[1/4, 1], mu=1, L=4)
  assert ev.worst_case_error(grid_size=2) == 0
  assert ver.verified_worst_case_error() == pytest.approx(9/16)


def test_verifier_repeated_roots_and_outside_interval():
  for steps in ([0.4, 0.4, 0.4], [0.01, 2.0, 0.4], [1., 1., 0.25, 0.25]):
    ev = QuadraticFunctionEvaluator(steps=steps, mu=1, L=4)
    ver = QuadraticFunctionVerifier(steps=steps, mu=1, L=4)
    np.testing.assert_allclose(ev.prefix_errors(100_001), ver.verified_prefix_errors(), rtol=1e-7, atol=1e-12)


def test_powell_no_degradation():
  opt = QuadraticFunctionOptimizer(mu=1, L=2, N=5, grid_size=1001)
  start = opt.chebyshev_greedy_steps()
  opt.reset_statistics()
  found = opt.scipy_powell_steps(initial_steps={"greedy": start}, maxfev=100)
  def score(steps):
    return QuadraticFunctionEvaluator(steps=steps, mu=1, L=2).anytime_score(1001)
  assert score(found) <= score(start) + 1e-12
  assert opt.n_evaluations == opt.solver_runs[0]["nfev"] + 1
