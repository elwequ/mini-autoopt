import csv
import json
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np

from src.evaluator import QuadraticFunctionEvaluator
from src.optimizer import QuadraticFunctionOptimizer
from src.verifier import QuadraticFunctionVerifier


def evaluate_metrics(steps, mu, L, grid_size=10_001):
  """Поисковые метрики на сетке; финальный результат проверяется отдельно."""
  evaluator = QuadraticFunctionEvaluator(steps=steps, mu=mu, L=L)
  return evaluator.worst_case_error(grid_size), evaluator.anytime_score(grid_size)


def run_strategies_for_config(mu, L, N, grid_size=10_001, random_trials=300,
                              seed=42, powell_maxfev=1500):
  """Пять стратегий; алгоритмы находятся в optimizer.py, не здесь."""
  opt = QuadraticFunctionOptimizer(mu=mu, L=L, N=N, grid_size=grid_size)
  results = []

  def run(name, search, prerequisites=()):
    opt.reset_statistics()
    t0 = time.perf_counter()
    steps = search()
    runtime = time.perf_counter() - t0
    n_eval, n_prefix = opt.n_evaluations, opt.n_prefix_evaluations
    solver_runs = list(opt.solver_runs)

    # Единая независимая финальная оценка, в том числе для Powell.
    t0 = time.perf_counter()
    evaluator = QuadraticFunctionEvaluator(steps=steps, mu=mu, L=L, N=N)
    verifier = QuadraticFunctionVerifier(steps=steps, mu=mu, L=L, N=N)
    grid_errors = evaluator.prefix_errors(grid_size)
    checked_errors = verifier.verified_prefix_errors()
    optimum = evaluator.optimal_errors()
    grid_J = float(np.max(grid_errors / optimum))
    J = float(np.max(checked_errors / optimum))
    # Большое расхождение — диагностический флаг, не доказательство ошибки.
    discrepancy = float(np.max(np.abs(grid_errors - checked_errors) / optimum))
    verification_runtime = time.perf_counter() - t0
    row = {
        "mu": mu, "L": L, "N": N, "method": name,
        "steps": steps.tolist(), "R_N": float(checked_errors[-1]), "J": J,
        "R_N_grid": float(grid_errors[-1]), "J_grid": grid_J,
        "max_normalized_discrepancy": discrepancy,
        "n_evaluations": n_eval + sum(r["n_evaluations"] for r in prerequisites),
        "n_prefix_evaluations": n_prefix + sum(r["n_prefix_evaluations"] for r in prerequisites),
        "runtime": runtime + sum(r["runtime"] for r in prerequisites),
        "search_n_evaluations": n_eval, "search_runtime": runtime,
        "verification_runtime": verification_runtime,
        "seed": seed, "grid_size": grid_size, "random_trials": random_trials,
        "powell_maxfev_per_start": powell_maxfev,
        "solver_runs": solver_runs,
    }
    results.append(row)
    return row

  run("Constant", opt.constant_steps)
  run("Chebyshev sorted", opt.chebyshev_sorted_steps)
  run("Chebyshev random", lambda: opt.chebyshev_random_steps(random_trials, seed))
  run("Chebyshev greedy", opt.chebyshev_greedy_steps)
  # Все четыре уже вычисленные стартовые точки. Их подготовка включена
  # в полную стоимость Powell как самостоятельного метода.
  starts = {r["method"]: r["steps"] for r in results}
  run("SciPy (Powell)", lambda: opt.scipy_powell_steps(initial_steps=starts,
      maxfev=powell_maxfev), prerequisites=tuple(results))
  return results


def save_results(all_results, output_dir):
  """Сохраняет результаты прогонов в JSON и CSV."""
  output_dir.mkdir(parents=True, exist_ok=True)

  json_path = output_dir / "experiment_results.json"
  with open(json_path, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False, allow_nan=False)

  csv_path = output_dir / "experiment_results.csv"
  fieldnames = list(all_results[0])
  with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in all_results:
      row_copy = row.copy()
      row_copy["steps"] = json.dumps(row_copy["steps"])
      row_copy["solver_runs"] = json.dumps(row_copy["solver_runs"], ensure_ascii=False)
      writer.writerow(row_copy)

  print(f"Результаты сохранены в:\n  - {json_path}\n  - {csv_path}")


def plot_all_charts(all_results, plots_dir, grid_size=10_001):
  """Строит 3 графика по образцу из ТЗ."""
  plots_dir.mkdir(parents=True, exist_ok=True)

  # Выбираем показательный срез для графиков №1 и №2: mu=1.0, L=10.0, N=5
  target_mu, target_L, target_N = 1.0, 10.0, 5
  subset = [
      r
      for r in all_results
      if r["mu"] == target_mu and r["L"] == target_L and r["N"] == target_N
  ]
  by_method = {r["method"]: r for r in subset}

  # --- ГРАФИК №1: Полином ошибки p(lambda) ---
  lambdas = np.linspace(target_mu, target_L, 1000)
  plt.figure(figsize=(8, 5))
  for method_name in ["Constant", "Chebyshev sorted", "SciPy (Powell)"]:
    steps = np.array(by_method[method_name]["steps"])
    # p_N(lambda) = prod(1 - h_j * lambda)
    poly_vals = np.prod(1.0 - steps[:, None] * lambdas[None, :], axis=0)
    plt.plot(lambdas, poly_vals, label=method_name, linewidth=2)

  plt.axhline(0.0, color="gray", linestyle="--", linewidth=1)
  plt.title(f"График №1. Полином ошибки $p_N(\\lambda)$ (L={target_L}, N={target_N})")
  plt.xlabel("Собственное значение $\\lambda \\in [\\mu, L]$")
  plt.ylabel("$p_N(\\lambda)$")
  plt.legend()
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.savefig(plots_dir / "plot1_error_polynomial.png", dpi=150)
  plt.close()

  # --- ГРАФИК №2: Worst-case ошибка R_k от итерации k (лог-шкала) ---
  plt.figure(figsize=(8, 5))
  k_axis = np.arange(1, target_N + 1)

  for method_name in [
      "Constant",
      "Chebyshev sorted",
      "Chebyshev greedy",
      "SciPy (Powell)",
  ]:
    steps = np.array(by_method[method_name]["steps"])
    r_k = QuadraticFunctionVerifier(steps=steps, mu=target_mu,
                                     L=target_L, N=target_N).verified_prefix_errors()
    plt.plot(k_axis, r_k, marker="o", label=method_name, linewidth=2)

  # Теоретическая нижняя граница R_k* (оптимум для каждого k)
  r_k_opt = QuadraticFunctionEvaluator(mu=target_mu, L=target_L, N=target_N).optimal_errors()
  plt.plot(
      k_axis,
      r_k_opt,
      color="black",
      linestyle="--",
      label="Optimal bound $R_k^*$",
      linewidth=1.5,
  )

  plt.yscale("log")
  plt.xticks(k_axis)
  plt.title(f"График №2. Промежуточная ошибка $R_k$ по итерациям (L={target_L}, N={target_N})")
  plt.xlabel("Итерация $k$")
  plt.ylabel("Worst-case ошибка $R_k$ (log scale)")
  plt.legend()
  plt.grid(True, which="both", alpha=0.3)
  plt.tight_layout()
  plt.savefig(plots_dir / "plot2_worst_case_trajectory.png", dpi=150)
  plt.close()

  # --- ГРАФИК №3: Сравнение anytime score J по всем стратегиям ---
  methods_order = [
      "Constant",
      "Chebyshev sorted",
      "Chebyshev random",
      "Chebyshev greedy",
      "SciPy (Powell)",
  ]
  # Геометрическое среднее: J меняется на несколько порядков.
  mean_j = []
  for m in methods_order:
    scores = [r["J"] for r in all_results if r["method"] == m]
    mean_j.append(float(np.exp(np.mean(np.log(scores)))))

  plt.figure(figsize=(8, 4.5))
  y_pos = np.arange(len(methods_order))
  bars = plt.barh(y_pos, np.array(mean_j) - 1.0, left=1.0, color="#2b6cb0", height=0.55)
  plt.yticks(y_pos, methods_order)
  plt.gca().invert_yaxis()  # чтобы Constant был сверху, как на примере в ТЗ
  plt.axvline(1.0, color="red", linestyle="--", linewidth=1, label="Идеал (J = 1.0)")

  for bar, val in zip(bars, mean_j):
    plt.text(
        val * 1.04,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center",
        fontsize=10,
    )

  plt.title("График №3. Геометрическое среднее $J$ по задачам (меньше = лучше)")
  plt.xlabel("Anytime score $J$")
  plt.xscale("log")
  plt.xlim(0.9, max(mean_j) * 1.5)
  plt.legend()
  plt.grid(True, axis="x", alpha=0.3)
  plt.tight_layout()
  plt.savefig(plots_dir / "plot3_anytime_score_comparison.png", dpi=150)
  plt.close()

  print(f"Графики успешно сохранены в папку: {plots_dir}")


def main():
  # Фиксируем параметры эксперимента из YAML-блока задания
  mu = 1.0
  condition_numbers = [2, 10, 30]
  horizons = [3, 5, 10, 15]
  grid_size = 10_001
  random_trials = 300
  seed = 42

  all_results = []
  total_tasks = len(condition_numbers) * len(horizons)
  current_task = 0

  for kappa in condition_numbers:
    L = mu * kappa
    for N in horizons:
      current_task += 1
      print(f"[{current_task}/{total_tasks}] Запуск для L={L}, N={N}...")
      task_results = run_strategies_for_config(
          mu=mu,
          L=L,
          N=N,
          grid_size=grid_size,
          random_trials=random_trials,
          seed=seed,
      )
      all_results.extend(task_results)

  base_dir = Path(__file__).resolve().parents[1]
  output_dir = base_dir / "results"
  save_results(all_results, output_dir)
  plot_all_charts(all_results, output_dir / "plots", grid_size=grid_size)


if __name__ == "__main__":
  main()
