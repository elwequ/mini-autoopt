# MiniAutoOPT — presentation assets

All figures use the stage-3 analysis tables. PNG: 300 DPI; SVG: editable vector graphics.

## Figures

- [01_final_quality](figures/01_final_quality.png) ([SVG](figures/01_final_quality.svg)): All individual run outcomes; horizontal markers are complete-run medians; fractions give complete runs with a score / all started runs. Dashed baselines have different computational budgets.
- [02_best_so_far](figures/02_best_so_far.png) ([SVG](figures/02_best_so_far.svg)): Separate best-so-far trajectories for each run. Red crosses mark unsuccessful attempts at the retained incumbent, not new objective values.
- [03_prefix_profiles](figures/03_prefix_profiles.png) ([SVG](figures/03_prefix_profiles.svg)): Verified normalized prefix errors. Exemplars are selected by distance to Chebyshev or lowest J, not by visual appeal; IDs in legend and selected_profiles.csv.
- [04_schedule_families](figures/04_schedule_families.png) ([SVG](figures/04_schedule_families.svg)): Counts and within-family medians, separated by case; empty families have no median. Shape labels are heuristic.
- [05_feedback](figures/05_feedback.png) ([SVG](figures/05_feedback.svg)): Improvement fractions for all started runs; denominator counts comparable verified attempts. Independent search has no parent.
- [06_token_cost](figures/06_token_cost.png) ([SVG](figures/06_token_cost.svg)): Arrows indicate token lower bounds, not exact totals; circles complete, X incomplete. Token budgets were not equalized.
- [07_runtime](figures/07_runtime.png) ([SVG](figures/07_runtime.svg)): API-client runtime decomposed into rate-limit waits and remaining time, not end-to-end wall time.
- [08_trees_case_1](figures/08_trees_case_1.png) ([SVG](figures/08_trees_case_1.svg)): Actual parent_id edges for every run. Nodes are chronological; each root has no incoming edge; failed attempts have no J.
- [08_trees_case_2](figures/08_trees_case_2.png) ([SVG](figures/08_trees_case_2.svg)): Actual parent_id edges for every run. Nodes are chronological; each root has no incoming edge; failed attempts have no J.

## Tables

- [strategy_comparison](tables/strategy_comparison.csv) ([Markdown](tables/strategy_comparison.md)): Complete runs only. Descriptive statistics, not evidence of superiority.
- [strategy_all_cohorts](tables/strategy_all_cohorts.csv) ([Markdown](tables/strategy_all_cohorts.md)): All started, complete and full-verified-budget cohorts. Missing tokens are unknown.
- [individual_runs](tables/individual_runs.csv) ([Markdown](tables/individual_runs.md)): Known token subtotal is a lower bound when total_tokens is missing.
- [numerical_comparison](tables/numerical_comparison.csv) ([Markdown](tables/numerical_comparison.md)): Numerical baselines use different computational budgets; no equal-cost claim.
- [feedback](tables/feedback.csv) ([Markdown](tables/feedback.md)): All started runs. Counts refer to comparable verified attempts; denominator zero means not applicable.
- [schedule_families](tables/schedule_families.csv) ([Markdown](tables/schedule_families.md)): Shape classification is approximate; a missing family/case is not a zero median.
- [selected_profiles](tables/selected_profiles.csv) ([Markdown](tables/selected_profiles.md)): Closest ascending/descending Chebyshev candidates and best verified LLM per case, selected deterministically.
- [reasoning_examples](tables/reasoning_examples.csv) ([Markdown](tables/reasoning_examples.md)): Selected qualitative annotations, not exhaustive error detection.
- [benchmark_coverage](tables/benchmark_coverage.csv) ([Markdown](tables/benchmark_coverage.md)): Exact token total is unknown if any request has unknown usage.

## Limitations

- Descriptive pilot, not statistical evidence of superiority.
- Complete runs use the configured logical budget; full_verified_budget is stricter.
- Unknown token usage is a lower bound, not an exact total.
- Shape labels are numerical heuristics; selected human-reviewed excerpts are not exhaustive error detection.
- Numerical baselines have different computational budgets; no equal-cost claim.
- No tool-equipped general-purpose LLM agent was evaluated.
