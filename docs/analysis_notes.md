Stage 3 — offline analysis of the anytime benchmark
Run
From the project root (after stages 1–2 of the experimental work):
python -m pytest -q
python -m experiments.analyze_benchmark \
    --benchmark results/benchmark/main \
    --analytical results/analytical \
    --output results/analysis \
    --reviews docs/hypothesis_review.json
The review file is specific to the original main.zip benchmark. For a new
benchmark omit --reviews, or supply a separately reviewed JSON file. The
script validates that every excerpt occurs in the exact stored reasoning.
No API requests, no new dependencies beyond the previous stages. The output
must be a new directory; use a different name for subsequent analyses. The
source benchmark and analytical audit are read-only.
Metrics and denominators
- The primary score is the independently verified J = max_k R_k/R_k*.
  Failed/rejected proposals are included in counts and costs but not assigned
  a score. The best-so-far curve carries the last best valid score across a
  failed attempt; this does not impute a score for that attempt.
- relative_parent_improvement = (J_parent - J_current)/J_parent.
  It is undefined for root proposals and for non-verified attempts.
- relative_incumbent_improvement uses the best verified score strictly
  before the current attempt, even for an independent proposal. This is
  different from improving the parent. First valid proposals are excluded
  from the denominator. The exact numerical best is always preserved;
  the descriptive label improved requires >0.1% relative improvement
  (default), worsened requires >0.1% deterioration; otherwise similar.
  This practical threshold does not represent a confidence interval.
- relative_improvement at the run level compares the actual first logical
  attempt, if verified, to the best verified score over the run. It is not
  evidence that feedback caused progress: independent resampling can also
  improve the best result.
- The shape label is based on the submitted numbers: the maximum componentwise
  relative deviation from a reference vector must be ≤0.5%. Sorted multiset
  comparison recognizes near-Chebyshev permutations; the constant candidate
  is tested first. other does not mean mathematically invalid. The threshold
  is for descriptive classification, not a proof of equality.
- near_terminal_optimum means R_N/R_N* <= 1.05 by default. within_sorted_band
  means J <= 1.01 J_sorted, so a substantially better candidate also qualifies.
- prefix_amplification means some R_k > 1+1e-12 (above the initial error),
  not that the trajectory necessarily increases at every step. terminal_amplification
  denotes R_N>1+1e-12 at this finite horizon, not asymptotic divergence.
  A single expanding factor is not sufficient to imply an expanding prefix.
- all_started, complete (the configured logical budget and normal stop)
  and full_verified_budget (all planned attempts yielded a verified score)
  are reported separately. Use complete runs for the main descriptive comparison
  and all started runs for the sensitivity check. Never pool raw J across
  different cases. With only 1–2 runs per cell, no significance test or
  causal claim of superiority is justified.
- Costs: HTTP calls, logical attempts and numerical function evaluations are
  different units. Token totals remain blank when unknown; known_total_tokens
  is then a lower bound. API runtime includes wait time, and is not end-to-end
  benchmark runtime. Provider throttling confounds runtime comparisons.
- The audit matches IDs, case, method and stored scores to the high-precision
  output, with explicit pass checks. Numerical baseline prefixes are recalculated
  with the high-precision implementation. Raw LLM prefixes come from the
  verified journal, not from claims in the response.
Files for downstream visualization/report
File	Granularity
run_metrics.csv	one started run, costs and best result
hypothesis_metrics.csv	one recorded attempt, parent, shape, scores, text, costs
prefix_profiles.csv	one prefix of a verified LLM hypothesis
numerical_prefix_profiles.csv	one prefix of a numerical baseline
strategy_metrics.csv	case × strategy × inclusion policy
family_metrics.csv	case × numerical shape family
numerical_baselines.csv	one numerical baseline, budgets and steps
reasoning_reviews.csv	curated excerpt-level qualitative annotations
summary.json	counts, thresholds, overall descriptive metrics
source_sha256.json	hashes of source files for provenance
findings.md	deterministic preliminary descriptive report


CSV stores lists as JSON strings and missing values as empty cells. Use
candidate_id (job_id:attempt_id) as the unique hypothesis identifier.
reasoning_reviews.csv is a one-to-many table; do not count multiple excerpts
as multiple independent hypotheses. The selected annotations illustrate clear
errors, unsupported claims and correct observations. They are an assistant's
manual reading, not an exhaustive taxonomy, a second-rater study or a formal
proof. Do not interpret absence of annotations as absence of errors.

This is a fixed-tool LLM benchmark, not a comparison against a general-purpose
code-executing agent. Classical numerical optimization used a different budget;
quality comparisons are valid, equal-compute efficiency claims are not.