# Benchmark analysis

Started runs: 16/16; completed: 15; full verified budget: 15.
Verified: 63/64 recorded attempts; failed: 1; rejected: 0.
Known token subtotal: 150274; exact total: unknown; physical calls (known): 115.

## Strategy results (complete runs only)

| Case | Strategy | Runs | Best J | Median J | Worst J | Runs improved / comparable |
|---|---|---:|---:|---:|---:|---:|
| 1 | branching | 1 | 2.88889 | 2.88889 | 2.88889 | 0/1 |
| 1 | independent | 2 | 2.88887 | 15.9904 | 29.0919 | 1/2 |
| 1 | latest | 2 | 2.88917 | 3.87068 | 4.8522 | 1/2 |
| 1 | sequential | 2 | 2.88867 | 2.88882 | 2.88897 | 2/2 |
| 2 | branching | 2 | 15.6256 | 2564.74 | 5113.86 | 2/2 |
| 2 | independent | 2 | 15.6153 | 15.622 | 15.6287 | 2/2 |
| 2 | latest | 2 | 15.6244 | 15.6252 | 15.6259 | 1/2 |
| 2 | sequential | 2 | 15.6229 | 15.624 | 15.6251 | 1/2 |

## Candidate-level findings

Parent comparisons: 17/31 substantive improvements.
Incumbent comparisons: 14/47 substantive improvements.
Run-level first-to-best: 10/16 substantive improvements (all started).
Near terminal optimum: 20/63; prefix amplification (R_k>1): 34/63.
Terminal amplification (R_N>1): 17/63.

Numerical schedule families:
- near_chebyshev_ascending: 17
- near_chebyshev_descending: 10
- near_chebyshev_permutation: 1
- near_optimal_constant: 6
- other: 29

## Reasoning review

23 selected annotations on 21 candidates. Unannotated candidates are not certified correct.

## Limitations

- Descriptive pilot, not statistical evidence of superiority.
- Complete runs use the configured logical budget; full_verified_budget is stricter.
- Unknown token usage is a lower bound, not an exact total.
- Shape labels are numerical heuristics; selected human-reviewed excerpts are not exhaustive error detection.
- Numerical baselines have different computational budgets; no equal-cost claim.
- No tool-equipped general-purpose LLM agent was evaluated.
