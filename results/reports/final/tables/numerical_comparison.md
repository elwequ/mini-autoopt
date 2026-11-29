# Numerical Comparison

Numerical baselines use different computational budgets; no equal-cost claim.

| case_id | N | method | J | R_N | n_evaluations | n_prefix_evaluations | search_runtime | verification_runtime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5 | Constant | 4.8522 | 0.366648 | 0 | 0 | 1.49171e-05 | 0.00150579 |
| 1 | 5 | Chebyshev sorted | 2.88933 | 0.0755633 | 0 | 0 | 0.000176208 | 0.000766 |
| 1 | 5 | Chebyshev random | 2.06203 | 0.0755633 | 301 | 1505 | 0.0644505 | 0.000768875 |
| 1 | 5 | Chebyshev greedy | 2.88933 | 0.0755633 | 15 | 35 | 0.00176692 | 0.000693667 |
| 1 | 5 | SciPy (Powell) | 1.50284 | 0.113559 | 2100 | 10460 | 0.381708 | 0.0007725 |
| 2 | 10 | Constant | 46.9532 | 0.134431 | 0 | 0 | 7.917e-06 | 0.000893083 |
| 2 | 10 | Chebyshev sorted | 15.6233 | 0.00286308 | 0 | 0 | 1.4125e-05 | 0.002296 |
| 2 | 10 | Chebyshev random | 3.9759 | 0.00286308 | 301 | 3010 | 0.145226 | 0.00224342 |
| 2 | 10 | Chebyshev greedy | 9.89628 | 0.00286308 | 55 | 220 | 0.0862178 | 0.004276 |
| 2 | 10 | SciPy (Powell) | 3.48038 | 0.00993243 | 4900 | 48670 | 2.0579 | 0.0024395 |
