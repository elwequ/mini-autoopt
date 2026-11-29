# Individual Runs

Known token subtotal is a lower bound when total_tokens is missing.

| case_id | N | job_id | strategy | repeat | complete | verified | first_J | best_J | best_attempt_id | known_total_tokens | total_tokens | known_api_attempts | rate_limit_wait_seconds | api_runtime_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5 | job_001 | sequential | 1 | True | 4 | 828.185 | 2.88897 | 2 | 10895 | — | 6 | 26.0116 | 43.0735 |
| 1 | 5 | job_002 | latest | 1 | True | 4 | 2.88917 | 2.88917 | 1 | 8401 | — | 7 | 24.0078 | 36.6963 |
| 1 | 5 | job_003 | branching | 1 | True | 4 | 2.88889 | 2.88889 | 1 | 8726 | — | 7 | 23.0116 | 36.0866 |
| 1 | 5 | job_004 | independent | 1 | True | 4 | 2.88887 | 2.88887 | 1 | 6731 | — | 7 | 29.0153 | 39.7549 |
| 1 | 5 | job_005 | branching | 2 | False | 3 | 2.88903 | 2.88903 | 1 | 5327 | — | 7 | 19.0087 | 36.9045 |
| 1 | 5 | job_006 | sequential | 2 | True | 4 | 4.73082 | 2.88867 | 4 | 13727 | — | 7 | 20.0094 | 51.0418 |
| 1 | 5 | job_007 | independent | 2 | True | 4 | 49.4049 | 29.0919 | 2 | 6426 | — | 7 | 34.0106 | 48.4531 |
| 1 | 5 | job_008 | latest | 2 | True | 4 | 53.5696 | 4.8522 | 2 | 9975 | — | 6 | 27.0028 | 46.0961 |
| 2 | 10 | job_009 | latest | 1 | True | 4 | 46.9532 | 15.6259 | 3 | 8370 | — | 8 | 28.0158 | 38.6535 |
| 2 | 10 | job_010 | branching | 1 | True | 4 | 8399.99 | 5113.86 | 3 | 10960 | — | 6 | 37.0059 | 53.7643 |
| 2 | 10 | job_011 | sequential | 1 | True | 4 | 5129.84 | 15.6229 | 3 | 10911 | — | 11 | 46.0254 | 63.6815 |
| 2 | 10 | job_012 | independent | 1 | True | 4 | 5113.38 | 15.6153 | 3 | 8117 | — | 8 | 28.0161 | 43.3511 |
| 2 | 10 | job_013 | latest | 2 | True | 4 | 15.625 | 15.6244 | 4 | 10907 | — | 7 | 29.0133 | 45.9091 |
| 2 | 10 | job_014 | sequential | 2 | True | 4 | 15.6251 | 15.6251 | 1 | 10909 | — | 7 | 43.0106 | 62.2736 |
| 2 | 10 | job_015 | independent | 2 | True | 4 | 5125.48 | 15.6287 | 4 | 10317 | — | 7 | 36.0112 | 54.4321 |
| 2 | 10 | job_016 | branching | 2 | True | 4 | 287.073 | 15.6256 | 4 | 9575 | — | 7 | 28.0127 | 42.1231 |
