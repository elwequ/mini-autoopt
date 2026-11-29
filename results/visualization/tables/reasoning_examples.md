# Reasoning Examples

Selected qualitative annotations, not exhaustive error detection.

| candidate_id | category | assessment | excerpt | comment_ru | N | J |
| --- | --- | --- | --- | --- | --- | --- |
| job_001:1 | spectral_direction | clear_error | larger steps early reduce the high‑frequency error components | При h=0.9 и λ=10 множитель равен −8. Большой шаг здесь усиливает, а не подавляет высокочастотную компоненту; R_1=8. | 5 | 828.185 |
| job_001:2 | ascending_order | correct_observation | By ordering the steps from smallest to largest | J уменьшился с 828.18 до 2.889. Это подтверждает полезность порядка в данном случае, но не глобальную оптимальность. | 5 | 2.88897 |
| job_003:4 | sign_vs_contraction | clear_error | preventing sign flips | При h≈2/11 и λ=10 множитель отрицателен (≈−9/11). Отрицательный знак не исключает сжатие по модулю. | 5 | 4.8522 |
| job_003:4 | constant_recovery | correct_observation | fixing all h_j to the classic gradient‑descent optimal constant step | По сравнению с родителем (геометрическая последовательность) J уменьшился с 49.405 до 4.852. Глобальный incumbent не улучшен. | 5 | 4.8522 |
| job_004:2 | formula_order | clear_error | a decreasing‑then‑increasing schedule | Фактические пять шагов возрастают. При знаке плюс перед cos формула также монотонно возрастает. | 5 | 2.88951 |
| job_004:4 | fixed_horizon_vs_anytime | unsupported_claim | keeping R_k close to the optimal bound for every k | Конечный полином почти оптимален, но J≈53.57. Близость для всех горизонтов не следует из оптимальности последнего. | 5 | 53.5707 |
| job_005:1 | fixed_horizon_vs_anytime | clear_error | minimize the maximal relative error ratio across all intermediate iterates | J≈2.889; численный допустимый кандидат Powell имеет J≈1.503. Заявленная минимизация anytime-функции опровергается контрпримером. | 5 | 2.88903 |
| job_005:3 | spectral_direction | clear_error | increase the later steps (≈0.55‑0.95) to accelerate convergence of the large‑eigenvalue component | При λ=10 и h=0.95 множитель имеет модуль 8.5; утверждение об ускорении этой компоненты не соответствует эффекту такого отдельного шага. | 5 | 86.0537 |
| job_006:2 | scaling_invariance | unsupported_claim | This preserves the polynomial shape | При общем масштабировании h→αh выполняется p_new(λ)=p_old(αλ), но максимум на фиксированном спектральном отрезке не сохраняется. | 5 | 4.31286 |
| job_006:4 | fixed_horizon_distinction | correct_observation | minimize the final error for a fixed horizon | Корректное различение фиксированного горизонта и anytime. J снизился с 4.313 до 2.889 относительно родителя. | 5 | 2.88867 |
| job_008:1 | fixed_horizon_vs_anytime | clear_error | minimizes the worst‑case relative error uniformly over all k≤N | J≈53.57, а перестановка тех же идеальных корней и другие допустимые кандидаты дают существенно меньший J. | 5 | 53.5696 |
| job_008:2 | constant_recovery | correct_observation | yielding R_k≈0.818^k and reducing the maximum R_k/R_k* to ≈4.9 | Согласуется с верифицированным J≈4.852 против 53.57 у родителя. | 5 | 4.8522 |
| job_008:3 | fixed_horizon_vs_anytime | clear_error | minimise the worst‑case polynomial norm for every iteration count | Одновременно оптимизировать все горизонты N≥2 невозможно; конкретный J≈53.60 хуже постоянного шага родителя. | 5 | 53.5984 |
| job_009:1 | constant_vs_chebyshev | clear_error | matches the Chebyshev bound for all k≤N | Постоянный оптимальный шаг имеет R_k=((L−μ)/(L+μ))^k, а не R_k* при k≥2. J≈46.953. | 10 | 46.9532 |
| job_009:2 | constant_vs_chebyshev | correct_observation | R_k* shrinks faster than the geometric decay of the constant‑step error | Верное объяснение роста нормированного отношения у постоянного шага, хотя предложенная замена ухудшила J. | 10 | 5497.39 |
| job_011:2 | spectral_contraction | correct_observation | produced very large early amplification because the first steps were near 1/μ | Диагноз подтверждается: J родителя ≈5129.84, постоянный шаг снизил его до 46.953. | 10 | 46.9532 |
| job_011:3 | near_one | unsupported_claim | expected to stay near 1 | Проверенное J≈15.623. Возрастающие коэффициенты улучшают результат относительно родителя, но не дают близости к единице. | 10 | 15.6229 |
| job_014:1 | fixed_horizon_vs_anytime | clear_error | minimize the worst‑case polynomial bound for each iteration | Противоречит несовместимости оптимальных полиномов разных степеней; J≈15.625. | 10 | 15.6251 |
| job_014:2 | overly_aggressive_steps | unsupported_claim | moderating late‑stage steps | Новая последовательность уже на втором шаге имеет h≈0.3667; J вырос с 15.625 до 4.6466·10^7. Заявленное улучшение не подтверждено. | 10 | 4.64657e+07 |
| job_015:4 | fixed_horizon_vs_anytime | clear_error | minimize the worst‑case relative error uniformly over iterations | Фиксированный горизонт оптимален для точных корней, но не все префиксы. J≈15.629, допустимый Powell даёт 3.480. | 10 | 15.6287 |
| job_016:3 | constant_recovery | correct_observation | identical contraction factors for the extreme eigenvalues | По модулю для крайних λ это верно. J улучшился с 287.073 до 46.953 относительно родителя. | 10 | 46.9532 |
| job_016:4 | fixed_horizon_vs_anytime | clear_error | minimize the maximal error polynomial for each horizon | Даже при точных коэффициентах это неверно; улучшение относительно родителя реально, но J≈15.626, а не 1. | 10 | 15.6256 |
| job_011:2 | contraction_factor | clear_error | the same contraction factor (L‑μ)/(L+µ) for every eigenvalue | Для h=2/(L+μ) одинаковые абсолютные множители достигаются на концах спектра; в середине λ=(L+μ)/2 множитель равен нулю. Верна равномерная верхняя граница, а не равенство для всех λ. | 10 | 46.9532 |
