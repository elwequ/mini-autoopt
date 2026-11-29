# MiniAutoOPT: исследовательский пайплайн для anytime-оптимизации

Математический практикум · Исследовательский отчёт · Пилотное экспериментальное исследование

## Аннотация

Рассматривается автоматизация поиска последовательностей шагов градиентного спуска на сильно выпуклых квадратичных функциях. Сравниваются четыре режима генерации гипотез с единым независимым численным критерием качества и классические численные методы. Начато 16 из 16 запланированных запусков; 15 завершены, 63 из 64 попыток проверены. Из 47 сравнимых проверенных гипотез 14 содержательно улучшили предыдущий best-so-far. Результаты описательные: исследование не доказывает превосходства одной стратегии.

## 1. Мотивация и связанные работы

AutoOPT объединяет численный дизайн, поиск аналитических формул, формальную проверку и интерпретацию человеком. Dream-RSI отделяет политику исследования от базового агента и улучшает её с помощью replay по сохранённым деревьям. MiniAutoOPT — ограниченный прототип, вдохновлённый этими подходами: структурированная генерация, вычислительная проверка, память, управление поиском и сборка отчёта. Здесь нет BnB-PEP, Lean-сертификации, обучения политики через replay или претензии на воспроизведение этих работ.

## 2. Математическая постановка

Пусть A — вещественная симметричная положительно определённая матрица со спектром в \[μ,L\], 0 &lt; μ &lt; L, а начальная ошибка ненулевая. Шаги hⱼ положительны и определены заранее.

$$
f(x)=\tfrac12 x^T A x-b^T x,\quad e_{k+1}=(I-h_k A)e_k
$$

$$
R_k=\max_{\lambda\in[\mu,L]}\left|\prod_{j=0}^{k-1}(1-h_j\lambda)\right|
$$

Формула точна: ортогональная диагонализация даёт операторную норму полинома от A, а максимум достигается на скалярной квадратичной задаче. Оптимальный постоянный шаг равен 2/(L+μ). Для фиксированного горизонта классическое minimax-решение даёт многочлен Чебышёва.

$$
R_k^*=1/\cosh\!\left(k\,\operatorname{arcosh}\frac{L+\mu}{L-\mu}\right)
$$

$$
J(h)=\max_{1\le k\le N}\frac{R_k}{R_k^*}\quad\longrightarrow\quad\min_{h\in[1/L,1/\mu]^N}
$$

Ограничение на шаги не меняет оптимального значения: проекция каждого положительного шага на этот интервал не увеличивает ни один множитель по модулю. Конечный полином инвариантен относительно перестановок, но его префиксы — нет. При N ≥ 2 имеем J &gt; 1: оптимальный первый шаг даёт корень в середине спектрального интервала, тогда как единственный оптимальный полином степени 2 такого корня не имеет. Компактность допустимой области и непрерывность J обеспечивают достижение минимума, строго большего единицы. Общая формула этого минимума не установлена.

## 3. Архитектура и протокол

LLM предлагает структурированную последовательность; evaluator оценивает префиксы на сетке; verifier независимо ищет экстремумы полиномов; журнал хранит результаты, ошибки, затраты и родительские связи. Стратегия выбирает контекст следующей попытки. Все четыре режима оцениваются одним verifier.

| Режим | Использование истории |
| --- | --- |
| Independent | Независимые запросы без feedback |
| Latest feedback | Последняя гипотеза и сеточная оценка |
| Sequential | Лучшая проверенная гипотеза и обратная связь |
| Branching | Новые корни, развитие лучшей и альтернативных гипотез |

| Параметр | Значение |
| --- | --- |
| Модель | openai/gpt-oss-120b |
| Логических попыток за запуск | 4 |
| Сетка evaluator | 10001 |
| Seed порядка запусков / численного поиска | 42 |
| Повторов по плану | 2 |
| Случайных перестановок (параметр) | 300 |
| Powell maxfev (параметр) | 1500 |

| Постановка | μ | L | κ | N |
| --- | --- | --- | --- | --- |
| 1 | 1.0 | 10.0 | 10 | 5 |
| 2 | 1.0 | 10.0 | 10 | 10 |

Сравнение объединяет несколько архитектурных отличий одновременно; вклад одного механизма не изолирован. Основные статистики качества используют завершённые запуски; кандидатный анализ использует все проверенные гипотезы, включая неполные запуски.

## 4. Аналитическая и численная проверка

| Проверка | Успешно / всего |
| --- | --- |
| Символьные тождества | 16/16 |
| Формулы Чебышёва | 18/18 |
| Высокоточная перепроверка | 73/73 |

Максимальное относительное расхождение при высокоточной перепроверке: 1.621e-14. Для μ=1, L=10, N=5 перебраны все 120 перестановок фиксированного набора шагов Чебышёва. Лучшее J = 2.06203; шаги: 0.181818, 0.102252, 0.819507, 0.122774, 0.350267. Это конечный перебор с численной оценкой, а не глобальная оптимизация непрерывной задачи.

SymPy проверяет выбранные тождества, а mpmath обеспечивает отдельное высокоточное вычисление максимумов. Это не формальная проверка произвольного доказательства и не интервальный сертификат.

[Подробные аналитические доказательства (исходные заметки)](analytical_notes.md)

## 5. Экспериментальные результаты

Проверенные попытки: 63; ошибки выполнения: 1; отклонённые: 0. Полный проверенный бюджет: 15 запусков. Незавершённые запуски не входят в основную таблицу медиан.

| Case | Стратегия | Завершено / план | Лучший J | Медиана J | Худший J |
| --- | --- | --- | --- | --- | --- |
| 1 | Branching | 1/2 | 2.88889 | 2.88889 | 2.88889 |
| 1 | Independent | 2/2 | 2.88887 | 15.9904 | 29.0919 |
| 1 | Latest feedback | 2/2 | 2.88917 | 3.87068 | 4.8522 |
| 1 | Sequential | 2/2 | 2.88867 | 2.88882 | 2.88897 |
| 2 | Branching | 2/2 | 15.6256 | 2564.74 | 5113.86 |
| 2 | Independent | 2/2 | 15.6153 | 15.622 | 15.6287 |
| 2 | Latest feedback | 2/2 | 15.6244 | 15.6252 | 15.6259 |
| 2 | Sequential | 2/2 | 15.6229 | 15.624 | 15.6251 |

Постановка 1: минимальная медиана среди завершённых запусков — Sequential (2.88882, n=2); максимальная — Independent (15.9904, n=2). Это описание наблюдаемой выборки, а не ранжирование генеральных совокупностей.

Постановка 2: минимальная медиана среди завершённых запусков — Independent (15.622, n=2); максимальная — Branching (2564.74, n=2). Это описание наблюдаемой выборки, а не ранжирование генеральных совокупностей.

![01\_final\_quality](figures/01_final_quality.png)

All individual run outcomes; horizontal markers are complete-run medians; fractions give complete runs with a score / all started runs. Dashed baselines have different computational budgets.

### 5.1. Сравнение с численными методами

| Case | Лучший LLM J | ID | Лучший численный метод | J | LLM / численный |
| --- | --- | --- | --- | --- | --- |
| 1 | 2.88867 | job\_006:4 | SciPy (Powell) | 1.50284 | 1.92214 |
| 2 | 15.6153 | job\_012:3 | SciPy (Powell) | 3.48038 | 4.48667 |

Постановка 1: лучший численный кандидат имеет J в 1.92214 раза меньше лучшего LLM-кандидата.

Постановка 2: лучший численный кандидат имеет J в 4.48667 раза меньше лучшего LLM-кандидата.

| Case | Метод | J | Rₙ | Оценок цели при поиске |
| --- | --- | --- | --- | --- |
| 1 | Constant | 4.8522 | 0.366648 | 0 |
| 1 | Chebyshev sorted | 2.88933 | 0.0755633 | 0 |
| 1 | Chebyshev random | 2.06203 | 0.0755633 | 301 |
| 1 | Chebyshev greedy | 2.88933 | 0.0755633 | 15 |
| 1 | SciPy (Powell) | 1.50284 | 0.113559 | 2100 |
| 2 | Constant | 46.9532 | 0.134431 | 0 |
| 2 | Chebyshev sorted | 15.6233 | 0.00286308 | 0 |
| 2 | Chebyshev random | 3.9759 | 0.00286308 | 301 |
| 2 | Chebyshev greedy | 9.89628 | 0.00286308 | 55 |
| 2 | SciPy (Powell) | 3.48038 | 0.00993243 | 4900 |

Это сравнение качества найденных решений, а не равных вычислительных затрат. Ни одна численная эвристика не объявляется глобально оптимальной для anytime-задачи.

![03\_prefix\_profiles](figures/03_prefix_profiles.png)

Verified normalized prefix errors. Exemplars are selected by distance to Chebyshev or lowest J, not by visual appeal; IDs in legend and selected\_profiles.csv.

### 5.2. Динамика и обратная связь

Содержательным улучшением считается снижение цели более чем на 0.1%. Улучшение родителя: 17/31 (54.8%); улучшение предыдущего глобального best-so-far: 14/47 (29.8%). Запусков с улучшением относительно проверенной попытки №1: 10. Независимый поиск также может улучшать best-so-far без обратной связи.

Наибольший наблюдаемый выигрыш от проверенной попытки №1 до лучшей гипотезы: job\_011 (Sequential), J от 5129.84 до 15.6229, коэффициент 328.355; лучший ID попытки 3. Это пример, а не оценка среднего эффекта.

![02\_best\_so\_far](figures/02_best_so_far.png)

Separate best-so-far trajectories for each run. Red crosses mark unsuccessful attempts at the retained incumbent, not new objective values.

![05\_feedback](figures/05_feedback.png)

Improvement fractions for all started runs; denominator counts comparable verified attempts. Independent search has no parent.

### 5.3. Семейства шагов и анализ рассуждений

| Семейство | Число гипотез |
| --- | --- |
| Other | 29 |
| Chebyshev ascending | 17 |
| Other Chebyshev order | 1 |
| Chebyshev descending | 10 |
| Optimal constant | 6 |

Классификация основана на коэффициентах, а не на названиях LLM; порог относительного расстояния 0.5%. Почти оптимальная конечная ошибка (Rₙ/Rₙ\* ≤ 1.05) у 20 гипотез; из них 5 имеют J более чем вдвое выше отсортированных шагов Чебышёва. Усиление ошибки хотя бы на одном префиксе Rₖ&gt;1: 34; на последнем префиксе: 17.

Уровня отсортированных шагов Чебышёва или лучше (допуск 1%) достигли 17 гипотез; из них 17 близки к возрастающей последовательности Чебышёва. Это численная классификация, не утверждение о точном совпадении.

![04\_schedule\_families](figures/04_schedule_families.png)

Counts and within-family medians, separated by case; empty families have no median. Shape labels are heuristic.

Сохранено 23 выбранных экспертных аннотаций к 21 гипотезам. Они не являются исчерпывающей разметкой ошибок.

clear\_error · job\_001:1 · J=828.185. Цитата: «larger steps early reduce the high‑frequency error components». Комментарий: При h=0.9 и λ=10 множитель равен −8. Большой шаг здесь усиливает, а не подавляет высокочастотную компоненту; R\_1=8.

unsupported\_claim · job\_004:4 · J=53.5707. Цитата: «keeping R\_k close to the optimal bound for every k». Комментарий: Конечный полином почти оптимален, но J≈53.57. Близость для всех горизонтов не следует из оптимальности последнего.

correct\_observation · job\_001:2 · J=2.88897. Цитата: «By ordering the steps from smallest to largest». Комментарий: J уменьшился с 828.18 до 2.889. Это подтверждает полезность порядка в данном случае, но не глобальную оптимальность.

### 5.4. Вычислительные затраты и структура поиска

Физических запросов с известным учётом: 115; токены: не менее 150274 (точный итог неизвестен). Записей с неизвестным точным расходом токенов: 42. Время ожидания rate limits учитывается отдельно от остального времени API-клиента; это не полное wall-clock время эксперимента.

![06\_token\_cost](figures/06_token_cost.png)

Arrows indicate token lower bounds, not exact totals; circles complete, X incomplete. Token budgets were not equalized.

![07\_runtime](figures/07_runtime.png)

API-client runtime decomposed into rate-limit waits and remaining time, not end-to-end wall time.

![08\_trees\_case\_1](figures/08_trees_case_1.png)

Actual parent\_id edges for every run. Nodes are chronological; each root has no incoming edge; failed attempts have no J.

![08\_trees\_case\_2](figures/08_trees_case_2.png)

Actual parent\_id edges for every run. Nodes are chronological; each root has no incoming edge; failed attempts have no J.

## 6. Обсуждение и ограничения

Пилот показывает, что программная проверка позволяет обнаруживать плохие численные решения, сохранять лучший результат и анализировать траектории поиска. Само улучшение относительно родителя не гарантирует улучшения глобального результата. Различия между стратегиями требуют повторных запусков с контролем бюджета. Численная проверка не подтверждает истинность всех текстовых рассуждений.

Descriptive pilot, not statistical evidence of superiority.

Complete runs use the configured logical budget; full\_verified\_budget is stricter.

Unknown token usage is a lower bound, not an exact total.

Shape labels are numerical heuristics; selected human-reviewed excerpts are not exhaustive error detection.

Numerical baselines have different computational budgets; no equal-cost claim.

No tool-equipped general-purpose LLM agent was evaluated.

## 7. Заключение и дальнейшая работа

Реализован воспроизводимый прототип автоматизации узкой задачи оптимизации: генерация гипотез, вычислительный эксперимент, независимая проверка, память, выбор направления и отчёт. Полученные данные позволяют оценивать полезность поиска и выявлять характерные ошибки LLM, но не устанавливают превосходство ветвящегося подхода и не демонстрируют открытие нового глобально оптимального метода. Следующие шаги: больше повторов и задач, полноценный tool-equipped baseline, выравнивание вычислительных бюджетов, формальная проверка доказательств и изучение replay.

## Источники

[Kim, Ryu, Das Gupta (2026). A Domain-Specific Harness for End-to-End Automation of Optimization Research. arXiv:2608.07407v1.](https://arxiv.org/abs/2608.07407v1)

[Zheng et al. (2026). Dream-RSI: Recursive Self-Improvement through Evolving Worlds. arXiv:2609.14858v2.](https://arxiv.org/abs/2609.14858v2)

## Приложение. Исходные материалы

[strategy\_comparison — CSV](tables/strategy_comparison.csv)

Complete runs only. Descriptive statistics, not evidence of superiority.

[strategy\_all\_cohorts — CSV](tables/strategy_all_cohorts.csv)

All started, complete and full-verified-budget cohorts. Missing tokens are unknown.

[individual\_runs — CSV](tables/individual_runs.csv)

Known token subtotal is a lower bound when total\_tokens is missing.

[numerical\_comparison — CSV](tables/numerical_comparison.csv)

Numerical baselines use different computational budgets; no equal-cost claim.

[feedback — CSV](tables/feedback.csv)

All started runs. Counts refer to comparable verified attempts; denominator zero means not applicable.

[schedule\_families — CSV](tables/schedule_families.csv)

Shape classification is approximate; a missing family/case is not a zero median.

[selected\_profiles — CSV](tables/selected_profiles.csv)

Closest ascending/descending Chebyshev candidates and best verified LLM per case, selected deterministically.

[reasoning\_examples — CSV](tables/reasoning_examples.csv)

Selected qualitative annotations, not exhaustive error detection.

[benchmark\_coverage — CSV](tables/benchmark_coverage.csv)

Exact token total is unknown if any request has unknown usage.

[Машиночитаемые факты и параметры](report_data.json)

[Контрольные суммы и происхождение материалов](manifest.json)
