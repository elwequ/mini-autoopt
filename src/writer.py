"""Deterministic, offline research report for MiniAutoOPT.

No network calls. Numerical statements come from verified analysis tables,
not from the language model. Markdown and HTML share one report representation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
import hashlib
import json
import math
import shutil
import tempfile

import pandas as pd

from src.analysis import validate_audit
from src.visualization import load_analysis, LABELS, FAMILY_LABELS, INPUTS


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def safe_file(root: Path, relative: str) -> Path:
    """Reject traversal, absolute paths and symlinks escaping the source root."""
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or '..' in Path(relative).parts or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Invalid source file: {relative}')
    return path


def verify_hashes(root: Path, hashes: dict) -> None:
    if not hashes:
        raise ValueError(f'Empty checksum manifest: {root}')
    for name, expected in hashes.items():
        if digest(safe_file(root, name)) != expected:
            raise ValueError(f'Checksum mismatch: {root / name}')


def number(value) -> str:
    if pd.isna(value):
        return '—'
    return f'{float(value):.6g}'


def fraction(a: int, b: int) -> str:
    return f'{a}/{b} ({100*a/b:.1f}%)' if b else '—'


def md_text(value) -> str:
    # Escape external text so saved model excerpts cannot inject Markdown or HTML.
    return (str(value).replace('\\', '\\\\').replace('&', '&amp;')
            .replace('<', '&lt;').replace('>', '&gt;')
            .replace('|', r'\|').replace('`', r'\`').replace('*', r'\*')
            .replace('_', r'\_').replace('[', r'\[').replace(']', r'\]')
            .replace('\r', ' ').replace('\n', ' '))


@dataclass
class Document:
    """Small shared document model; both formats use exactly the same data."""
    md: list[str] = field(default_factory=list)
    html: list[str] = field(default_factory=list)

    def heading(self, text: str, level: int = 2):
        self.md.append('#' * level + ' ' + md_text(text))
        self.html.append(f'<h{level}>{escape(text)}</h{level}>')

    def paragraph(self, text: str):
        self.md.append(md_text(text))
        self.html.append(f'<p>{escape(text)}</p>')

    def equation(self, latex: str, plain: str):
        self.md.append('$$\n' + latex + '\n$$')
        self.html.append(f'<div class="equation">{escape(plain)}</div>')

    def table(self, headers, rows):
        headers = [str(x) for x in headers]
        rows = [[str(x) for x in row] for row in rows]
        if any(len(row) != len(headers) for row in rows):
            raise ValueError('Table width mismatch')
        line = lambda row: '| ' + ' | '.join(map(md_text, row)) + ' |'
        self.md.append('\n'.join([line(headers), line(['---'] * len(headers)), *map(line, rows)]))
        self.html.append('<div class="table-wrap"><table><thead><tr>' + ''.join(f'<th>{escape(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{escape(x)}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table></div>')

    def link(self, label: str, url: str):
        # URLs are generated internally from validated manifest paths or fixed references.
        self.md.append(f'[{md_text(label)}]({url})')
        self.html.append(f'<p><a href="{escape(url, quote=True)}">{escape(label)}</a></p>')

    def figure(self, item: dict):
        path = item['png']
        caption = item['caption']
        self.md.append(f'![{md_text(item["id"])}]({path})\n\n{md_text(caption)}')
        self.html.append(f'<figure><img src="{escape(path, quote=True)}" alt="{escape(item["id"], quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>')

    def save(self, output: Path):
        (output / 'report.md').write_text('\n\n'.join(self.md) + '\n', encoding='utf-8')
        css = '''body{margin:0;background:#f3f5f7;color:#172638;font:16px/1.65 system-ui,sans-serif}main{max-width:1000px;margin:32px auto;background:white;padding:48px;box-shadow:0 2px 12px #0001}h1{font-size:2rem;line-height:1.2;color:#12304c}h2{border-top:1px solid #d5dee7;padding-top:22px;margin-top:38px;color:#12304c}h3{color:#254c6f}p{margin:12px 0}.equation{background:#f4f7fa;padding:14px;text-align:center;font-family:Georgia,serif;font-size:1.1rem;overflow:auto}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.88rem;margin:16px 0}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #dce3ea}th{background:#e8eff5}figure{margin:24px 0}img{max-width:100%;height:auto}figcaption{font-size:.85rem;color:#526174}a{color:#165b91;overflow-wrap:anywhere}@media(max-width:700px){main{margin:0;padding:20px}}@media print{body{background:white}main{margin:0;padding:0;box-shadow:none}figure,table{break-inside:avoid}h2,h3{break-after:avoid}}'''
        html = '<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MiniAutoOPT — исследовательский отчёт</title><style>' + css + '</style></head><body><main>' + '\n'.join(self.html) + '</main></body></html>'
        (output / 'report.html').write_text(html, encoding='utf-8')


def load_inputs(benchmark: Path, analytical: Path, analysis: Path, visualization: Path):
    """Validate the chain of input artifacts, including the analytical audit."""
    manifest = read_json(visualization / 'manifest.json')
    if manifest['format_version'] != 1:
        raise ValueError('Unsupported visualization manifest')
    required_analysis = {f'{name}.csv' for name in INPUTS} | {'summary.json', 'source_sha256.json'}
    if not required_analysis.issubset(manifest['analysis_sha256']):
        raise ValueError('Missing checksums for analysis inputs')
    verify_hashes(analysis, manifest['analysis_sha256'])
    verify_hashes(visualization, manifest['output_sha256'])
    sources = read_json(analysis / 'source_sha256.json')
    required_sources = {'benchmark/benchmark_config.json', 'benchmark/runs.csv',
                        'benchmark/attempts.csv', 'benchmark/numerical_baselines.csv',
                        'analytical/benchmark_formula_audit.csv'}
    if not required_sources.issubset(sources):
        raise ValueError('Missing upstream data checksums')
    for prefix, root in [('benchmark', benchmark), ('analytical', analytical)]:
        verify_hashes(root, {name.split('/', 1)[1]: sha for name, sha in sources.items() if name.startswith(prefix + '/')})
    data = load_analysis(analysis)
    config = read_json(benchmark / 'benchmark_config.json')
    summary = read_json(analytical / 'summary.json')
    verified = data.attempts[data.attempts.status == 'verified']
    expected = {('llm', x.candidate_id): (x.N, x.strategy, x.J, x.R_N) for x in verified.itertuples()}
    expected.update({('numerical', f'case_{x.case_id}:{x.method}'): (x.N, x.method, x.J, x.R_N) for x in data.baselines.itertuples()})
    maximum = validate_audit(analytical, expected)
    if (summary['benchmark_candidates'] != len(expected) or summary['benchmark_passed'] != len(expected)
            or not math.isclose(maximum, summary['max_benchmark_relative_difference'], rel_tol=1e-8, abs_tol=1e-18)
            or not math.isclose(maximum, data.summary['max_audit_relative_difference'], rel_tol=1e-8, abs_tol=1e-18)):
        raise ValueError('Analytical audit summary mismatch')
    symbolic = read_json(analytical / 'symbolic_checks.json')
    cheb = pd.read_csv(analytical / 'chebyshev_checks.csv')
    for key, n, passed in [('symbolic', len(symbolic), sum(x['passed'] is True for x in symbolic)),
                           ('chebyshev', len(cheb), int(cheb.passed.eq(True).sum()))]:
        if not n or n != passed or summary[key+'_checks'] != n or summary[key+'_passed'] != passed:
            raise ValueError(f'Failed or inconsistent {key} checks')
    example = read_json(analytical / 'permutation_counterexample.json')
    enum = read_json(analytical / 'chebyshev_permutation_search.json')
    if (example['passed'] is not True or summary['counterexample_passed'] is not True or enum != summary['permutation_search']
            or enum['permutations'] != math.factorial(enum['N'])
            or not math.isclose(enum['J'], enum['reference_J'], rel_tol=1e-8)):
        raise ValueError('Permutation check mismatch')
    # Manifest references must themselves be checksummed and unique.
    ids, artifact_paths = set(), set()
    for group, fields in [('figures', ('png', 'svg')), ('tables', ('csv', 'markdown'))]:
        for item in manifest[group]:
            if item['id'] in ids:
                raise ValueError('Duplicate manifest item')
            ids.add(item['id'])
            for field in fields:
                name = item[field]
                if name not in manifest['output_sha256'] or not name.startswith(group + '/'):
                    raise ValueError(f'Untracked artifact: {name}')
                safe_file(visualization, name)
                if name in artifact_paths:
                    raise ValueError(f'Duplicate artifact path: {name}')
                artifact_paths.add(name)
    if artifact_paths != set(manifest['output_sha256']):
        raise ValueError('Unexpected output checksum entry')
    if len(config['plan']) != data.summary['planned_runs']:
        raise ValueError('Benchmark plan mismatch')
    return data, config, summary, manifest


def make_report(data, config, audit, manifest) -> Document:
    """Build an article-style narrative using measured quantities and cautious claims."""
    d = Document()
    s = data.summary
    t = s['thresholds']
    v = data.attempts[data.attempts.status == 'verified']
    figs = {x['id']: x for x in manifest['figures']}
    d.heading('MiniAutoOPT: исследовательский пайплайн для anytime-оптимизации', 1)
    d.paragraph('Математический практикум · Исследовательский отчёт · Пилотное экспериментальное исследование')
    d.heading('Аннотация')
    d.paragraph(f'Рассматривается автоматизация поиска последовательностей шагов градиентного спуска на сильно выпуклых квадратичных функциях. Сравниваются четыре режима генерации гипотез с единым независимым численным критерием качества и классические численные методы. Начато {s["started_runs"]} из {s["planned_runs"]} запланированных запусков; {s["complete_runs"]} завершены, {s["verified"]} из {s["attempts"]} попыток проверены. Из {s["incumbent_comparisons"]} сравнимых проверенных гипотез {s["incumbent_improved"]} содержательно улучшили предыдущий best-so-far. Результаты описательные: исследование не доказывает превосходства одной стратегии.')
    d.heading('1. Мотивация и связанные работы')
    d.paragraph('AutoOPT объединяет численный дизайн, поиск аналитических формул, формальную проверку и интерпретацию человеком. Dream-RSI отделяет политику исследования от базового агента и улучшает её с помощью replay по сохранённым деревьям. MiniAutoOPT — ограниченный прототип, вдохновлённый этими подходами: структурированная генерация, вычислительная проверка, память, управление поиском и сборка отчёта. Здесь нет BnB-PEP, Lean-сертификации, обучения политики через replay или претензии на воспроизведение этих работ.')
    d.heading('2. Математическая постановка')
    d.paragraph('Пусть A — вещественная симметричная положительно определённая матрица со спектром в [μ,L], 0 < μ < L, а начальная ошибка ненулевая. Шаги hⱼ положительны и определены заранее.')
    d.equation(r'f(x)=\tfrac12 x^T A x-b^T x,\quad e_{k+1}=(I-h_k A)e_k', 'f(x) = ½ xᵀAx − bᵀx;   eₖ₊₁ = (I − hₖA)eₖ')
    d.equation(r'R_k=\max_{\lambda\in[\mu,L]}\left|\prod_{j=0}^{k-1}(1-h_j\lambda)\right|', 'Rₖ = max over λ ∈ [μ,L] |∏ⱼ₌₀ᵏ⁻¹ (1 − hⱼλ)|')
    d.paragraph('Формула точна: ортогональная диагонализация даёт операторную норму полинома от A, а максимум достигается на скалярной квадратичной задаче. Оптимальный постоянный шаг равен 2/(L+μ). Для фиксированного горизонта классическое minimax-решение даёт многочлен Чебышёва.')
    d.equation(r'R_k^*=1/\cosh\!\left(k\,\operatorname{arcosh}\frac{L+\mu}{L-\mu}\right)', 'Rₖ* = 1 / cosh(k arcosh((L+μ)/(L−μ)))')
    d.equation(r'J(h)=\max_{1\le k\le N}\frac{R_k}{R_k^*}\quad\longrightarrow\quad\min_{h\in[1/L,1/\mu]^N}', 'J(h) = max₁≤ₖ≤ₙ Rₖ/Rₖ* → min over h ∈ [1/L,1/μ]ᴺ')
    d.paragraph('Ограничение на шаги не меняет оптимального значения: проекция каждого положительного шага на этот интервал не увеличивает ни один множитель по модулю. Конечный полином инвариантен относительно перестановок, но его префиксы — нет. При N ≥ 2 имеем J > 1: оптимальный первый шаг даёт корень в середине спектрального интервала, тогда как единственный оптимальный полином степени 2 такого корня не имеет. Компактность допустимой области и непрерывность J обеспечивают достижение минимума, строго большего единицы. Общая формула этого минимума не установлена.')
    d.heading('3. Архитектура и протокол')
    d.paragraph('LLM предлагает структурированную последовательность; evaluator оценивает префиксы на сетке; verifier независимо ищет экстремумы полиномов; журнал хранит результаты, ошибки, затраты и родительские связи. Стратегия выбирает контекст следующей попытки. Все четыре режима оцениваются одним verifier.')
    d.table(['Режим','Использование истории'], [('Independent','Независимые запросы без feedback'),('Latest feedback','Последняя гипотеза и сеточная оценка'),('Sequential','Лучшая проверенная гипотеза и обратная связь'),('Branching','Новые корни, развитие лучшей и альтернативных гипотез')])
    d.table(['Параметр','Значение'], [('Модель',config['model']),('Логических попыток за запуск',config['attempts']),('Сетка evaluator',config['grid_size']),('Seed порядка запусков / численного поиска',config['seed']),('Повторов по плану',config.get('repeats','см. план')),('Случайных перестановок (параметр)',config.get('random_trials','—')),('Powell maxfev (параметр)',config.get('powell_maxfev','—'))])
    d.table(['Постановка','μ','L','κ','N'],[(i,p['mu'],p['L'],number(p['L']/p['mu']),p['N']) for i,p in enumerate(config['cases'],1)])
    d.paragraph('Сравнение объединяет несколько архитектурных отличий одновременно; вклад одного механизма не изолирован. Основные статистики качества используют завершённые запуски; кандидатный анализ использует все проверенные гипотезы, включая неполные запуски.')
    d.heading('4. Аналитическая и численная проверка')
    d.table(['Проверка','Успешно / всего'],[("Символьные тождества",f'{audit["symbolic_passed"]}/{audit["symbolic_checks"]}'),('Формулы Чебышёва',f'{audit["chebyshev_passed"]}/{audit["chebyshev_checks"]}'),('Высокоточная перепроверка',f'{audit["benchmark_passed"]}/{audit["benchmark_candidates"]}')])
    e = audit['permutation_search']
    d.paragraph(f'Максимальное относительное расхождение при высокоточной перепроверке: {audit["max_benchmark_relative_difference"]:.3e}. Для μ={e["mu"]}, L={e["L"]}, N={e["N"]} перебраны все {e["permutations"]} перестановок фиксированного набора шагов Чебышёва. Лучшее J = {number(e["reference_J"])}; шаги: '+', '.join(number(x) for x in e['steps'])+'. Это конечный перебор с численной оценкой, а не глобальная оптимизация непрерывной задачи.')
    d.paragraph('SymPy проверяет выбранные тождества, а mpmath обеспечивает отдельное высокоточное вычисление максимумов. Это не формальная проверка произвольного доказательства и не интервальный сертификат.')
    d.link('Подробные аналитические доказательства (исходные заметки)', 'analytical_notes.md')
    d.heading('5. Экспериментальные результаты')
    d.paragraph(f'Проверенные попытки: {s["verified"]}; ошибки выполнения: {s["failed"]}; отклонённые: {s["rejected"]}. Полный проверенный бюджет: {s["full_verified_budget_runs"]} запусков. Незавершённые запуски не входят в основную таблицу медиан.')
    g = data.strategies[data.strategies.cohort == 'complete']
    d.table(['Case','Стратегия','Завершено / план','Лучший J','Медиана J','Худший J'],[(x.case_id,LABELS[x.strategy],f'{x.runs}/{x.planned_runs}',number(x.best_J),number(x.median_best_J),number(x.worst_best_J)) for x in g.itertuples()])
    for case, group in g.groupby('case_id', sort=True):
        scored = group[group.median_best_J.notna()]
        if len(scored):
            lo, hi = scored.loc[scored.median_best_J.idxmin()], scored.loc[scored.median_best_J.idxmax()]
            d.paragraph(f'Постановка {case}: минимальная медиана среди завершённых запусков — {LABELS[lo.strategy]} ({number(lo.median_best_J)}, n={lo.runs_with_best}); максимальная — {LABELS[hi.strategy]} ({number(hi.median_best_J)}, n={hi.runs_with_best}). Это описание наблюдаемой выборки, а не ранжирование генеральных совокупностей.')
    d.figure(figs['01_final_quality'])
    d.heading('5.1. Сравнение с численными методами',3)
    rows=[]
    for case, group in data.baselines.groupby('case_id',sort=True):
        candidates=v[v.case_id == case]
        best=group.loc[group.J.idxmin()]
        llm=candidates.loc[candidates.J.idxmin()] if len(candidates) else None
        rows.append((case,number(llm.J) if llm is not None else '—',llm.candidate_id if llm is not None else '—',best.method,number(best.J),number(llm.J/best.J) if llm is not None else '—'))
    d.table(['Case','Лучший LLM J','ID','Лучший численный метод','J','LLM / численный'],rows)
    for case, group in data.baselines.groupby('case_id', sort=True):
        candidates=v[v.case_id == case]
        if len(candidates):
            ratio = candidates.J.min()/group.J.min()
            if ratio > 1:
                d.paragraph(f'Постановка {case}: лучший численный кандидат имеет J в {number(ratio)} раза меньше лучшего LLM-кандидата.')
            elif ratio < 1:
                d.paragraph(f'Постановка {case}: лучший LLM-кандидат имеет J в {number(1/ratio)} раза меньше лучшего численного кандидата.')
    d.table(['Case','Метод','J','Rₙ','Оценок цели при поиске'],[(x.case_id,x.method,number(x.J),number(x.R_N),x.n_evaluations) for x in data.baselines.itertuples()])
    d.paragraph('Это сравнение качества найденных решений, а не равных вычислительных затрат. Ни одна численная эвристика не объявляется глобально оптимальной для anytime-задачи.')
    d.figure(figs['03_prefix_profiles'])
    d.heading('5.2. Динамика и обратная связь',3)
    d.paragraph(f'Содержательным улучшением считается снижение цели более чем на {100*t["relative_improvement"]:g}%. Улучшение родителя: {fraction(s["parent_improved"],s["parent_comparisons"])}; улучшение предыдущего глобального best-so-far: {fraction(s["incumbent_improved"],s["incumbent_comparisons"])}. Запусков с улучшением относительно проверенной попытки №1: {s["runs_improved"]}. Независимый поиск также может улучшать best-so-far без обратной связи.')
    comparable=data.runs.dropna(subset=['first_J','best_J'])
    if len(comparable):
        strongest=comparable.loc[(comparable.first_J/comparable.best_J).idxmax()]
        d.paragraph(f'Наибольший наблюдаемый выигрыш от проверенной попытки №1 до лучшей гипотезы: {strongest.job_id} ({LABELS[strongest.strategy]}), J от {number(strongest.first_J)} до {number(strongest.best_J)}, коэффициент {number(strongest.first_J/strongest.best_J)}; лучший ID попытки {int(strongest.best_attempt_id)}. Это пример, а не оценка среднего эффекта.')
    d.figure(figs['02_best_so_far']); d.figure(figs['05_feedback'])
    d.heading('5.3. Семейства шагов и анализ рассуждений',3)
    d.table(['Семейство','Число гипотез'],[(FAMILY_LABELS.get(k,k),n) for k,n in s['family_counts'].items()])
    d.paragraph(f'Классификация основана на коэффициентах, а не на названиях LLM; порог относительного расстояния {100*t["shape_relative_distance"]:g}%. Почти оптимальная конечная ошибка (Rₙ/Rₙ* ≤ {1+t["terminal_relative_gap"]:g}) у {s["near_terminal_optimum"]} гипотез; из них {s["near_terminal_but_J_gt_twice_sorted"]} имеют J более чем вдвое выше отсортированных шагов Чебышёва. Усиление ошибки хотя бы на одном префиксе Rₖ>1: {s["prefix_amplification"]}; на последнем префиксе: {s["terminal_amplification"]}.')
    near = v[v.within_sorted_band.eq(True)]
    ascending = int(near.family.eq('near_chebyshev_ascending').sum())
    d.paragraph(f'Уровня отсортированных шагов Чебышёва или лучше (допуск {100*t["sorted_relative_band"]:g}%) достигли {len(near)} гипотез; из них {ascending} близки к возрастающей последовательности Чебышёва. Это численная классификация, не утверждение о точном совпадении.')
    d.figure(figs['04_schedule_families'])
    d.paragraph(f'Сохранено {s["annotation_count"]} выбранных экспертных аннотаций к {s["annotated_candidates"]} гипотезам. Они не являются исчерпывающей разметкой ошибок.')
    for assessment in ('clear_error','unsupported_claim','correct_observation'):
        group=data.reviews[data.reviews.assessment == assessment].sort_values(['candidate_id','category'])
        if len(group):
            x=group.iloc[0]
            d.paragraph(f'{assessment} · {x.candidate_id} · J={number(x.J)}. Цитата: «{x.excerpt}». Комментарий: {x.comment_ru}')
    d.heading('5.4. Вычислительные затраты и структура поиска',3)
    total = number(s['total_tokens']) if s['total_tokens'] is not None else f'не менее {s["known_total_tokens"]} (точный итог неизвестен)'
    d.paragraph(f'Физических запросов с известным учётом: {s["known_api_attempts"]}; токены: {total}. Записей с неизвестным точным расходом токенов: {s["unknown_token_records"]}. Время ожидания rate limits учитывается отдельно от остального времени API-клиента; это не полное wall-clock время эксперимента.')
    for key in ('06_token_cost','07_runtime'):
        d.figure(figs[key])
    for key in sorted(figs):
        if key.startswith('08_trees_case_'): d.figure(figs[key])
    d.heading('6. Обсуждение и ограничения')
    d.paragraph('Пилот показывает, что программная проверка позволяет обнаруживать плохие численные решения, сохранять лучший результат и анализировать траектории поиска. Само улучшение относительно родителя не гарантирует улучшения глобального результата. Различия между стратегиями требуют повторных запусков с контролем бюджета. Численная проверка не подтверждает истинность всех текстовых рассуждений.')
    for item in s['limitations']: d.paragraph(item)
    d.heading('7. Заключение и дальнейшая работа')
    d.paragraph('Реализован воспроизводимый прототип автоматизации узкой задачи оптимизации: генерация гипотез, вычислительный эксперимент, независимая проверка, память, выбор направления и отчёт. Полученные данные позволяют оценивать полезность поиска и выявлять характерные ошибки LLM, но не устанавливают превосходство ветвящегося подхода и не демонстрируют открытие нового глобально оптимального метода. Следующие шаги: больше повторов и задач, полноценный tool-equipped baseline, выравнивание вычислительных бюджетов, формальная проверка доказательств и изучение replay.')
    d.heading('Источники')
    d.link('Kim, Ryu, Das Gupta (2026). A Domain-Specific Harness for End-to-End Automation of Optimization Research. arXiv:2608.07407v1.', 'https://arxiv.org/abs/2608.07407v1')
    d.link('Zheng et al. (2026). Dream-RSI: Recursive Self-Improvement through Evolving Worlds. arXiv:2609.14858v2.', 'https://arxiv.org/abs/2609.14858v2')
    d.heading('Приложение. Исходные материалы')
    for item in manifest['tables']:
        d.link(item['id']+' — CSV',item['csv']); d.paragraph(item['caption'])
    d.link('Машиночитаемые факты и параметры','report_data.json')
    d.link('Контрольные суммы и происхождение материалов','manifest.json')
    return d


def records(frame):
    """Preserve numeric precision and serialize missing values as JSON null."""
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient='records')


def generate_report(benchmark, analytical, analysis, visualization, output, *, notes=None):
    """Build a portable report bundle atomically; never overwrite existing results."""
    benchmark, analytical, analysis, visualization, output = map(lambda x: Path(x).resolve(),(benchmark,analytical,analysis,visualization,output))
    for root in (benchmark,analytical,analysis,visualization):
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError('Report output must be separate from source directories')
    if output.exists(): raise FileExistsError(output)
    notes=Path(notes) if notes is not None else Path(__file__).resolve().parents[1]/'docs'/'analytical_notes.md'
    data, config, audit, manifest = load_inputs(benchmark,analytical,analysis,visualization)
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.report-',dir=output.parent))
    try:
        for name in manifest['output_sha256']:
            dest=temp/name; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(safe_file(visualization,name),dest)
        shutil.copyfile(notes,temp/'analytical_notes.md')
        make_report(data,config,audit,manifest).save(temp)
        facts={'summary':data.summary,'analytical_summary':audit,'configuration':{k:v for k,v in config.items() if k != 'plan'},'strategy_metrics':records(data.strategies),'numerical_baselines':records(data.baselines)}
        write_json(temp/'report_data.json',facts)
        output_hashes={p.relative_to(temp).as_posix():digest(p) for p in sorted(temp.rglob('*')) if p.is_file()}
        write_json(temp/'manifest.json',{'format_version':1,'generator':'deterministic_offline','input_sha256':{'benchmark_config.json':digest(benchmark/'benchmark_config.json'),'analytical_summary.json':digest(analytical/'summary.json'),**{f'analytical/{name}':digest(analytical/name) for name in ('symbolic_checks.json','chebyshev_checks.csv','permutation_counterexample.json','chebyshev_permutation_search.json','benchmark_formula_audit.csv')},'analysis_source_sha256.json':digest(analysis/'source_sha256.json'),'visualization_manifest.json':digest(visualization/'manifest.json'),'analytical_notes.md':digest(notes)},'verified_data_sources':{k:v for k,v in read_json(analysis/'source_sha256.json').items() if k.startswith(('benchmark/','analytical/'))},'recorded_analysis_provenance':read_json(analysis/'source_sha256.json'),'analysis_sha256':manifest['analysis_sha256'],'output_sha256':output_hashes,'limitations':data.summary['limitations']})
        if output.exists(): raise FileExistsError(output)
        temp.rename(output)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    return {'output':str(output),'reports':2,'figures':len(manifest['figures']),'tables':len(manifest['tables']),'runs':data.summary['started_runs'],'verified':data.summary['verified'],'complete_runs':data.summary['complete_runs'],'api_calls':0}
