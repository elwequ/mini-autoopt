"""Offline analysis of the anytime benchmark. Journals are authoritative.

No network access, no model calls. All quality comparisons use verified J.
Numerical shape labels are operational definitions, not proof judgments.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean

from src.analytical import reference_prefixes
from src.memory import ResearchMemory
from src.schemas import ResearchProblem


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f"Duplicate key: {k}")
        result[k] = row
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=0.0)


def positive(x):
    v = float(x)
    require(math.isfinite(v) and v > 0, f"Expected positive finite value, got {x}")
    return v


def nonnegative(x):
    v = float(x)
    require(math.isfinite(v) and v >= 0, f"Expected nonnegative finite value, got {x}")
    return v


def chebyshev_steps(mu, L, N):
    """Fixed-horizon Chebyshev roots, ascending step order."""
    return [2 / (L + mu + (L - mu) * math.cos((2*k+1)*math.pi/(2*N)))
            for k in range(N)]


def relative_distance(a, b):
    require(len(a) == len(b) and len(a) > 0, "Incompatible step vectors")
    return max(abs(x/y-1) for x, y in zip(a, b))


def describe_steps(steps, mu, L, *, shape_tol=0.005):
    """Match the actual coefficients, not the title or reasoning.

    0.5% max componentwise relative deviation is a configurable recognition
    threshold. A near match is not exact membership in the Chebyshev family.
    """
    steps = [positive(h) for h in steps]
    N = len(steps)
    require(N > 0 and 0 < mu < L, "Invalid problem")
    require(all(1/L <= h <= 1/mu for h in steps), "Inadmissible steps")
    ref = chebyshev_steps(mu, L, N)
    asc = relative_distance(steps, ref)
    desc = relative_distance(steps, ref[::-1])
    perm = relative_distance(sorted(steps), ref)
    const = relative_distance(steps, [2/(L+mu)]*N)
    if const <= shape_tol:
        family = "near_optimal_constant"
    elif asc <= shape_tol:
        family = "near_chebyshev_ascending"
    elif desc <= shape_tol:
        family = "near_chebyshev_descending"
    elif perm <= shape_tol:
        family = "near_chebyshev_permutation"
    else:
        family = "other"
    if all(h == steps[0] for h in steps):
        order = "constant"
    elif all(a <= b for a,b in zip(steps, steps[1:])):
        order = "ascending"
    elif all(a >= b for a,b in zip(steps, steps[1:])):
        order = "descending"
    else:
        order = "nonmonotone"
    factors = [max(abs(1-mu*h), abs(1-L*h)) for h in steps]
    return dict(family=family, order=order, distance_cheb_ascending=asc,
                distance_cheb_descending=desc, distance_cheb_multiset=perm,
                distance_optimal_constant=const, first_step=steps[0],
                first_step_amplifies=factors[0]>1+1e-12,
                expanding_step_count=sum(f>1+1e-12 for f in factors),
                max_single_step_factor=max(factors))


def improvement(new, old, tol=0.001):
    """Relative improvement; ties within tol are not substantive progress."""
    if new is None or old is None:
        return None, "not_applicable"
    relative = (old-new)/old
    return relative, ("improved" if relative > tol else
                      "worsened" if relative < -tol else "similar")


def usage(records, field):
    """Known subtotal is a lower bound when any request usage is missing."""
    vals = [r.api_metadata.get(field) for r in records]
    known = sum(nonnegative(v if v is not None else
                           r.api_metadata.get(f"known_{field}", 0) or 0)
                for r,v in zip(records, vals))
    missing = sum(v is None for v in vals)
    return dict(total=None if missing else int(known), known=int(known), missing=missing)


def validate_audit(analytical, expected):
    """Require matching audited candidate IDs and metrics, not just a pass count."""
    rows = index(read_csv(analytical/'benchmark_formula_audit.csv'),
                 lambda r:(r['source'], r['id']))
    require(set(rows)==set(expected), "Analytical audit candidate set differs from benchmark")
    for key, (N, method, J, R) in expected.items():
        row=rows[key]
        require(row['passed']=='True' and int(row['N'])==N and row['method']==method
                and close(row['stored_J'],J) and close(row['stored_R_N'],R)
                and math.isclose(positive(row['reference_J']),J,rel_tol=1e-8)
                and math.isclose(positive(row['reference_R_N']),R,rel_tol=1e-8)
                and nonnegative(row['max_relative_difference']) <= 1e-8,
                f"Invalid or stale analytical audit: {key}")
    return max((float(r['max_relative_difference']) for r in rows.values()), default=None)


def load_reviews(path, hypotheses):
    """Attach hand-reviewed excerpts; never silently apply labels to changed text."""
    if path is None:
        return []
    rows = read_json(path)
    lookup = {r['candidate_id']:r for r in hypotheses if r['status']=='verified'}
    seen=set()
    for row in rows:
        key=(row['candidate_id'],row['category'])
        require(key not in seen, f"Duplicate review: {key}")
        seen.add(key)
        r=lookup.get(row['candidate_id'])
        require(r is not None and row['excerpt'] and row['excerpt'] in r['reasoning'],
                f"Review is not grounded in saved reasoning: {key}")
        require(row['assessment'] in ('clear_error','unsupported_claim','correct_observation'),
                f"Unknown review assessment: {key}")
    return [dict(row, strategy=lookup[row['candidate_id']]['strategy'],
                 N=lookup[row['candidate_id']]['N'], J=lookup[row['candidate_id']]['J'])
            for row in rows]


def analyze(benchmark, analytical, *, reviews=None, improvement_tol=0.001,
            shape_tol=0.005, final_tol=0.05, sorted_band=0.01):
    """Return tidy tables and summary. No source files are modified.

    Complete-only and all-started aggregates are both returned, never pooled
    across distinct problems. Failed attempts are not assigned an objective.
    """
    benchmark, analytical = Path(benchmark), Path(analytical)
    for x in (improvement_tol,shape_tol,final_tol,sorted_band):
        require(math.isfinite(x) and 0<=x<1, "Invalid tolerance")
    config=read_json(benchmark/'benchmark_config.json')
    plan=index(config['plan'], lambda j:j['job_id'])
    csv_runs=index(read_csv(benchmark/'runs.csv'), lambda r:r['job_id'])
    csv_attempts=index(read_csv(benchmark/'attempts.csv'), lambda r:(r['job_id'],int(r['attempt_id'])))
    require(set(csv_runs)<=set(plan), "Run outside configured plan")
    numeric=[]; numerical_prefixes=[]; expected={}; by_case=defaultdict(list)
    cases={i:ResearchProblem.model_validate(p) for i,p in enumerate(config['cases'],1)}
    require(all(p.objective=='anytime_score' for p in cases.values()),"Analysis expects anytime_score benchmark")
    for row in read_csv(benchmark/'numerical_baselines.csv'):
        case=int(row['case_id']); p=cases[case]; method=row['method']
        require(float(row['mu'])==p.mu and float(row['L'])==p.L and int(row['N'])==p.N,"Baseline problem mismatch")
        key=('numerical',f'case_{case}:{method}')
        require(key not in expected, f"Duplicate baseline: {key}")
        J,R=positive(row['J']),positive(row['R_N'])
        steps=json.loads(row['steps'])
        require(len(steps)==p.N,"Baseline horizon mismatch")
        features=describe_steps(steps,p.mu,p.L,shape_tol=shape_tol)
        item=dict(case_id=case,mu=p.mu,L=p.L,N=p.N,method=method,J=J,R_N=R,steps=steps,
                  n_evaluations=int(row['n_evaluations']),n_prefix_evaluations=int(row['n_prefix_evaluations']),
                  search_runtime=nonnegative(row['search_runtime']),verification_runtime=nonnegative(row['verification_runtime']),
                  **features)
        ref=reference_prefixes(steps,p.mu,p.L)
        require(close(ref['anytime_score'],J) and close(ref['final_error'],R),
                f'Numerical baseline metrics mismatch: {key}')
        for k,(step,Rk,Rstar,q) in enumerate(zip(steps,ref['prefix_errors'],ref['optimal_errors'],ref['error_ratios']),1):
            numerical_prefixes.append(dict(case_id=case,mu=p.mu,L=p.L,N=p.N,method=method,k=k,
                                           step=step,R_k=Rk,R_star=Rstar,ratio=q))
        numeric.append(item); by_case[case].append(item)
        expected[key]=(p.N,method,J,R)
    baselines={}
    for case,p in cases.items():
        rows=by_case[case]
        sorted_row=next((r for r in rows if r['method']=='Chebyshev sorted'),None)
        require(sorted_row is not None, f"No sorted baseline for case {case}")
        baselines[case]=(sorted_row['J'],min(r['J'] for r in rows))
    runs=[]; hypotheses=[]; prefixes=[]; checked=set(); source_files=[benchmark/'benchmark_config.json',benchmark/'runs.csv',benchmark/'attempts.csv',benchmark/'numerical_baselines.csv',analytical/'benchmark_formula_audit.csv']
    for jid,job in plan.items():
        paths=sorted((benchmark/'runs'/jid).glob('*/run_config.json'))
        require(len(paths)<=1,f"Multiple sessions for {jid}")
        if not paths:
            require(jid not in csv_runs,f"Missing journal for {jid}")
            continue
        require(jid in csv_runs,f"Missing runs.csv entry for {jid}")
        row=csv_runs[jid]; session=paths[0].parent
        require(row['run_path']==str(session.relative_to(benchmark)),f"Run path mismatch: {jid}")
        case=int(job['case_id']); p=cases[case]; sorted_J,num_best=baselines[case]
        require(p==ResearchProblem.model_validate(job['problem']),f"Plan case mismatch: {jid}")
        require(row['strategy']==job['strategy'] and int(row['case_id'])==case and int(row['repeat'])==job['repeat'],f"Run identity mismatch: {jid}")
        base=dict(job_id=jid,case_id=case,repeat=job['repeat'],strategy=job['strategy'],mu=p.mu,L=p.L,N=p.N)
        journal=session/'history.jsonl'; summary_path=session/'summary.json'
        require(journal.exists() or int(row['attempts'])==0,f"Missing history: {jid}")
        records=ResearchMemory(journal,p).records
        summary=read_json(summary_path) if summary_path.exists() else {}
        source_files.extend(x for x in (paths[0],journal,summary_path) if x.exists())
        budget=int(config['attempts']); stop=summary.get('stop_reason','missing_summary')
        complete=len(records)==budget and stop=='attempt_budget_reached'
        require(len(records)<=budget and int(row['attempts'])==len(records) and (row['complete']=='True')==complete,f"Run completion mismatch: {jid}")
        verified={r.attempt_id:r for r in records if r.status=='verified'}
        counts=Counter(r.status for r in records)
        require(all(int(row[s])==counts[s] for s in ('verified','failed','rejected')),f"Status counts mismatch: {jid}")
        best=min(verified.values(),key=lambda r:r.verification.anytime_score,default=None)
        best_J=best.verification.anytime_score if best else None
        require((best is None and not row['best_objective']) or (best is not None and close(row['best_objective'],best_J) and int(row['best_attempt_id'])==best.attempt_id),f"Best objective mismatch: {jid}")
        first=verified.get(1); first_J=first.verification.anytime_score if first else None
        first_gain,first_outcome=improvement(best_J,first_J,improvement_tol)
        u=usage(records,'total_tokens'); calls=usage(records,'api_attempts')
        require(int(row['known_total_tokens'])==u['known'] and int(row['known_api_attempts'])==calls['known'],f"Cost mismatch: {jid}")
        require((None if not row['total_tokens'] else int(row['total_tokens']))==u['total'],f"Token total mismatch: {jid}")
        run=dict(base,run_id=session.name,run_path=row['run_path'],complete=complete,
                 full_verified_budget=counts['verified']==budget,stop_reason=stop,budget=budget,
                 attempts=len(records),verified=counts['verified'],failed=counts['failed'],rejected=counts['rejected'],
                 first_J=first_J,best_J=best_J,best_attempt_id=best.attempt_id if best else None,
                 best_steps=best.hypothesis.steps if best else None,best_R_N=best.verification.final_error if best else None,
                 relative_improvement=first_gain,first_to_best=first_outcome,
                 sorted_J=sorted_J,numerical_best_J=num_best,
                 best_over_sorted=best_J/sorted_J if best else None,best_over_numerical=best_J/num_best if best else None,
                 api_attempts=calls['total'],known_api_attempts=calls['known'],unknown_api_records=calls['missing'],
                 total_tokens=u['total'],known_total_tokens=u['known'],unknown_token_records=u['missing'],
                 rate_limit_wait_seconds=sum(nonnegative(r.api_metadata.get('rate_limit_wait_seconds') or 0) for r in records),
                 api_runtime_seconds=sum(nonnegative(r.api_metadata.get('runtime') or 0) for r in records))
        incumbent=None; cumulative_tokens=0; unknown_tokens=0; cumulative_calls=0
        for record in records:
            aid=record.attempt_id; key=(jid,aid); checked.add(key)
            a=csv_attempts[key]; v=record.verification; h=record.hypothesis
            require(a['status']==record.status and a['strategy']==job['strategy'] and (int(a['parent_id']) if a['parent_id'] else None)==record.parent_id,f"Attempt identity mismatch: {key}")
            value=v.anytime_score if record.status=='verified' else None
            require((value is None and not a['verified_objective']) or (value is not None and close(a['verified_objective'],value)),f"Attempt objective mismatch: {key}")
            parent=verified.get(record.parent_id)
            parent_J=parent.verification.anytime_score if parent else None
            gain_parent,outcome_parent=improvement(value,parent_J,improvement_tol)
            gain_best,outcome_best=improvement(value,incumbent,improvement_tol)
            old_best=incumbent
            if value is not None:
                incumbent=value if incumbent is None else min(incumbent,value)
            attempt_usage=usage([record],'total_tokens'); attempt_calls=usage([record],'api_attempts')
            cumulative_tokens+=attempt_usage['known']; unknown_tokens+=attempt_usage['missing']; cumulative_calls+=attempt_calls['known']
            mode=(record.feedback or '').split('\n',1)[0]
            mode=mode.removeprefix('Search mode: ') if mode.startswith('Search mode: ') else ('root' if record.parent_id is None else 'refine')
            item=dict(base,candidate_id=f'{jid}:{aid}',attempt_id=aid,parent_id=record.parent_id,mode=mode,
                      status=record.status,complete_run=complete,full_verified_budget=run['full_verified_budget'],
                      title=h.title if h else None,reasoning=h.reasoning if h else None,steps=h.steps if h else None,
                      J=value,R_N=v.final_error if value is not None else None,worst_iteration=v.worst_iteration if value is not None else None,
                      parent_J=parent_J,previous_best_J=old_best,best_so_far=incumbent,
                      relative_parent_improvement=gain_parent,parent_outcome=outcome_parent,
                      relative_incumbent_improvement=gain_best,incumbent_outcome=outcome_best,
                      exact_incumbent_improvement=(value<old_best if value is not None and old_best is not None else None),
                      J_over_sorted=value/sorted_J if value is not None else None,J_over_numerical_best=value/num_best if value is not None else None,
                      terminal_ratio=None,near_terminal_optimum=None,within_sorted_band=None,
                      max_prefix_error=None,prefix_amplification=None,terminal_amplification=None,
                      api_attempts=attempt_calls['total'],known_api_attempts=attempt_calls['known'],
                      total_tokens=attempt_usage['total'],known_total_tokens=attempt_usage['known'],
                      cumulative_known_tokens=cumulative_tokens,cumulative_unknown_token_records=unknown_tokens,
                      cumulative_known_api_attempts=cumulative_calls,
                      api_runtime_seconds=record.api_metadata.get('runtime'),
                      rate_limit_wait_seconds=record.api_metadata.get('rate_limit_wait_seconds'),
                      error_stage=record.error_stage,http_status=record.api_metadata.get('status_code'))
            # Fixed columns even for a failed first attempt.
            shape_keys=('family','order','distance_cheb_ascending','distance_cheb_descending','distance_cheb_multiset','distance_optimal_constant','first_step','first_step_amplifies','expanding_step_count','max_single_step_factor')
            item.update(dict.fromkeys(shape_keys))
            if value is not None:
                require(h is not None and h.steps==json.loads(a['steps']) and a['reasoning']==h.reasoning,f"Candidate mismatch: {key}")
                require(len(v.prefix_errors)==len(v.optimal_errors)==len(v.error_ratios)==p.N,f"Prefix length mismatch: {key}")
                require(all(close(r/positive(s),q) for r,s,q in zip(v.prefix_errors,v.optimal_errors,v.error_ratios)) and close(max(v.error_ratios),value) and close(v.prefix_errors[-1],v.final_error),f"Inconsistent verification: {key}")
                require(close(a['final_error'],v.final_error),f"Terminal value mismatch: {key}")
                expected['llm',item['candidate_id']]=(p.N,job['strategy'],value,v.final_error)
                item.update(describe_steps(h.steps,p.mu,p.L,shape_tol=shape_tol))
                item.update(terminal_ratio=v.error_ratios[-1],near_terminal_optimum=v.error_ratios[-1]<=1+final_tol,
                            within_sorted_band=value<=sorted_J*(1+sorted_band),max_prefix_error=max(v.prefix_errors),
                            prefix_amplification=max(v.prefix_errors)>1+1e-12,terminal_amplification=v.final_error>1+1e-12)
                for k,(step,R,Rstar,q) in enumerate(zip(h.steps,v.prefix_errors,v.optimal_errors,v.error_ratios),1):
                    prefixes.append(dict(base,candidate_id=item['candidate_id'],attempt_id=aid,k=k,step=step,R_k=R,R_star=Rstar,ratio=q))
            hypotheses.append(item)
        runs.append(run)
    require(checked==set(csv_attempts),"Extra/missing attempts in exported CSV")
    audit_max=validate_audit(analytical,expected)
    annotations=load_reviews(reviews,hypotheses)
    if reviews is not None:
        source_files.append(Path(reviews))
    annotated=defaultdict(list)
    for r in annotations:
        annotated[r['candidate_id']].append(r['category'])
    for h in hypotheses:
        h['review_tags']=annotated.get(h['candidate_id'],[])
    strategy_rows=aggregate_strategies(plan,runs,hypotheses)
    family_rows=aggregate_families(hypotheses)
    verified_rows=[h for h in hypotheses if h['status']=='verified']
    summary=dict(planned_runs=len(plan),started_runs=len(runs),complete_runs=sum(r['complete'] for r in runs),
                 full_verified_budget_runs=sum(r['full_verified_budget'] for r in runs),planned_attempts=len(plan)*int(config['attempts']),
                 attempts=len(hypotheses),verified=len(verified_rows),failed=sum(h['status']=='failed' for h in hypotheses),rejected=sum(h['status']=='rejected' for h in hypotheses),
                 known_total_tokens=sum(r['known_total_tokens'] for r in runs),total_tokens=None if any(r['unknown_token_records'] for r in runs) else sum(r['known_total_tokens'] for r in runs),
                 known_api_attempts=sum(r['known_api_attempts'] for r in runs),unknown_token_records=sum(r['unknown_token_records'] for r in runs),
                 max_audit_relative_difference=audit_max,annotated_candidates=len(annotated),annotation_count=len(annotations),
                 near_terminal_optimum=sum(h['near_terminal_optimum'] for h in verified_rows),
                 near_terminal_but_J_gt_twice_sorted=sum(h['near_terminal_optimum'] and h['J_over_sorted']>2 for h in verified_rows),
                 prefix_amplification=sum(h['prefix_amplification'] for h in verified_rows),
                 terminal_amplification=sum(h['terminal_amplification'] for h in verified_rows),
                 family_counts=dict(Counter(h['family'] for h in verified_rows)),
                 parent_comparisons=sum(h['parent_outcome']!='not_applicable' for h in verified_rows),
                 parent_improved=sum(h['parent_outcome']=='improved' for h in verified_rows),
                 incumbent_comparisons=sum(h['incumbent_outcome']!='not_applicable' for h in verified_rows),
                 incumbent_improved=sum(h['incumbent_outcome']=='improved' for h in verified_rows),
                 runs_improved=sum(r['first_to_best']=='improved' for r in runs),
                 thresholds=dict(relative_improvement=improvement_tol,shape_relative_distance=shape_tol,terminal_relative_gap=final_tol,sorted_relative_band=sorted_band),
                 limitations=['Descriptive pilot, not statistical evidence of superiority.', 'Complete runs use the configured logical budget; full_verified_budget is stricter.', 'Unknown token usage is a lower bound, not an exact total.', 'Shape labels are numerical heuristics; selected human-reviewed excerpts are not exhaustive error detection.', 'Numerical baselines have different computational budgets; no equal-cost claim.', 'No tool-equipped general-purpose LLM agent was evaluated.'])
    fingerprints = {}
    for path in source_files:
        resolved = path.resolve()
        for label, root in (('benchmark', benchmark.resolve()), ('analytical', analytical.resolve())):
            if root in resolved.parents:
                key = f'{label}/{resolved.relative_to(root).as_posix()}'
                break
        else:
            key = f'reviews/{path.name}'
        fingerprints[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprints['code/src/analysis.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(summary=summary,run_metrics=runs,hypothesis_metrics=hypotheses,prefix_profiles=prefixes,
                strategy_metrics=strategy_rows,family_metrics=family_rows,numerical_baselines=numeric,
                reasoning_reviews=annotations,numerical_prefix_profiles=numerical_prefixes,source_sha256=fingerprints)


def aggregate_strategies(plan,runs,hypotheses):
    """One group per case and strategy; three explicit inclusion policies."""
    rows=[]
    for case,strategy in sorted({(int(j['case_id']),j['strategy']) for j in plan.values()}):
        planned=sum(j['case_id']==case and j['strategy']==strategy for j in plan.values())
        all_runs=[r for r in runs if r['case_id']==case and r['strategy']==strategy]
        for cohort in ('all_started','complete','full_verified_budget'):
            group=[r for r in all_runs if cohort=='all_started' or r[cohort]]
            ids={r['job_id'] for r in group}
            attempts=[h for h in hypotheses if h['job_id'] in ids]
            values=[r['best_J'] for r in group if r['best_J'] is not None]
            parents=[h for h in attempts if h['parent_outcome']!='not_applicable']
            later=[h for h in attempts if h['incumbent_outcome']!='not_applicable']
            first=[r for r in group if r['first_to_best']!='not_applicable']
            rows.append(dict(case_id=case,strategy=strategy,cohort=cohort,planned_runs=planned,runs=len(group),
                runs_with_best=len(values),best_J=min(values,default=None),median_best_J=median(values) if values else None,
                mean_best_J=mean(values) if values else None,worst_best_J=max(values,default=None),
                attempts=len(attempts),verified=sum(h['status']=='verified' for h in attempts),
                parent_comparisons=len(parents),parent_improved=sum(h['parent_outcome']=='improved' for h in parents),
                incumbent_comparisons=len(later),incumbent_improved=sum(h['incumbent_outcome']=='improved' for h in later),
                runs_with_first=len(first),runs_improved=sum(r['first_to_best']=='improved' for r in first),
                known_total_tokens=sum(r['known_total_tokens'] for r in group),
                total_tokens=None if not group or any(r['unknown_token_records'] for r in group) else sum(r['known_total_tokens'] for r in group),
                unknown_token_records=sum(r['unknown_token_records'] for r in group),
                known_api_attempts=sum(r['known_api_attempts'] for r in group),
                rate_limit_wait_seconds=sum(r['rate_limit_wait_seconds'] for r in group),
                api_runtime_seconds=sum(r['api_runtime_seconds'] for r in group)))
    return rows


def aggregate_families(hypotheses):
    groups=defaultdict(list)
    for h in hypotheses:
        if h['status']=='verified':
            groups[h['case_id'],h['family']].append(h)
    return [dict(case_id=case,N=group[0]['N'],family=family,count=len(group),
                 median_J=median(h['J'] for h in group),min_J=min(h['J'] for h in group),
                 max_J=max(h['J'] for h in group),near_terminal_optimum=sum(h['near_terminal_optimum'] for h in group),
                 prefix_amplification=sum(h['prefix_amplification'] for h in group),terminal_amplification=sum(h['terminal_amplification'] for h in group),
                 within_sorted_band=sum(h['within_sorted_band'] for h in group))
            for (case,family),group in sorted(groups.items())]
