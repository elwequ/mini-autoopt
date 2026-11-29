"""Offline analytical checks and benchmark re-evaluation; no LLM/API calls."""
import argparse
import csv
import json
from pathlib import Path
import math

from src.analytical import (symbolic_checks, reference_prefixes,
                            exact_chebyshev_optimum, chebyshev_permutation_search)
from src.optimizer import QuadraticFunctionOptimizer
from src.evaluator import QuadraticFunctionEvaluator
from src.verifier import QuadraticFunctionVerifier


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path.name}')
    with path.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rel_diff(actual, expected):
    if not (math.isfinite(actual) and math.isfinite(expected) and expected > 0):
        raise ValueError('Invalid error or denominator')
    return abs(actual-expected)/expected


def audit_benchmark(benchmark, rtol=1e-8):
    """Re-evaluate saved verified hypotheses and numerical baseline steps.

    Reads saved tables; never modifies raw benchmark data. All prefix errors
    of the LLM hypotheses and both baseline aggregate metrics are checked.
    """
    rows=[]
    with (benchmark/'attempts.csv').open(encoding='utf-8',newline='') as f:
        for a in csv.DictReader(f):
            if a['status']!='verified':
                continue
            ref=reference_prefixes(json.loads(a['steps']),float(a['mu']),float(a['L']))
            stored=json.loads(a['prefix_errors'])
            if len(stored)!=len(ref['prefix_errors']) or len(stored)!=int(a['N']):
                raise ValueError('Prefix count mismatch')
            discrepancies=[rel_diff(float(x),y) for x,y in zip(stored,ref['prefix_errors'])]
            discrepancies += [rel_diff(float(a['final_error']),ref['final_error']),
                              rel_diff(float(a['anytime_score']),ref['anytime_score'])]
            error=max(discrepancies)
            rows.append(dict(source='llm',id=f"{a['job_id']}:{a['attempt_id']}",
                             N=int(a['N']),method=a['strategy'],stored_J=float(a['anytime_score']),
                             reference_J=ref['anytime_score'],stored_R_N=float(a['final_error']),
                             reference_R_N=ref['final_error'],max_relative_difference=error,passed=error<=rtol))
    with (benchmark/'numerical_baselines.csv').open(encoding='utf-8',newline='') as f:
        for a in csv.DictReader(f):
            ref=reference_prefixes(json.loads(a['steps']),float(a['mu']),float(a['L']))
            error=max(rel_diff(float(a['J']),ref['anytime_score']),rel_diff(float(a['R_N']),ref['final_error']))
            rows.append(dict(source='numerical',id=f"case_{a['case_id']}:{a['method']}",
                             N=int(a['N']),method=a['method'],stored_J=float(a['J']),
                             reference_J=ref['anytime_score'],stored_R_N=float(a['R_N']),
                             reference_R_N=ref['final_error'],max_relative_difference=error,passed=error<=rtol))
    return rows


def run(benchmark, output):
    output.mkdir(parents=True,exist_ok=True)
    checks=symbolic_checks()
    write_json(output/'symbolic_checks.json',checks)
    rows=[]
    for L in (2,10,30):
        for N in (1,2,3,5,10,15):
            opt=QuadraticFunctionOptimizer(mu=1,L=L,N=N)
            h=opt.chebyshev_steps()
            exact=exact_chebyshev_optimum(1,L,N)
            expected=float(exact)
            ev=QuadraticFunctionEvaluator(steps=h,mu=1,L=L,N=N)
            ver=QuadraticFunctionVerifier(steps=h,mu=1,L=L,N=N)
            ref=reference_prefixes(h,1,L)
            formula,grid,verified=ev.optimal_error(),ev.worst_case_error(),ver.verified_worst_case_error()
            error=max(rel_diff(v,expected) for v in (formula,verified,ref['final_error']))
            # Grid is approximate; report its error separately.
            rows.append(dict(mu=1,L=L,N=N,exact_R_star=str(exact),R_star=expected,
                             evaluator_formula=formula,grid_R_N=grid,verified_R_N=verified,
                             reference_R_N=ref['final_error'],grid_relative_difference=rel_diff(grid,expected),
                             max_relative_difference=error,passed=error<=1e-8))
    write_csv(output/'chebyshev_checks.csv',rows)
    # A two-step counterexample with exact expected quantities (mu=1,L=4).
    a=reference_prefixes([1/3,1/2],1,4)
    b=reference_prefixes([1/2,1/3],1,4)
    example={'mu':1,'L':4,'steps_a':[1/3,1/2],'steps_b':[1/2,1/3],
             'a':a,'b':b,'expected_final_error':'1/3','expected_J_a':'41/27',
             'expected_J_b':'5/3'}
    example['passed']=all(math.isclose(x,y,rel_tol=1e-12) for x,y in
        [(a['final_error'],1/3),(b['final_error'],1/3),(a['anytime_score'],41/27),(b['anytime_score'],5/3)])
    write_json(output/'permutation_counterexample.json',example)
    enum=chebyshev_permutation_search(1,10,5)
    enum['reference_J']=reference_prefixes(enum['steps'],1,10)['anytime_score']
    write_json(output/'chebyshev_permutation_search.json',enum)
    audit=audit_benchmark(benchmark)
    write_csv(output/'benchmark_formula_audit.csv',audit)
    summary={'benchmark':str(benchmark),'symbolic_checks':len(checks),
             'symbolic_passed':sum(c['passed'] for c in checks),
             'chebyshev_checks':len(rows),'chebyshev_passed':sum(c['passed'] for c in rows),
             'benchmark_candidates':len(audit),'benchmark_passed':sum(c['passed'] for c in audit),
             'max_benchmark_relative_difference':max(c['max_relative_difference'] for c in audit),
             'counterexample_passed':example['passed'], 'permutation_search':enum,
             'limitations':'Symbolic identities are not general proof automation; numerical maxima are not interval-certified.'}
    write_json(output/'summary.json',summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    return (summary['symbolic_checks']==summary['symbolic_passed'] and
            summary['chebyshev_checks']==summary['chebyshev_passed'] and
            summary['benchmark_candidates']==summary['benchmark_passed'] and example['passed'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,default=Path('results/benchmark/main'))
    parser.add_argument('--output',type=Path,default=Path('results/analytical'))
    args=parser.parse_args()
    if args.output.resolve()==args.benchmark.resolve():
        parser.error('Output must differ from the raw benchmark directory')
    raise SystemExit(0 if run(args.benchmark,args.output) else 1)


if __name__=='__main__':
    main()
