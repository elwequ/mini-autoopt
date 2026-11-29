"""Analyze stored results without contacting Groq or changing source data."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile
from collections import Counter

from src.analysis import analyze

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path, rows, empty_fields=()):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or list(empty_fields)
    with path.open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False)
                             if isinstance(v,(list,dict)) else v for k,v in row.items()})


def format_number(value):
    return '—' if value is None else f'{value:.6g}'


def findings(data):
    """Deterministic descriptive report. No LLM-generated conclusions."""
    s=data['summary']; attempts=data['hypothesis_metrics']; runs=data['run_metrics']
    valid=[h for h in attempts if h['status']=='verified']
    parent=[h for h in valid if h['parent_outcome']!='not_applicable']
    later=[h for h in valid if h['incumbent_outcome']!='not_applicable']
    lines=['# Benchmark analysis', '',
           f"Started runs: {s['started_runs']}/{s['planned_runs']}; completed: {s['complete_runs']}; full verified budget: {s['full_verified_budget_runs']}.",
           f"Verified: {s['verified']}/{s['attempts']} recorded attempts; failed: {s['failed']}; rejected: {s['rejected']}.",
           f"Known token subtotal: {s['known_total_tokens']}; exact total: {s['total_tokens'] if s['total_tokens'] is not None else 'unknown'}; physical calls (known): {s['known_api_attempts']}.", '',
           '## Strategy results (complete runs only)', '',
           '| Case | Strategy | Runs | Best J | Median J | Worst J | Runs improved / comparable |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in data['strategy_metrics']:
        if r['cohort']=='complete':
            lines.append(f"| {r['case_id']} | {r['strategy']} | {r['runs']} | {format_number(r['best_J'])} | {format_number(r['median_best_J'])} | {format_number(r['worst_best_J'])} | {r['runs_improved']}/{r['runs_with_first']} |")
    lines.extend(['','## Candidate-level findings','',
                  f"Parent comparisons: {sum(h['parent_outcome']=='improved' for h in parent)}/{len(parent)} substantive improvements.",
                  f"Incumbent comparisons: {sum(h['incumbent_outcome']=='improved' for h in later)}/{len(later)} substantive improvements.",
                  f"Run-level first-to-best: {sum(r['first_to_best']=='improved' for r in runs)}/{sum(r['first_to_best']!='not_applicable' for r in runs)} substantive improvements (all started).",
                  f"Near terminal optimum: {sum(h['near_terminal_optimum'] for h in valid)}/{len(valid)}; prefix amplification (R_k>1): {sum(h['prefix_amplification'] for h in valid)}/{len(valid)}.",
                  f"Terminal amplification (R_N>1): {sum(h['terminal_amplification'] for h in valid)}/{len(valid)}.",
                  '', 'Numerical schedule families:'])
    lines.extend(f'- {family}: {count}' for family,count in sorted(Counter(h['family'] for h in valid).items()))
    lines.extend(['','## Reasoning review','', f"{s['annotation_count']} selected annotations on {s['annotated_candidates']} candidates. Unannotated candidates are not certified correct.", '', '## Limitations',''])
    lines.extend(f'- {x}' for x in s['limitations'])
    return '\n'.join(lines)+'\n'


def run(benchmark, analytical, output, *, reviews=None, **options):
    """Export into a new directory only. A failed analysis leaves no partial output."""
    benchmark,analytical,output=map(lambda p:Path(p).resolve(),(benchmark,analytical,output))
    if output.exists():
        raise ValueError(f'Output already exists: {output}. Choose a new directory.')
    if any(output==p or p in output.parents or output in p.parents for p in (benchmark,analytical)):
        raise ValueError('Output must be separate from input directories')
    data=analyze(benchmark,analytical,reviews=reviews,**options)
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.analysis-',dir=output.parent))
    try:
        for name,value in data.items():
            if isinstance(value,list):
                write_csv(temporary/f'{name}.csv',value,
                          empty_fields=('candidate_id','category','assessment','excerpt','comment_ru') if name=='reasoning_reviews' else ('candidate_id',))
            else:
                (temporary/f'{name}.json').write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (temporary/'findings.md').write_text(findings(data),encoding='utf-8')
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True)
        raise
    print(json.dumps(data['summary'],ensure_ascii=False,indent=2))
    return data


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,default=Path('results/benchmark/main'))
    parser.add_argument('--analytical',type=Path,default=Path('results/analytical'))
    parser.add_argument('--output',type=Path,default=Path('results/analysis'))
    parser.add_argument('--reviews',type=Path,help='Optional manual annotations JSON for this exact benchmark')
    parser.add_argument('--improvement-tol',type=float,default=0.001)
    parser.add_argument('--shape-tol',type=float,default=0.005)
    parser.add_argument('--final-tol',type=float,default=0.05)
    parser.add_argument('--sorted-band',type=float,default=0.01)
    args=parser.parse_args(argv)
    run(args.benchmark,args.analytical,args.output,reviews=args.reviews,
        improvement_tol=args.improvement_tol,shape_tol=args.shape_tol,
        final_tol=args.final_tol,sorted_band=args.sorted_band)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
