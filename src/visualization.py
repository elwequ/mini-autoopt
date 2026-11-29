"""Reproducible, offline figures and tables for MiniAutoOPT benchmark analysis.

Input: files produced by experiments.analyze_benchmark (day 28, stage 3).
All scores are independently verified, not grid estimates. No API requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import shutil
import tempfile

import matplotlib
matplotlib.use('Agg')  # CLI / CI, no display required
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

STRATEGIES = ('independent', 'latest', 'sequential', 'branching')
LABELS = dict(zip(STRATEGIES, ('Independent', 'Latest feedback', 'Sequential', 'Branching')))
COLORS = dict(zip(STRATEGIES, ('#68788b', '#c17b23', '#2868ad', '#00877a')))
FAMILIES = ('near_chebyshev_ascending', 'near_chebyshev_descending',
            'near_chebyshev_permutation', 'near_optimal_constant', 'other')
FAMILY_LABELS = dict(zip(FAMILIES, ('Chebyshev ascending', 'Chebyshev descending',
                                    'Other Chebyshev order', 'Optimal constant', 'Other')))
METHODS = ('Constant', 'Chebyshev sorted', 'Chebyshev random', 'Chebyshev greedy', 'SciPy Powell')
BASE_COLORS = {'Constant':'#888888', 'Chebyshev sorted':'#9467bd', 'Chebyshev random':'#c17b23',
               'Chebyshev greedy':'#5588aa', 'SciPy Powell':'#20252a'}
INPUTS = ('run_metrics', 'hypothesis_metrics', 'strategy_metrics', 'family_metrics',
          'prefix_profiles', 'numerical_prefix_profiles', 'numerical_baselines', 'reasoning_reviews')
STYLE = {'font.family':'DejaVu Sans', 'font.size':11, 'axes.titlesize':13,
         'axes.labelsize':11, 'axes.spines.top':False, 'axes.spines.right':False,
         'axes.axisbelow':True, 'grid.alpha':.22, 'figure.facecolor':'white',
         'savefig.facecolor':'white', 'svg.fonttype':'none', 'svg.hashsalt':'mini-autoopt'}

@dataclass
class AnalysisData:
    runs: pd.DataFrame
    attempts: pd.DataFrame
    strategies: pd.DataFrame
    families: pd.DataFrame
    prefixes: pd.DataFrame
    numerical_prefixes: pd.DataFrame
    baselines: pd.DataFrame
    reviews: pd.DataFrame
    summary: dict


def load_analysis(path: str | Path) -> AnalysisData:
    """Read analysis tables, checking key relationships before plotting."""
    path = Path(path)
    frames = [pd.read_csv(path / f'{name}.csv') for name in INPUTS]
    data = AnalysisData(*frames, json.loads((path / 'summary.json').read_text(encoding='utf-8')))
    r, a = data.runs, data.attempts
    if r.empty or a.empty or r.job_id.duplicated().any() or a.candidate_id.duplicated().any():
        raise ValueError('Expected non-empty runs and attempts with unique IDs')
    if not set(r.strategy).issubset(STRATEGIES) or not set(a.job_id).issubset(r.job_id):
        raise ValueError('Unknown strategy or orphan attempt')
    if not set(a.status).issubset({'verified', 'failed', 'rejected'}):
        raise ValueError('Unknown attempt status')
    if len(r) != data.summary['started_runs'] or len(a) != data.summary['attempts']:
        raise ValueError('Counts disagree with summary.json')
    verified = a[a.status == 'verified']
    if len(verified) != data.summary['verified']:
        raise ValueError('Verified count disagrees with summary')
    if (not np.isfinite(verified.J).all() or (verified.J <= 0).any()
            or a.loc[a.status != 'verified', 'J'].notna().any()):
        raise ValueError('Invalid verified / unverified objective values')
    for row in r.itertuples():
        g = a[a.job_id == row.job_id].sort_values('attempt_id')
        if list(g.attempt_id) != list(range(1, row.attempts + 1)):
            raise ValueError(f'Invalid attempt IDs: {row.job_id}')
        if not (g.strategy.eq(row.strategy) & g.case_id.eq(row.case_id)).all():
            raise ValueError(f'Inconsistent run metadata: {row.job_id}')
        best = math.inf
        for x in g.itertuples():
            if pd.notna(x.parent_id) and (int(x.parent_id) != x.parent_id or not 1 <= x.parent_id < x.attempt_id):
                raise ValueError(f'Invalid parent: {x.candidate_id}')
            if x.status == 'verified':
                best = min(best, x.J)
            if math.isfinite(best):
                if not math.isclose(best, x.best_so_far, rel_tol=1e-10):
                    raise ValueError(f'Invalid best-so-far: {x.candidate_id}')
            elif pd.notna(x.best_so_far):
                raise ValueError(f'Unexpected best-so-far: {x.candidate_id}')
        if (math.isfinite(best) and not math.isclose(best, row.best_J, rel_tol=1e-10)) or (not math.isfinite(best) and pd.notna(row.best_J)):
            raise ValueError(f'Invalid run best: {row.job_id}')
    if set(data.prefixes.candidate_id) != set(verified.candidate_id):
        raise ValueError('Prefix profiles do not match verified candidates')
    for x in verified.itertuples():
        p = data.prefixes[data.prefixes.candidate_id == x.candidate_id].sort_values('k')
        _check_profile(p, x.N, x.J, x.candidate_id)
    for x in data.baselines.itertuples():
        p = data.numerical_prefixes[(data.numerical_prefixes.case_id == x.case_id) &
                                   (data.numerical_prefixes.method == x.method)].sort_values('k')
        _check_profile(p, x.N, x.J, x.method)
    return data


def _check_profile(p, N, J, label):
    if (list(p.k) != list(range(1, N+1)) or not np.isfinite(p.ratio).all()
            or (p.ratio <= 0).any() or not math.isclose(p.ratio.max(), J, rel_tol=1e-10)):
        raise ValueError(f'Invalid prefix profile: {label}')


def _cases(d):
    return list(d.runs[['case_id', 'mu', 'L', 'N']].drop_duplicates().sort_values('case_id').itertuples(index=False))


def _case_label(c):
    return f'κ = {c.L/c.mu:g}, N = {c.N}'


def _panels(d, width=5.8, height=4.5):
    cases = _cases(d)
    fig, axes = plt.subplots(1, len(cases), figsize=(width*len(cases), height), squeeze=False,
                             layout='constrained')
    return fig, zip(cases, axes[0])


def _baseline_lines(ax, d, case, names=('Chebyshev sorted','Chebyshev random','SciPy Powell')):
    for x in d.baselines[d.baselines.case_id == case].itertuples():
        if x.method in names:
            ax.axhline(x.J, color=BASE_COLORS[x.method], linestyle='--', lw=1.2, label=x.method, zorder=1)


def plot_run_quality(d):
    """Individual run outcomes; medians exclude incomplete runs."""
    fig, panels = _panels(d, height=5.2)
    for c, ax in panels:
        for i, s in enumerate(STRATEGIES):
            g = d.runs[(d.runs.case_id == c.case_id) & (d.runs.strategy == s)].sort_values('repeat')
            all_count=len(g)
            g = g[g.best_J.notna()]
            for offset, x in zip(np.linspace(-.12,.12,len(g)) if len(g)>1 else [0], g.itertuples()):
                ax.scatter(i+offset, x.best_J, marker='o' if x.complete else 'X', s=60,
                           facecolors=COLORS[s] if x.complete else 'none', edgecolors=COLORS[s], zorder=4)
            valid = g[g.complete]
            if len(valid):
                med = valid.best_J.median()
                ax.hlines(med, i-.24, i+.24, colors=COLORS[s], lw=2.2, zorder=3)
            ax.text(i, .98, f'{len(valid)}/{all_count}', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9)
        _baseline_lines(ax,d,c.case_id)
        ax.set(yscale='log', ylabel='Best verified J (log scale)', title=_case_label(c),
               xticks=range(4), xticklabels=[LABELS[s] for s in STRATEGIES])
        ax.tick_params(axis='x', labelrotation=18)
        ax.grid(axis='y'); ax.margins(y=.16)
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([Line2D([],[],marker='o',color='black',linestyle='none',label='Complete run'),
                        Line2D([],[],marker='X',markerfacecolor='none',color='black',linestyle='none',label='Incomplete run'),
                        Line2D([],[],color='black',lw=2,label='Complete-run median')])
        ax.legend(handles=handles, fontsize=8, loc='upper left', bbox_to_anchor=(0, -.23), ncol=2)
    fig.suptitle('Final quality: every run is shown', fontsize=16)
    return fig


def plot_trajectories(d):
    """No interpolation across runs; failure marks retained incumbent, not a new score."""
    cases = _cases(d)
    fig, axes = plt.subplots(len(cases),4, figsize=(13,3.3*len(cases)), squeeze=False, layout='constrained', sharey='row')
    for row,c in enumerate(cases):
        for col,s in enumerate(STRATEGIES):
            ax=axes[row,col]
            subset=d.runs[(d.runs.case_id==c.case_id)&(d.runs.strategy==s)]
            for x in subset.sort_values('repeat').itertuples():
                g=d.attempts[d.attempts.job_id==x.job_id].sort_values('attempt_id')
                ax.step(g.attempt_id,g.best_so_far,where='post',color=COLORS[s],alpha=1 if x.repeat==1 else .65,
                        linestyle='-' if x.complete else '--',label=f'Run {x.repeat}'+(' (incomplete)' if not x.complete else ''))
                good=g[g.status=='verified']; bad=g[g.status!='verified']
                ax.scatter(good.attempt_id,good.best_so_far,color=COLORS[s],s=22,alpha=.8)
                ax.scatter(bad.attempt_id,bad.best_so_far,marker='x',color='#b52d36',s=50,zorder=5)
            _baseline_lines(ax,d,c.case_id,('Chebyshev sorted','SciPy Powell'))
            ax.set(yscale='log',title=f'{LABELS[s]} · N={c.N}',xlabel='Logical attempt')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis='y')
            if col==0: ax.set_ylabel('Best-so-far J')
            ax.legend(fontsize=7,loc='best')
    fig.suptitle('Research progress: best verified objective so far',fontsize=16)
    return fig


def select_profiles(d):
    """Deterministic exemplars: closest ascending/descending Chebyshev, plus best LLM."""
    chosen=[]
    for c in _cases(d):
        g=d.attempts[(d.attempts.case_id==c.case_id)&(d.attempts.status=='verified')]
        for role, family, metric in [('ascending','near_chebyshev_ascending','distance_cheb_ascending'),
                                     ('descending','near_chebyshev_descending','distance_cheb_descending'),
                                     ('best LLM',None,'J')]:
            pool=g if family is None else g[g.family==family]
            if not pool.empty:
                x=pool.sort_values([metric,'candidate_id']).iloc[0]
                chosen.append({'case_id':c.case_id,'role':role,'candidate_id':x.candidate_id,'J':x.J,
                               'selection_metric':metric,'selection_value':x[metric]})
    return pd.DataFrame(chosen,columns=['case_id','role','candidate_id','J','selection_metric','selection_value'])


def plot_prefix_profiles(d, selection):
    fig, panels=_panels(d,height=5.1)
    styles={'ascending':('#2868ad','o'),'descending':('#b52d36','s'),'best LLM':('#00877a','^')}
    for c,ax in panels:
        for x in selection[selection.case_id==c.case_id].itertuples():
            p=d.prefixes[d.prefixes.candidate_id==x.candidate_id].sort_values('k')
            color,marker=styles[x.role]
            ax.plot(p.k,p.ratio,color=color,marker=marker,lw=1.8,label=f'{x.role} ({x.candidate_id})')
        for method in ('Chebyshev sorted','Chebyshev random','SciPy Powell'):
            p=d.numerical_prefixes[(d.numerical_prefixes.case_id==c.case_id)&(d.numerical_prefixes.method==method)].sort_values('k')
            if not p.empty: ax.plot(p.k,p.ratio,ls='--',color=BASE_COLORS[method],lw=1.4,label=method)
        ax.axhline(1,color='#888888',ls=':',label='Fixed-horizon optimum')
        ax.set(title=_case_label(c),yscale='log',xlabel='GD iteration k',ylabel='Normalized error Rₖ / Rₖ*')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(axis='y');ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,-.17),ncol=2)
    fig.suptitle('Why the order of steps matters',fontsize=16)
    return fig


def plot_families(d):
    fig, axes=plt.subplots(1,2,figsize=(12,5.1),layout='constrained')
    ax=axes[0]; cases=_cases(d); y=np.arange(len(FAMILIES)); width=.8/len(cases)
    for i,c in enumerate(cases):
        g=d.families[d.families.case_id==c.case_id].set_index('family').reindex(FAMILIES)
        count=g['count'].fillna(0)
        bars=ax.barh(y+(i-(len(cases)-1)/2)*width,count,height=width*.92,label=_case_label(c),alpha=.85)
        ax.bar_label(bars,fmt='%.0f',padding=3,fontsize=9)
    ax.set(yticks=y,yticklabels=[FAMILY_LABELS[f] for f in FAMILIES],xlabel='Verified hypotheses',title='Schedule families (counts)')
    ax.invert_yaxis();ax.margins(x=.18);ax.legend(fontsize=9);ax.grid(axis='x')
    ax=axes[1]
    for i,c in enumerate(cases):
        g=d.families[d.families.case_id==c.case_id].set_index('family').reindex(FAMILIES)
        ax.scatter(g.median_J,y+(i-(len(cases)-1)/2)*.24,s=65,label=_case_label(c))
    ax.set(xscale='log',yticks=y,yticklabels=[FAMILY_LABELS[f] for f in FAMILIES],xlabel='Median J (log scale)',title='Quality within each family')
    ax.invert_yaxis();ax.grid(axis='x');ax.legend(fontsize=9)
    fig.suptitle('Schedule families: frequency and quality',fontsize=15)
    return fig


def feedback_table(d):
    g=d.strategies[d.strategies.cohort=='all_started'].groupby('strategy')[['parent_improved','parent_comparisons','incumbent_improved','incumbent_comparisons','runs_improved','runs_with_first']].sum().reindex(STRATEGIES).reset_index()
    return g


def plot_feedback(d):
    g=feedback_table(d)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,kind,title in zip(axes,('parent','incumbent'),('Improves its parent','Improves previous best')):
        for i,x in enumerate(g.itertuples()):
            n=getattr(x,f'{kind}_comparisons');k=getattr(x,f'{kind}_improved')
            if pd.notna(n) and n>0:
                ax.barh(i,100*k/n,color=COLORS[x.strategy],height=.56)
                ax.text(100*k/n+1.5,i,f'{int(k)}/{int(n)}',va='center',fontsize=11)
            else: ax.text(2,i,'N/A',va='center',color='#777777')
        ax.set(xlim=(0,116),yticks=range(4),yticklabels=[LABELS[s] for s in STRATEGIES],xlabel='Substantive improvements (%)',title=title)
        ax.set_xticks([0,25,50,75,100]);ax.invert_yaxis();ax.grid(axis='x')
    threshold=d.summary['thresholds']['relative_improvement']*100
    fig.suptitle(f'Feedback effectiveness · improvement threshold {threshold:g}%\nAll started runs, comparable verified attempts only',fontsize=14)
    return fig


def plot_cost(d):
    fig,panels=_panels(d,height=4.9)
    for c,ax in panels:
        g=d.runs[(d.runs.case_id==c.case_id)&d.runs.best_J.notna()]
        for x in g.itertuples():
            unknown=pd.isna(x.total_tokens)
            ax.scatter(x.known_total_tokens,x.best_J,color=COLORS[x.strategy] if not unknown else 'none',
                       edgecolors=COLORS[x.strategy],marker='o' if x.complete else 'X',s=65)
            if unknown: ax.annotate('',xy=(x.known_total_tokens+250,x.best_J),xytext=(x.known_total_tokens,x.best_J),
                                   arrowprops={'arrowstyle':'->','color':COLORS[x.strategy],'lw':1.1})
            if not x.complete or x.best_J > 2*g.best_J.median():
                ax.annotate(x.job_id.replace('job_','#'),(x.known_total_tokens,x.best_J),xytext=(3,7),textcoords='offset points',fontsize=8)
        ax.set(yscale='log',xlabel='Known token subtotal (lower bound if →)',ylabel='Best J',title=_case_label(c));ax.grid();ax.margins(x=.15,y=.18)
        ax.legend(handles=[Line2D([],[],marker='o',color=COLORS[s],ls='none',label=LABELS[s]) for s in STRATEGIES],fontsize=8)
    fig.suptitle('Quality versus recorded token usage (not an equal-cost comparison)',fontsize=14)
    return fig


def plot_runtime(d):
    fig,panels=_panels(d,height=4.7)
    for c,ax in panels:
        g=d.runs[d.runs.case_id==c.case_id].copy()
        g['order']=g.strategy.map({s:i for i,s in enumerate(STRATEGIES)})
        g=g.sort_values(['order','repeat'])
        labels=[f'{LABELS[x.strategy]} {x.repeat}'+(' *' if not x.complete else '') for x in g.itertuples()]
        wait=g.rate_limit_wait_seconds;other=(g.api_runtime_seconds-wait).clip(lower=0)
        y=np.arange(len(g));ax.barh(y,other,color='#2868ad',label='Other API-client time');ax.barh(y,wait,left=other,color='#d0a15e',label='Rate-limit wait')
        ax.set(yticks=y,yticklabels=labels,xlabel='Seconds',title=_case_label(c));ax.invert_yaxis();ax.legend(fontsize=8);ax.grid(axis='x')
    fig.suptitle('API-client time including retries (* incomplete run)',fontsize=14)
    return fig


def plot_trees(d, case_id):
    """Chronological nodes; edges only from actual parent_id, not chronological adjacency."""
    g=d.runs[d.runs.case_id==case_id].copy();g['order']=g.strategy.map({s:i for i,s in enumerate(STRATEGIES)})
    g=g.sort_values(['order','repeat']);cols=2;rows=math.ceil(len(g)/cols)
    fig,axes=plt.subplots(rows,cols,figsize=(11,2.1*rows),squeeze=False,layout='constrained')
    for ax,x in zip(axes.flat,g.itertuples()):
        a=d.attempts[d.attempts.job_id==x.job_id].sort_values('attempt_id')
        for node in a.itertuples():
            if pd.notna(node.parent_id):
                start=node.parent_id;end=node.attempt_id
                ax.annotate('',xy=(end-.14,.51),xytext=(start+.14,.51),arrowprops={'arrowstyle':'->','color':'#8794a2','connectionstyle':f'arc3,rad={-.22 if end-start>1 else 0}','lw':1.3})
        for node in a.itertuples():
            best=node.attempt_id==x.best_attempt_id
            color='#00877a' if best else '#b52d36' if node.status!='verified' else '#68788b'
            ax.scatter(node.attempt_id,.51,s=340,color='white',edgecolors=color,lw=2,zorder=3)
            ax.text(node.attempt_id,.51,str(node.attempt_id),ha='center',va='center',fontsize=10,color=color,zorder=4)
            label=f'{node.J:.4g}' if pd.notna(node.J) else (f'HTTP {int(node.http_status)}' if pd.notna(node.http_status) else node.status)
            ax.text(node.attempt_id,.17,label,ha='center',va='center',fontsize=9,color=color)
            ax.text(node.attempt_id,.88,node.mode,ha='center',va='center',fontsize=8,color='#596575')
        ax.set(xlim=(.5,max(x.budget,a.attempt_id.max())+.5),ylim=(0,1.05),title=f'{LABELS[x.strategy]} · {x.job_id} · repeat {x.repeat}'+(' (incomplete)' if not x.complete else ''))
        ax.axis('off')
    for ax in list(axes.flat)[len(g):]: ax.axis('off')
    fig.suptitle(f'Research forests · case {case_id}, N={g.N.iloc[0]}\nNode = logical attempt; below = J; green = run best; red = failure',fontsize=14)
    return fig


def _fmt(value):
    if pd.isna(value): return '—'
    if isinstance(value, (float, np.floating)): return f'{value:.6g}'
    return str(value).replace('|', r'\|').replace('\n',' ')


def write_table(frame, folder, name, note):
    """CSV retains precision; Markdown is a readable, rounded rendering."""
    frame.to_csv(folder/f'{name}.csv',index=False)
    columns=list(frame.columns)
    lines=[f'# {name.replace("_"," ").title()}', '', note, '',
           '| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    lines.extend('| '+' | '.join(_fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
    (folder/f'{name}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(analysis: str | Path, output: str | Path, *, dpi=300):
    """Export atomically into a new directory; failed rendering leaves no partial output."""
    if isinstance(dpi,bool) or not isinstance(dpi,int) or dpi<72:
        raise ValueError('dpi must be an integer >= 72')
    analysis,output=Path(analysis),Path(output)
    d=load_analysis(analysis)
    if output.exists(): raise FileExistsError(f'Output already exists: {output}')
    if output.resolve().is_relative_to(analysis.resolve()):
        raise ValueError('Output must not be inside analysis source directory')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.visualization-',dir=output.parent))
    try:
        result=_render_files(d,analysis,temporary,dpi)
        if output.exists():
            raise FileExistsError(f'Output already exists: {output}')
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary,ignore_errors=True)
        raise
    result['output']=str(output)
    return result


def _render_files(d,analysis,output,dpi):
    figures=output/'figures';tables=output/'tables';figures.mkdir();tables.mkdir()
    selection=select_profiles(d)
    table_specs={
        'strategy_comparison':(d.strategies[d.strategies.cohort=='complete'][['case_id','strategy','planned_runs','runs','runs_with_best','best_J','median_best_J','worst_best_J','runs_improved','runs_with_first']],
                               'Complete runs only. Descriptive statistics, not evidence of superiority.'),
        'strategy_all_cohorts':(d.strategies,'All started, complete and full-verified-budget cohorts. Missing tokens are unknown.'),
        'individual_runs':(d.runs[['case_id','N','job_id','strategy','repeat','complete','verified','first_J','best_J','best_attempt_id','known_total_tokens','total_tokens','known_api_attempts','rate_limit_wait_seconds','api_runtime_seconds']],
                           'Known token subtotal is a lower bound when total_tokens is missing.'),
        'numerical_comparison':(d.baselines[['case_id','N','method','J','R_N','n_evaluations','n_prefix_evaluations','search_runtime','verification_runtime']],
                                'Numerical baselines use different computational budgets; no equal-cost claim.'),
        'feedback':(feedback_table(d),'All started runs. Counts refer to comparable verified attempts; denominator zero means not applicable.'),
        'schedule_families':(d.families,'Shape classification is approximate; a missing family/case is not a zero median.'),
        'selected_profiles':(selection,'Closest ascending/descending Chebyshev candidates and best verified LLM per case, selected deterministically.'),
        'reasoning_examples':(d.reviews.reindex(columns=['candidate_id','category','assessment','excerpt','comment_ru','N','J']),
                              'Selected qualitative annotations, not exhaustive error detection.'),
        'benchmark_coverage':(pd.DataFrame([{'planned_runs':d.summary['planned_runs'],'started_runs':d.summary['started_runs'],
              'complete_runs':d.summary['complete_runs'],'attempts':d.summary['attempts'],'verified':d.summary['verified'],
              'failed':d.summary['failed'],'known_total_tokens':d.summary['known_total_tokens'],'total_tokens':d.summary['total_tokens'],
              'known_api_attempts':d.summary['known_api_attempts'],'max_audit_relative_difference':d.summary['max_audit_relative_difference']}]),
              'Exact token total is unknown if any request has unknown usage.')}
    for name,(frame,note) in table_specs.items(): write_table(frame,tables,name,note)
    specs=[('01_final_quality',lambda:plot_run_quality(d),'All individual run outcomes; horizontal markers are complete-run medians; fractions give complete runs with a score / all started runs. Dashed baselines have different computational budgets.'),
           ('02_best_so_far',lambda:plot_trajectories(d),'Separate best-so-far trajectories for each run. Red crosses mark unsuccessful attempts at the retained incumbent, not new objective values.'),
           ('03_prefix_profiles',lambda:plot_prefix_profiles(d,selection),'Verified normalized prefix errors. Exemplars are selected by distance to Chebyshev or lowest J, not by visual appeal; IDs in legend and selected_profiles.csv.'),
           ('04_schedule_families',lambda:plot_families(d),'Counts and within-family medians, separated by case; empty families have no median. Shape labels are heuristic.'),
           ('05_feedback',lambda:plot_feedback(d),'Improvement fractions for all started runs; denominator counts comparable verified attempts. Independent search has no parent.'),
           ('06_token_cost',lambda:plot_cost(d),'Arrows indicate token lower bounds, not exact totals; circles complete, X incomplete. Token budgets were not equalized.'),
           ('07_runtime',lambda:plot_runtime(d),'API-client runtime decomposed into rate-limit waits and remaining time, not end-to-end wall time.')]
    for c in _cases(d):
        specs.append((f'08_trees_case_{c.case_id}',lambda c=c:plot_trees(d,c.case_id),'Actual parent_id edges for every run. Nodes are chronological; each root has no incoming edge; failed attempts have no J.'))
    entries=[]
    with plt.rc_context(STYLE):
        for name,make,note in specs:
            fig=make()
            try:
                for ext in ('png','svg'):
                    fig.savefig(figures/f'{name}.{ext}',dpi=dpi,bbox_inches='tight',metadata={'Creator':'MiniAutoOPT',**({'Date':None} if ext=='svg' else {})})
            finally: plt.close(fig)
            entries.append({'id':name,'png':f'figures/{name}.png','svg':f'figures/{name}.svg','caption':note})
    manifest={'format_version':1,'dpi':dpi,'analysis_sha256':{name:_digest(analysis/name) for name in sorted([f'{x}.csv' for x in INPUTS]+['summary.json','source_sha256.json']) if (analysis/name).is_file()},
              'figures':entries,'tables':[{'id':name,'csv':f'tables/{name}.csv','markdown':f'tables/{name}.md','caption':note} for name,(_,note) in table_specs.items()],
              'limitations':d.summary['limitations'],'versions':{'matplotlib':matplotlib.__version__,'pandas':pd.__version__,'numpy':np.__version__}}
    manifest['output_sha256']={str(p.relative_to(output)):_digest(p) for p in sorted([*figures.iterdir(),*tables.iterdir()])}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    index=['# MiniAutoOPT — presentation assets','','All figures use the stage-3 analysis tables. PNG: '+str(dpi)+' DPI; SVG: editable vector graphics.','', '## Figures','']
    for item in entries: index += [f'- [{item["id"]}]({item["png"]}) ([SVG]({item["svg"]})): {item["caption"]}']
    index += ['', '## Tables','']
    for item in manifest['tables']: index += [f'- [{item["id"]}]({item["csv"]}) ([Markdown]({item["markdown"]})): {item["caption"]}']
    index += ['', '## Limitations','']+['- '+v for v in manifest['limitations']]
    (output/'README.md').write_text('\n'.join(index)+'\n',encoding='utf-8')
    return {'output':str(output),'figures':len(entries),'tables':len(table_specs),'dpi':dpi,
            'runs':len(d.runs),'verified':d.summary['verified'],'complete_runs':d.summary['complete_runs']}
