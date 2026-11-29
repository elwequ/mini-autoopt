"""Tests for offline analysis, including real evaluator/verifier and journals."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import shutil

import pytest

from src.analysis import analyze, chebyshev_steps, describe_steps, improvement, usage, load_reviews
from src.llm import LLMClient
from experiments.run_benchmark import make_plan, parse_case, numerical_baselines, run_benchmark
from experiments.check_analytical import audit_benchmark, write_csv
from experiments.analyze_benchmark import run


def test_shape_matches_actual_steps():
    h=chebyshev_steps(1,10,5)
    assert describe_steps(h,1,10)['family']=='near_chebyshev_ascending'
    assert describe_steps(h[::-1],1,10)['family']=='near_chebyshev_descending'
    assert describe_steps([h[2],h[0],h[4],h[1],h[3]],1,10)['family']=='near_chebyshev_permutation'
    assert describe_steps([2/11]*5,1,10)['family']=='near_optimal_constant'
    assert describe_steps([0.1,0.2,0.3,0.4,1],1,10)['family']=='other'
    assert describe_steps(h[::-1],1,10)['first_step_amplifies']
    assert not describe_steps(h,1,10)['first_step_amplifies']


def test_invalid_steps():
    for h in ([], [0.09], [float('nan')], [1.01]):
        with pytest.raises(ValueError):
            describe_steps(h,1,10)


def test_shape_tolerance():
    h=chebyshev_steps(1,10,5)
    h[2]*=1.003
    assert describe_steps(h,1,10)['family']=='near_chebyshev_ascending'
    assert describe_steps(h,1,10,shape_tol=0.001)['family']=='other'


def test_improvement_sign_and_threshold():
    assert improvement(5,10)==(0.5,'improved')
    assert improvement(20,10)==(-1,'worsened')
    assert improvement(9.999,10)[1]=='similar'
    assert improvement(None,10)==(None,'not_applicable')
    assert improvement(10,None)==(None,'not_applicable')


def test_unknown_cost_preserves_lower_bound():
    records=[SimpleNamespace(api_metadata={'total_tokens':150}),
             SimpleNamespace(api_metadata={'total_tokens':None,'known_total_tokens':90})]
    assert usage(records,'total_tokens')==dict(total=None,known=240,missing=1)
    assert usage(records[:1],'total_tokens')==dict(total=150,known=150,missing=0)


def fake_client(steps_list):
    sdk=Mock()
    sdk.chat.completions.create.side_effect=[SimpleNamespace(id=f'mock-{i}',model='openai/gpt-oss-120b',
        usage=SimpleNamespace(prompt_tokens=100,completion_tokens=50,total_tokens=150),
        choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(
            content=json.dumps(dict(title='Test',reasoning='Test reasoning',steps=h))))])
        for i,h in enumerate(steps_list)]
    return LLMClient(client=sdk),sdk.chat.completions.create


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    base=tmp_path_factory.mktemp('analysis_data'); benchmark=base/'benchmark'; analytical=base/'analytical'
    benchmark.mkdir(); analytical.mkdir()
    cases=[parse_case('4:2')]
    config=dict(cases=cases,plan=make_plan(cases,['independent','latest','sequential','branching'],1,42),
                model='openai/gpt-oss-120b',attempts=2,grid_size=1001,random_trials=4,powell_maxfev=20,seed=42)
    (benchmark/'benchmark_config.json').write_text(json.dumps(config))
    numerical_baselines(benchmark,config)
    # Deliberately interrupt first session after a valid candidate; then resume the other jobs.
    client,calls=fake_client([[0.4,0.4]])
    calls.side_effect=[next(calls.side_effect),KeyboardInterrupt()]
    assert run_benchmark(benchmark,config,client)==130
    client,calls=fake_client([[0.4,0.4],[1.0,1.0]]*3)
    assert run_benchmark(benchmark,config,client)==0
    write_csv(analytical/'benchmark_formula_audit.csv',audit_benchmark(benchmark))
    return benchmark,analytical


def test_full_offline_analysis(dataset):
    d=analyze(*dataset)
    s=d['summary']
    assert (s['started_runs'],s['complete_runs'],s['attempts'],s['verified'])==(4,3,7,7)
    assert s['known_total_tokens']==1050 and s['total_tokens']==1050
    assert len(d['prefix_profiles'])==14
    assert len(d['numerical_prefix_profiles'])==10
    assert s['annotated_candidates']==0
    assert len(d['strategy_metrics'])==12
    assert sum(r['runs'] for r in d['strategy_metrics'] if r['cohort']=='complete')==3
    assert sum(r['runs'] for r in d['strategy_metrics'] if r['cohort']=='all_started')==4
    for r in d['run_metrics']:
        h=[a for a in d['hypothesis_metrics'] if a['job_id']==r['job_id']]
        assert r['best_J']==min(a['J'] for a in h)
        assert all(x['best_so_far']>=y['best_so_far'] for x,y in zip(h,h[1:]))


def test_review_grounded_in_text(dataset,tmp_path):
    d=analyze(*dataset); h=d['hypothesis_metrics'][0]
    p=tmp_path/'reviews.json'
    row=dict(candidate_id=h['candidate_id'],category='example',assessment='unsupported_claim',excerpt='Test reasoning',comment_ru='Test')
    p.write_text(json.dumps([row]))
    result=analyze(*dataset,reviews=p)
    assert result['summary']['annotated_candidates']==1
    assert result['hypothesis_metrics'][0]['review_tags']==['example']
    row['excerpt']='invented'
    p.write_text(json.dumps([row]))
    with pytest.raises(ValueError,match='not grounded'):
        analyze(*dataset,reviews=p)


def test_reject_stale_audit(dataset,tmp_path):
    b,a=dataset; bad=tmp_path/'bad'; shutil.copytree(a,bad)
    p=bad/'benchmark_formula_audit.csv'; rows=list(csv.DictReader(p.open()))
    rows[0]['stored_J']='123456'
    write_csv(p,rows)
    with pytest.raises(ValueError,match='stale analytical audit'):
        analyze(b,bad)


def test_reject_changed_export(dataset,tmp_path):
    b,a=dataset; bad=tmp_path/'bad'; shutil.copytree(b,bad)
    p=bad/'attempts.csv'; rows=list(csv.DictReader(p.open()))
    rows[0]['verified_objective']='123456'
    write_csv(p,rows)
    with pytest.raises(ValueError,match='Attempt objective mismatch'):
        analyze(bad,a)


def test_export_does_not_modify_inputs(dataset,tmp_path):
    b,a=dataset; before={p:p.read_bytes() for root in dataset for p in root.rglob('*') if p.is_file()}
    target=tmp_path/'output'
    result=run(b,a,target)
    assert json.loads((target/'summary.json').read_text())==result['summary']
    assert (target/'findings.md').exists()
    assert (target/'source_sha256.json').exists()
    assert all(p.read_bytes()==content for p,content in before.items())
    with pytest.raises(ValueError,match='already exists'):
        run(b,a,target)
    with pytest.raises(ValueError,match='separate'):
        run(b,a,b/'output')


def test_failed_attempt_does_not_get_score(tmp_path):
    benchmark=tmp_path/'benchmark'; analytical=tmp_path/'analytical'
    benchmark.mkdir(); analytical.mkdir()
    cases=[parse_case('4:2')]
    config=dict(cases=cases,plan=make_plan(cases,['sequential'],1,42),
                model='openai/gpt-oss-120b',attempts=2,grid_size=1001,
                random_trials=4,powell_maxfev=20,seed=42)
    (benchmark/'benchmark_config.json').write_text(json.dumps(config))
    numerical_baselines(benchmark,config)
    class DailyLimit(Exception):
        status_code=429
        body={'error':{'message':'TPD per day exhausted'}}
        response=SimpleNamespace(headers={})
    client,calls=fake_client([[0.4,0.4]])
    calls.side_effect=[next(calls.side_effect),DailyLimit()]
    assert run_benchmark(benchmark,config,client)==1
    write_csv(analytical/'benchmark_formula_audit.csv',audit_benchmark(benchmark))
    d=analyze(benchmark,analytical)
    first,last=d['hypothesis_metrics']
    assert last['status']=='failed' and last['J'] is None and last['http_status']==429
    assert last['best_so_far']==first['J'] and last['parent_outcome']=='not_applicable'
    assert d['summary']['verified']==1 and d['summary']['failed']==1
    assert d['summary']['total_tokens'] is None and d['summary']['known_total_tokens']==150
    assert not d['run_metrics'][0]['complete']
