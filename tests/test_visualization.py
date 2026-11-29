"""Offline rendering tests using the real pipeline, evaluator and analysis export."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PIL import Image

from src.llm import LLMClient
from src.visualization import (load_analysis, select_profiles, feedback_table,
                               plot_trees, render, write_table)
from experiments.run_benchmark import make_plan, parse_case, numerical_baselines, run_benchmark
from experiments.check_analytical import audit_benchmark, write_csv
from experiments.analyze_benchmark import run


@pytest.fixture(scope='module')
def analysis_path(tmp_path_factory):
    root=tmp_path_factory.mktemp('viz_data')
    bench,analytical,analysis=(root/name for name in ('benchmark','analytical','analysis'))
    bench.mkdir();analytical.mkdir()
    cases=[parse_case('4:2')]
    config=dict(cases=cases,plan=make_plan(cases,['independent','latest','sequential','branching'],1,42),
                model='openai/gpt-oss-120b',attempts=2,grid_size=1001,random_trials=4,powell_maxfev=20,seed=42)
    (bench/'benchmark_config.json').write_text(json.dumps(config))
    numerical_baselines(bench,config)
    sdk=Mock()
    sdk.chat.completions.create.side_effect=[SimpleNamespace(id=f'mock-{i}',model='openai/gpt-oss-120b',
        usage=SimpleNamespace(prompt_tokens=100,completion_tokens=50,total_tokens=150),
        choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(
            content=json.dumps(dict(title='Test',reasoning='Test reasoning',steps=h))))])
        for i,h in enumerate([[.4,.4],[1.,1.]]*4)]
    assert run_benchmark(bench,config,LLMClient(client=sdk))==0
    write_csv(analytical/'benchmark_formula_audit.csv',audit_benchmark(bench))
    run(bench,analytical,analysis)
    return analysis


def test_load_and_selection(analysis_path):
    d=load_analysis(analysis_path)
    assert len(d.runs)==4 and len(d.attempts)==8
    chosen=select_profiles(d)
    best=chosen[chosen.role=='best LLM'].iloc[0]
    assert best.J==d.attempts.J.min()
    assert best.candidate_id in set(d.attempts.candidate_id)


def test_feedback_denominators(analysis_path):
    d=load_analysis(analysis_path)
    g=feedback_table(d)
    assert g.loc[g.strategy=='independent','parent_comparisons'].item()==0
    assert g.incumbent_comparisons.sum()==d.summary['incumbent_comparisons']
    assert g.parent_improved.sum()==d.summary['parent_improved']


def test_bad_best_so_far(analysis_path,tmp_path):
    bad=tmp_path/'bad';shutil.copytree(analysis_path,bad)
    p=bad/'hypothesis_metrics.csv';a=pd.read_csv(p);a.loc[0,'best_so_far']=123.;a.to_csv(p,index=False)
    with pytest.raises(ValueError,match='best-so-far'):load_analysis(bad)


def test_bad_prefix(analysis_path,tmp_path):
    bad=tmp_path/'bad';shutil.copytree(analysis_path,bad)
    p=bad/'prefix_profiles.csv';a=pd.read_csv(p);a.loc[0,'ratio']=12345.;a.to_csv(p,index=False)
    with pytest.raises(ValueError,match='prefix profile'):load_analysis(bad)


def test_bad_parent(analysis_path,tmp_path):
    bad=tmp_path/'bad';shutil.copytree(analysis_path,bad)
    p=bad/'hypothesis_metrics.csv';a=pd.read_csv(p);a.loc[0,'parent_id']=1;a.to_csv(p,index=False)
    with pytest.raises(ValueError,match='Invalid parent'):load_analysis(bad)


def test_markdown_preserves_unknown_and_escapes_text(tmp_path):
    write_table(pd.DataFrame({'value':[None,2.123456789],'comment':['a|b','fine']}),tmp_path,'sample','Note')
    md=(tmp_path/'sample.md').read_text()
    assert '—' in md and r'a\|b' in md
    assert pd.read_csv(tmp_path/'sample.csv').value.iloc[1]==2.123456789


def test_tree_actual_edges(analysis_path):
    d=load_analysis(analysis_path);fig=plot_trees(d,1)
    try:
        edges=sum(sum(isinstance(t,plt.Annotation) for t in ax.texts) for ax in fig.axes)
        assert edges==d.attempts.parent_id.notna().sum()
    finally:plt.close(fig)


def test_render_complete_bundle(analysis_path,tmp_path):
    out=tmp_path/'viz';before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in analysis_path.iterdir()}
    result=render(analysis_path,out,dpi=72)
    manifest=json.loads((out/'manifest.json').read_text())
    assert result['figures']==8 and result['tables']==9 and result['verified']==8
    for item in manifest['figures']:
        with Image.open(out/item['png']) as img:
            assert img.width>100 and img.height>100
        assert '<svg' in (out/item['svg']).read_text()
    for path,digest in manifest['output_sha256'].items():
        assert hashlib.sha256((out/path).read_bytes()).hexdigest()==digest
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in analysis_path.iterdir()}
    assert plt.get_fignums()==[]
    assert (out/'tables/reasoning_examples.csv').exists()  # empty annotation export supported
    with pytest.raises(FileExistsError):render(analysis_path,out,dpi=72)
    with pytest.raises(ValueError,match='inside'):render(analysis_path,analysis_path/'viz')


def test_atomic_cleanup(analysis_path,tmp_path,monkeypatch):
    import src.visualization as v
    def fail(*args):raise RuntimeError('render failed')
    monkeypatch.setattr(v,'plot_run_quality',fail)
    with pytest.raises(RuntimeError,match='render failed'):render(analysis_path,tmp_path/'broken',dpi=72)
    assert not list(tmp_path.iterdir())
