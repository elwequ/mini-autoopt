"""Offline integration tests for the final report. No API credentials required."""
import json
from pathlib import Path
import shutil

import pytest
from src.writer import Document, digest, fraction, generate_report, safe_file
from src.visualization import render
from experiments.check_analytical import run as run_analytical
from experiments.generate_report import main
# Reuse the previous stage's real benchmark + mocked LLM fixture.
from test_visualization import analysis_path


@pytest.fixture(scope='module')
def inputs(analysis_path, tmp_path_factory):
    root=analysis_path.parent
    bench, analytical = root/'benchmark',root/'analytical'
    # The visualization fixture has only the audit CSV. Complete stage 2 output.
    assert run_analytical(bench,analytical)
    viz=tmp_path_factory.mktemp('report_viz')/'visualization'
    render(analysis_path,viz,dpi=72)
    return bench, analytical, analysis_path, viz


def test_report_end_to_end(inputs,tmp_path):
    out=tmp_path/'report'
    result=generate_report(*inputs,out)
    assert result['api_calls']==0 and result['verified']==8 and result['runs']==4
    assert result['reports']==2 and result['figures']==8 and result['tables']==9
    md=(out/'report.md').read_text(); html=(out/'report.html').read_text()
    assert '8 из 8' in md and '8 из 8' in html
    assert 'глобально оптимального' in md
    assert (out/'analytical_notes.md').exists()
    manifest=json.loads((out/'manifest.json').read_text())
    for name,value in manifest['output_sha256'].items():
        assert digest(out/name)==value
    assert 'report.md' in manifest['output_sha256']
    assert 'figures/01_final_quality.png' in manifest['output_sha256']
    facts=json.loads((out/'report_data.json').read_text())
    assert facts['summary']['total_tokens']==1200


def test_repeat_is_deterministic(inputs,tmp_path):
    before={str(p):digest(p) for root in inputs for p in root.rglob('*') if p.is_file()}
    a,b=tmp_path/'a',tmp_path/'b'
    generate_report(*inputs,a); generate_report(*inputs,b)
    assert (a/'report.md').read_bytes()==(b/'report.md').read_bytes()
    assert (a/'report.html').read_bytes()==(b/'report.html').read_bytes()
    assert (a/'manifest.json').read_bytes()==(b/'manifest.json').read_bytes()
    assert before=={str(p):digest(p) for root in inputs for p in root.rglob('*') if p.is_file()}


def test_changed_figure_rejected(inputs,tmp_path):
    b,an,a,v=inputs; bad=tmp_path/'bad';shutil.copytree(v,bad)
    with (bad/'figures/01_final_quality.png').open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='Checksum mismatch'):generate_report(b,an,a,bad,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_changed_benchmark_rejected(inputs,tmp_path):
    b,an,a,v=inputs;bad=tmp_path/'bad';shutil.copytree(b,bad)
    with (bad/'runs.csv').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='Checksum mismatch'):generate_report(bad,an,a,v,tmp_path/'out')


def test_stale_analytical_summary_rejected(inputs,tmp_path):
    b,an,a,v=inputs;bad=tmp_path/'bad';shutil.copytree(an,bad)
    p=bad/'summary.json';s=json.loads(p.read_text());s['benchmark_passed']-=1;p.write_text(json.dumps(s))
    with pytest.raises(ValueError,match='audit summary mismatch'):generate_report(b,bad,a,v,tmp_path/'out')


def test_protect_source_and_previous_output(inputs,tmp_path):
    out=tmp_path/'existing';out.mkdir();(out/'marker').write_text('keep')
    with pytest.raises(FileExistsError):generate_report(*inputs,out)
    assert (out/'marker').read_text()=='keep'
    with pytest.raises(ValueError,match='separate'):generate_report(*inputs,inputs[2]/'out')


def test_missing_notes_no_partial_output(inputs,tmp_path):
    with pytest.raises(FileNotFoundError):generate_report(*inputs,tmp_path/'out',notes=tmp_path/'missing')
    assert not list(tmp_path.iterdir())


def test_safe_render_and_path(tmp_path):
    doc=Document();doc.heading('Title');doc.paragraph('<script>alert(1)</script>');doc.table(['x'],[['a|b']]);doc.save(tmp_path)
    assert '<script>' not in (tmp_path/'report.html').read_text()
    assert r'a\|b' in (tmp_path/'report.md').read_text()
    assert fraction(0,0)=='—'
    with pytest.raises(ValueError):safe_file(tmp_path,'../outside')


def test_cli(inputs,tmp_path,capsys):
    out=tmp_path/'cli'
    main(['--benchmark',str(inputs[0]),'--analytical',str(inputs[1]),'--analysis',str(inputs[2]),'--visualization',str(inputs[3]),'--output',str(out)])
    result=json.loads(capsys.readouterr().out)
    assert result['output']==str(out) and result['api_calls']==0
