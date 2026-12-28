"""Manufactured owned evidence exports; no processes, solver or browser launched."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil

import pytest
from test_owned_su2 import staged, history, terminal, pins, file_bytes
from whisper import owned_su2
from whisper import bounded_run_export as api
from whisper.bounded_run_evidence import inspect_retained_job


def finish(staged, *, malformed=False, log=b'', sample_rows=None):
    _,request,job,plan=staged
    history(job)
    if sample_rows is not None:
        path=job/'run/native_case/history.csv';header=path.read_text().splitlines()[0]
        rows=[str(i)+','+','.join(['-7']*5)+',.3,.02,.001,.002,.003,.004' for i in range(1,sample_rows+1)]
        path.write_text(header+'\n'+'\n'.join(rows)+'\n')
    if malformed:(job/'run/native_case/history.csv').write_text('unrecognized,columns\n1,2\n')
    (job/'run/stdout.log').write_bytes(log)
    result=owned_su2.finalize_owned_run(job,terminal())
    bound=pins(request,plan,result);report=inspect_retained_job(job,**bound)
    return job,api.ExportRequest(protocol=1,expected_source_sha256=report['source_sha256'],**bound),report


def test_export_replays_after_original_removed(staged,tmp_path):
    job,request,report=finish(staged);before=file_bytes(job)
    output=tmp_path/'export'
    receipt=api.export_retained_run(job,output,request)
    assert receipt.status=='published' and receipt.physical=='not_assessed'
    assert file_bytes(job)==before
    assert receipt.receipt_sha256==hashlib.sha256((output/'receipt.json').read_bytes()).hexdigest()
    shutil.rmtree(job)
    replay=api.inspect_exported_run(output,receipt.receipt_sha256)
    assert replay['report']==report and replay['receipt_binding']=='external_receipt_pin_matched'
    assert set(p.name for p in output.iterdir())=={'index.html','report.json','coefficients.csv','convergence.csv','gates.csv','receipt.json','source'}


def test_failed_numerical_data_exports_without_invented_values(staged,tmp_path):
    job,request,report=finish(staged,malformed=True)
    assert report['integrity']=='passed' and report['numerical']=='failed' and report['coefficients'] is None
    output=tmp_path/'export';receipt=api.export_retained_run(job,output,request)
    assert receipt.numerical=='failed'
    assert len((output/'coefficients.csv').read_text().splitlines())==1
    assert len((output/'convergence.csv').read_text().splitlines())==1
    text=(output/'index.html').read_text()
    assert 'Unavailable' in text and 'No admitted convergence' in text and 'not_assessed' in text
    assert api.inspect_exported_run(output)['report']['numerical']=='failed'


def test_html_escapes_diagnostics_and_csv_has_only_numeric_cells(staged,tmp_path):
    injected=b'<script>alert(1)</script><svg onload=evil()>\n=HYPERLINK("https://bad.invalid")\n'
    job,request,_=finish(staged,log=injected);out=tmp_path/'export'
    api.export_retained_run(job,out,request)
    text=(out/'index.html').read_text()
    assert '<script>' not in text and '<svg' not in text and '&lt;script&gt;' in text
    assert 'href="https:' not in text and 'src=' not in text
    for name in ('coefficients.csv','convergence.csv','gates.csv'):
        rows=list(csv.reader(io.StringIO((out/name).read_text())))
        for row in rows[1:]:
            for cell in row:
                if cell:assert float(cell)==float(cell)
    assert (out/'source/run/stdout.log').read_bytes()==injected


@pytest.mark.parametrize('field',['expected_request_sha256','expected_admission_sha256','expected_project_revision',
    'expected_runtime_sha256','expected_owner_sha256','expected_execution_sha256','expected_source_sha256'])
def test_saved_pin_mismatch_refuses_without_mutation(staged,tmp_path,field):
    job,request,_=finish(staged);before=file_bytes(job)
    values=request.model_dump();values[field]=('sha256:' if field.endswith('revision') else '')+'f'*64
    with pytest.raises(ValueError):api.export_retained_run(job,tmp_path/'export',values)
    assert file_bytes(job)==before and not (tmp_path/'export').exists()


@pytest.mark.parametrize('mutation',[{'protocol':True},{'protocol':2},{'extra':1},{'expected_source_sha256':4}])
def test_request_is_exact_and_versioned(staged,tmp_path,mutation):
    job,request,_=finish(staged)
    with pytest.raises(ValueError):api.export_retained_run(job,tmp_path/'export',request.model_dump()|mutation)


def test_existing_destination_and_source_overlap_refused(staged,tmp_path):
    job,request,_=finish(staged);out=tmp_path/'export';out.mkdir();(out/'keep').write_bytes(b'keep')
    for target in (out,job,job/'export',job.parent):
        with pytest.raises((ValueError,FileExistsError)):api.export_retained_run(job,target,request)
    assert (out/'keep').read_bytes()==b'keep'


@pytest.mark.parametrize('path',['../export',r'\\server\share\report',r'\\?\C:\report','relative'])
def test_nonlocal_or_traversal_destination_rejected(staged,path):
    job,request,_=finish(staged)
    with pytest.raises(ValueError):api.export_retained_run(job,path,request)


def test_link_destination_parent_refused(staged,tmp_path):
    job,request,_=finish(staged);link=tmp_path/'link'
    try:link.symlink_to(tmp_path,target_is_directory=True)
    except OSError:pytest.skip('Symlink creation unavailable; Windows junction acceptance separate')
    with pytest.raises(ValueError):api.export_retained_run(job,link/'export',request)
    assert not (tmp_path/'export').exists()


def test_cancel_before_publication_leaves_no_output(staged,tmp_path):
    job,request,_=finish(staged);before=file_bytes(job)
    def cancel():raise InterruptedError('canceled')
    with pytest.raises(InterruptedError):api.export_retained_run(job,tmp_path/'export',request,checkpoint=cancel)
    assert file_bytes(job)==before and not list(tmp_path.glob('.whisper-export-*'))


def test_published_bundle_survives_late_cancel(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);cancelled=False;real=api._publish_no_replace
    def publish(source,target):
        nonlocal cancelled
        real(source,target);cancelled=True
    def checkpoint():
        if cancelled:raise InterruptedError('too late')
    monkeypatch.setattr(api,'_publish_no_replace',publish)
    receipt=api.export_retained_run(job,tmp_path/'export',request,checkpoint=checkpoint)
    assert cancelled and receipt.status=='published'
    assert api.inspect_exported_run(tmp_path/'export',receipt.receipt_sha256)['report']['integrity']=='passed'


@pytest.mark.parametrize('name',['index.html','report.json','coefficients.csv','source/run/native_case/history.csv','receipt.json'])
def test_bundle_tamper_refused(staged,tmp_path,name):
    job,request,_=finish(staged);out=tmp_path/'export';receipt=api.export_retained_run(job,out,request)
    path=out/name;path.write_bytes(path.read_bytes()+b'altered')
    with pytest.raises(ValueError):api.inspect_exported_run(out,receipt.receipt_sha256)


def test_derived_budget_failure_preserves_source(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);before=file_bytes(job)
    monkeypatch.setattr(api,'MAX_DERIVED_BYTES',32)
    with pytest.raises(ValueError,match='budget'):api.export_retained_run(job,tmp_path/'export',request)
    assert file_bytes(job)==before and not (tmp_path/'export').exists()
    assert not list(tmp_path.glob('.whisper-export-*'))


@pytest.mark.parametrize('state',['unresolved','never_started','missing'])
def test_unconfirmed_owner_never_scans_outputs(staged,tmp_path,monkeypatch,state):
    job,request,_=finish(staged)
    path=job/'owner.json';data=json.loads(path.read_bytes())
    if state=='missing':path.unlink()
    else:
        data.update(status='unresolved' if state=='unresolved' else 'cancelled',root_exited=False,return_code=None,
            cleanup_verified=state!='unresolved')
        path.write_text(json.dumps(data))
    monkeypatch.setattr(api,'capture_job_snapshot',lambda *a,**k:pytest.fail('Unconfirmed export capture'))
    monkeypatch.setattr('whisper.bounded_run_evidence.capture_job_snapshot',lambda *a,**k:pytest.fail('Unconfirmed evidence traversal'))
    with pytest.raises((ValueError,FileNotFoundError)):api.export_retained_run(job,tmp_path/'export',request)


def test_owner_substitution_after_gate_refuses_before_full_export_capture(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);real=api._review;changed=False
    def review(root,*args):
        nonlocal changed
        report=real(root,*args)
        if root==job and not changed:
            changed=True;(job/'owner.json').write_bytes(b'{}')
        return report
    monkeypatch.setattr(api,'_review',review)
    monkeypatch.setattr(api,'capture_job_snapshot',lambda *a,**k:pytest.fail('Owner changed before capture'))
    with pytest.raises(ValueError):api.export_retained_run(job,tmp_path/'export',request)
    assert not (tmp_path/'export').exists()


def test_replay_detects_same_size_unrendered_source_change_after_review(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);out=tmp_path/'export';api.export_retained_run(job,out,request)
    real=api._review;mutated=False
    def review(root,*args):
        nonlocal mutated
        report=real(root,*args)
        if root==out/'source' and not mutated:
            mutated=True
            path=root/'request.json';raw=path.read_bytes()
            assert b'run_fixture' not in raw  # operation is not a request display field
            # Change a criteria value, same byte length, before the guarded copy.
            assert b'"min_rows": 20' in raw
            path.write_bytes(raw.replace(b'"min_rows": 20',b'"min_rows": 21'))
        return report
    monkeypatch.setattr(api,'_review',review)
    with pytest.raises(ValueError):api.inspect_exported_run(out)


def test_owner_change_inside_export_capture_checkpoint_refuses(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);real=api.capture_job_snapshot
    def capture(root,dest,checkpoint=lambda:None):
        changed=False
        def substituted():
            nonlocal changed
            if not changed:
                changed=True;(job/'owner.json').write_text('{}')
            checkpoint()
        return real(root,dest,substituted)
    monkeypatch.setattr(api,'capture_job_snapshot',capture)
    with pytest.raises(ValueError):api.export_retained_run(job,tmp_path/'export',request)
    assert not (tmp_path/'export').exists()


def test_publication_collision_keeps_winner_and_cleans_private_stage(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);out=tmp_path/'export';real=api._publish_no_replace
    def raced(stage,destination):
        destination.mkdir();(destination/'winner').write_bytes(b'winner')
        return real(stage,destination)
    monkeypatch.setattr(api,'_publish_no_replace',raced)
    with pytest.raises(OSError):api.export_retained_run(job,out,request)
    assert (out/'winner').read_bytes()==b'winner' and not list(tmp_path.glob('.whisper-export-*'))


def test_cancel_during_derived_generation_cleans_stage(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);real=api._render;ready=False
    def render(*args):
        nonlocal ready
        result=real(*args);ready=True;return result
    def checkpoint():
        if ready:raise InterruptedError('cancel')
    monkeypatch.setattr(api,'_render',render)
    with pytest.raises(InterruptedError):api.export_retained_run(job,tmp_path/'export',request,checkpoint)
    assert not (tmp_path/'export').exists() and not list(tmp_path.glob('.whisper-export-*'))


def test_producer_version_is_not_renderer_authority(staged,tmp_path):
    job,request,_=finish(staged);out=tmp_path/'export';published=api.export_retained_run(job,out,request)
    path=out/'receipt.json';receipt=json.loads(path.read_bytes())
    assert receipt['renderer_schema']=='whisper-static-report-v1'
    receipt['producer_version']='older-producer-metadata'
    path.write_text(json.dumps(receipt))
    replay=api.inspect_exported_run(out)
    assert replay['report']['integrity']=='passed' and replay['receipt_binding']=='self_consistency_only'
    with pytest.raises(ValueError,match='supplied pin'):api.inspect_exported_run(out,published.receipt_sha256)
    receipt['renderer_schema']='unknown-future-renderer';path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):api.inspect_exported_run(out)


def test_source_and_derived_budget_are_separate(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged)
    monkeypatch.setattr('whisper.bounded_run_evidence.MAX_TOTAL_BYTES',128)
    with pytest.raises(ValueError):api.export_retained_run(job,tmp_path/'export',request)
    assert not (tmp_path/'export').exists()


def test_numeric_gate_csv_ignores_formula_measurements(staged):
    job,_,report=finish(staged)
    report['gates'][0]['measured']='=HYPERLINK("bad")'
    derived=api._render(job,report)
    assert b'HYPERLINK' not in derived['gates.csv']
    assert list(csv.reader(io.StringIO(derived['gates.csv'].decode())))[1][2]==''


def test_package_upgrade_keeps_v1_bundle_replay_with_original_pin(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);out=tmp_path/'export';published=api.export_retained_run(job,out,request)
    monkeypatch.setattr(api,'__version__','99.0.0-future-package')
    replay=api.inspect_exported_run(out,published.receipt_sha256)
    assert replay['receipt_binding']=='external_receipt_pin_matched' and replay['report']['integrity']=='passed'


def test_sample_and_log_truncation_are_explicit(staged,tmp_path):
    from whisper.bounded_run_evidence import MAX_LOG_TAIL_BYTES
    job,request,report=finish(staged,sample_rows=3001,log=b'x'*(MAX_LOG_TAIL_BYTES+9))
    out=tmp_path/'export';api.export_retained_run(job,out,request)
    assert len((out/'convergence.csv').read_text().splitlines())==2001
    text=(out/'index.html').read_text()
    assert '2000 display rows from 3001 original rows' in text and 'tail truncated: True' in text
    assert report['convergence']['sampled'] and report['log_tails']['stdout']['truncated']
    assert (out/'source/run/native_case/history.csv').read_bytes()==(job/'run/native_case/history.csv').read_bytes()


def test_arbitrary_source_markup_is_preserved_not_linked(staged,tmp_path):
    _,_,job,_=staged
    (job/'run/native_case/plot.html').write_text('<script>malicious_source()</script>')
    job,request,_=finish(staged);out=tmp_path/'export'
    api.export_retained_run(job,out,request)
    assert (out/'source/run/native_case/plot.html').exists()
    assert 'plot.html' not in (out/'index.html').read_text()
    assert 'malicious_source' not in (out/'index.html').read_text()


def test_numeric_coefficients_refuse_unchecked_strings(staged):
    job,_,report=finish(staged);report['coefficients']['lift']='=1+1'
    with pytest.raises(ValueError,match='finite numbers'):api._render(job,report)


@pytest.mark.parametrize('name',['.whisper-export-user','.WHISPER-EXPORT-user'])
def test_reserved_stage_destination_refuses_before_source_reads(staged,tmp_path,monkeypatch,name):
    job,request,_=finish(staged)
    def forbidden(*args,**kwargs):raise AssertionError('filesystem admission must not run')
    monkeypatch.setattr(api,'_no_link_path',forbidden)
    with pytest.raises(ValueError,match='staging names'):
        api.export_retained_run(job,tmp_path/name,request)
    with pytest.raises(ValueError,match='staging names'):
        api.inspect_exported_run(tmp_path/name)


def test_complete_precommit_stage_cannot_replay_as_published(staged,tmp_path,monkeypatch):
    job,request,_=finish(staged);destination=tmp_path/'export'
    def interrupted_publish(stage,target):
        assert (stage/'receipt.json').is_file() and (stage/'index.html').is_file()
        assert not target.exists()
        with pytest.raises(ValueError,match='staging names'):
            api.inspect_exported_run(stage)
        raise InterruptedError('simulated interruption before commit')
    monkeypatch.setattr(api,'_publish_no_replace',interrupted_publish)
    with pytest.raises(InterruptedError,match='before commit'):
        api.export_retained_run(job,destination,request)
    assert not destination.exists()
