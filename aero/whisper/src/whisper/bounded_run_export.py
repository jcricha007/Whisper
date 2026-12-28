"""Portable local reports for explicitly pinned retained owned-job evidence.

This is not an exporter for standalone canonical run directories. No missing
admission/owner pins are inferred and no executable or renderer is invoked.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from .bounded_run_evidence import capture_job_snapshot, inspect_retained_job
from .captured_project_setup import _read, _no_link_path, _publish_no_replace
from .manifest import _canonical_hash
from .projects import JobRequest

RENDERER_SCHEMA = 'whisper-static-report-v1'
MAX_DERIVED_BYTES = 8 * 1024**2
MAX_HTML_BYTES = 4 * 1024**2
MAX_REPORT_BYTES = 2 * 1024**2
MAX_CSV_BYTES = 1024**2
MAX_RECEIPT_BYTES = 1024**2
_DERIVED = ('index.html','report.json','coefficients.csv','convergence.csv','gates.csv')
_COEFFICIENTS = ('lift','drag','side_force','rolling_moment','pitching_moment','yawing_moment')
_SERIES = ('iteration','density_residual','CL','CD','CSF','CMx','CMy','CMz')
_SHA = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
_REV = Annotated[str, Field(pattern=r'^sha256:[0-9a-f]{64}$')]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, allow_inf_nan=False)

    @model_validator(mode='before')
    @classmethod
    def exact_protocol(cls,value):
        if isinstance(value,dict) and 'protocol' in value and type(value['protocol']) is not int:
            raise ValueError('Protocol must be an exact integer.')
        return value


class ExportRequest(_Strict):
    protocol: Literal[1]
    expected_request_sha256: _SHA
    expected_admission_sha256: _SHA
    expected_project_revision: _REV
    expected_runtime_sha256: _SHA
    expected_owner_sha256: _SHA
    expected_execution_sha256: _SHA
    expected_source_sha256: _SHA


class ExportReceipt(_Strict):
    protocol: Literal[1] = 1
    status: Literal['published'] = 'published'
    destination: str
    receipt_sha256: _SHA
    source_sha256: _SHA
    source_file_count: int
    source_bytes: int
    derived_file_count: int
    derived_bytes: int
    numerical: Literal['passed','failed','inconclusive']
    physical: Literal['not_assessed'] = 'not_assessed'


class _BundleReceipt(_Strict):
    protocol: Literal[1] = 1
    kind: Literal['whisper-owned-run-export'] = 'whisper-owned-run-export'
    producer_version: str = Field(max_length=64)
    renderer_schema: Literal['whisper-static-report-v1'] = RENDERER_SCHEMA
    request: ExportRequest
    source_sha256: _SHA
    files: dict[str,_SHA] = Field(max_length=261)
    source_file_count: int = Field(ge=1,le=256)
    source_bytes: int = Field(ge=0,le=128*1024**2)
    derived_file_count: Literal[5]
    derived_bytes_without_receipt: int = Field(ge=0,le=MAX_DERIVED_BYTES)
    numerical: Literal['passed','failed','inconclusive']
    physical: Literal['not_assessed'] = 'not_assessed'
    limitations: list[str]


def _encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))+'\n').encode()


def _sha(raw): return hashlib.sha256(raw).hexdigest()


def _pins(request):
    return request.model_dump(exclude={'protocol','expected_source_sha256'})


def _review(root,request,checkpoint):
    report=inspect_retained_job(root,**_pins(request),checkpoint=checkpoint)
    if (report['integrity']!='passed' or report['physical']!='not_assessed'
            or report['evidence_capture_scope']!='full_quiescent_snapshot'
            or report['source_sha256']!=request.expected_source_sha256):
        raise ValueError('Export requires the exact saved, integrity-passed owned-job assessment.')
    return report


def _number(value):
    if value is None:return ''
    if type(value) not in (float,int) or not math.isfinite(value):
        raise ValueError('Export table values must be finite numbers or absent.')
    return repr(value)


def _csv(headers,rows):
    buffer=io.StringIO(newline='');writer=csv.writer(buffer,lineterminator='\n')
    writer.writerow(headers)
    for row in rows:writer.writerow(row)
    raw=buffer.getvalue().encode()
    if len(raw)>MAX_CSV_BYTES:raise ValueError('Derived CSV exceeds its byte budget.')
    return raw


def _render(source,report):
    """Version-1 deterministic renderer; preserve this contract across upgrades."""
    raw_request=_read(source/'request.json',MAX_REPORT_BYTES)
    if _sha(raw_request)!=report['source_files'].get('request.json'):
        raise ValueError('Rendered request differs from verified source snapshot.')
    request=JobRequest.model_validate_json(raw_request)
    context={'case_id':request.case.case_id,'geometry_length_unit':request.case.geometry.length_unit,
        'coordinates':request.case.geometry.coordinates.model_dump(mode='json'),
        'reference':request.case.reference.model_dump(mode='json'),
        'flow':request.case.flow.model_dump(mode='json'),
        'moment_convention':report.get('moment_convention'),
        'coefficient_units':'dimensionless','density_residual_units':'native history value; no conversion',
        'gate_csv_mapping':'gate_index is the zero-based index in report.gates; measured_number is blank for nonnumeric/absent measurements'}
    coefficients=report.get('coefficients')
    if coefficients is not None and (type(coefficients) is not dict or set(coefficients)-set(_COEFFICIENTS)):
        raise ValueError('Unsupported coefficient table shape.')
    coefficient_rows=[] if coefficients is None else [[_number(coefficients.get(k)) for k in _COEFFICIENTS]]
    chart=report.get('convergence');series={};rows=[]
    if chart is not None:
        if type(chart) is not dict or type(chart.get('series')) is not dict:
            raise ValueError('Unsupported convergence table shape.')
        series=chart['series'];count=chart.get('display_count')
        if (type(count) is not int or not 0<=count<=2000 or set(series)-set(_SERIES)
                or any(type(v) is not list or len(v)!=count for v in series.values())):
            raise ValueError('Convergence exceeds the supported sampled display shape.')
        rows=[[_number(series[k][i]) if k in series else '' for k in _SERIES] for i in range(count)]
    gates=report.get('gates',[])
    if type(gates) is not list or len(gates)>256:raise ValueError('Gate table exceeds its bound.')
    gate_rows=[]
    for index,gate in enumerate(gates):
        if type(gate) is not dict or type(gate.get('passed')) is not bool:
            raise ValueError('Gate table requires explicit boolean outcomes.')
        measured=gate.get('measured')
        gate_rows.append([str(index),'1' if gate['passed'] else '0',
                          _number(measured) if type(measured) in (int,float) else ''])
    machine={'protocol':1,'renderer_schema':RENDERER_SCHEMA,'context':context,'report':report}
    report_raw=_encoded(machine)
    if len(report_raw)>MAX_REPORT_BYTES:raise ValueError('Derived report exceeds its byte budget.')
    esc=lambda value:html.escape(str(value),quote=True)
    parts=['<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta http-equiv="Content-Security-Policy" content="default-src &#39;none&#39;; style-src &#39;unsafe-inline&#39;; base-uri &#39;none&#39;; form-action &#39;none&#39;">',
        '<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1000px;margin:40px auto;padding:0 24px;color:#172b3a;background:#f7f9fb}h1,h2{line-height:1.2}h2{margin-top:32px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;border:1px solid #ccd6df;padding:16px;max-height:340px;overflow:auto}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;border-bottom:1px solid #d5dfe6;padding:8px;overflow-wrap:anywhere}.failed{color:#a32120;font-weight:bold}.passed{color:#165834}a{color:#164f88}li{margin-bottom:10px}</style>',
        '<title>WHISPER retained run report</title></head><body><h1>WHISPER retained run report</h1>',
        '<p>Hash-bound consistency evidence, not an authenticity signature or engineering qualification.</p>',
        '<p><strong>Execution:</strong> '+esc(report['execution_state'])+' | <strong>Integrity:</strong> passed | <strong>Numerical:</strong> <span class="'+('passed' if report['numerical']=='passed' else 'failed')+'">'+esc(report['numerical'])+'</span> | <strong>Physical:</strong> not_assessed.</p>',
        '<p>Values may be provisional even when numerical gates pass. Missing data is not zero.</p>',
        '<p><a href="report.json">Machine report</a> | <a href="coefficients.csv">Coefficient CSV</a> | <a href="convergence.csv">Convergence CSV</a> | <a href="gates.csv">Gate CSV</a></p>',
        '<h2>Case conventions and reference quantities</h2><pre>'+esc(json.dumps(context,indent=2))+'</pre>',
        '<h2>Assessment criteria</h2><pre>'+esc(json.dumps(report['criteria'],indent=2))+'</pre>',
        '<h2>Coefficients (dimensionless)</h2><table><tr><th>Quantity</th><th>Value</th></tr>']
    for name in _COEFFICIENTS:
        value=None if coefficients is None else coefficients.get(name)
        parts.append('<tr><td>'+name.replace('_',' ')+'</td><td>'+('Unavailable' if value is None else esc(_number(value)))+'</td></tr>')
    parts.append('</table>')
    if chart is None:parts.append('<p>No admitted convergence series is available.</p>')
    else:parts.append('<p>Convergence CSV contains '+esc(chart['display_count'])+' display rows from '+esc(chart['original_count'])+' original rows. Sampled: '+esc(chart['sampled'])+'. '+esc(chart['sampling'])+'.</p>')
    parts.append('<h2>Numerical gates</h2><ol start="0">')
    for gate in gates:parts.append('<li>'+esc(gate.get('name'))+': '+esc(gate['passed'])+'; measured '+esc(gate.get('measured'))+'; '+esc(gate.get('criterion'))+'; '+esc(gate.get('message'))+'</li>')
    parts.append('</ol><h2>Warnings and limitations</h2>')
    for warning in report.get('warnings',[])+report.get('limitations',[]):parts.append('<p>'+esc(warning)+'</p>')
    parts.append('<h2>Retained diagnostic tails</h2>')
    for channel in ('stdout','stderr'):
        log=report.get('log_tails',{}).get(channel)
        if log is None:parts.append('<p>'+channel+': unavailable.</p>');continue
        parts.append('<p>'+channel+': '+esc(log['total_bytes'])+' total bytes; tail truncated: '+esc(log['truncated'])+'.</p><pre>'+esc(log['text'])+'</pre>')
    parts.append('<p>The source directory preserves evidence bytes for independent replay. Arbitrary source files are not endorsed for opening or execution; no source markup is embedded.</p></body></html>')
    html_raw='\n'.join(parts).encode()
    if len(html_raw)>MAX_HTML_BYTES:raise ValueError('Derived HTML exceeds its byte budget.')
    derived={'index.html':html_raw,'report.json':report_raw,
        'coefficients.csv':_csv(_COEFFICIENTS,coefficient_rows),
        'convergence.csv':_csv(_SERIES,rows),
        'gates.csv':_csv(('gate_index','passed','measured_number'),gate_rows)}
    if sum(map(len,derived.values()))>MAX_DERIVED_BYTES:raise ValueError('Derived output exceeds its total budget.')
    return derived


def _summary(destination,receipt,raw):
    return ExportReceipt(destination=str(destination),receipt_sha256=_sha(raw),source_sha256=receipt.source_sha256,
        source_file_count=receipt.source_file_count,source_bytes=receipt.source_bytes,
        derived_file_count=receipt.derived_file_count+1,derived_bytes=receipt.derived_bytes_without_receipt+len(raw),
        numerical=receipt.numerical)


def _local_path(value):
    import os
    raw=os.fspath(value)
    if not isinstance(raw,str) or not raw or len(raw)>32767 or '\x00' in raw:
        raise ValueError('Export paths must be bounded local path strings.')
    windows=PureWindowsPath(raw);path=Path(raw)
    if (raw.startswith(('//','\\\\')) or '..' in path.parts or '..' in windows.parts
            or windows.drive.startswith('\\') or (windows.drive and os.name!='nt')
            or not path.is_absolute()):
        raise ValueError('Export requires absolute local paths without traversal, UNC or device namespaces.')
    if os.name=='nt' and any(PureWindowsPath(part).is_reserved() for part in windows.parts[1:]):
        raise ValueError('Reserved Windows device paths are unsupported.')
    return path.absolute()


def _reject_staging_name(path):
    if path.name.casefold().startswith('.whisper-export-'):
        raise ValueError('Private export staging names are not published bundles.')


def _source_guard(source,request,owner_identity,checkpoint):
    checkpoint()
    owner=source/'owner.json'
    info=owner.lstat()
    if (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns)!=owner_identity:
        raise ValueError('Owned termination identity changed during export capture.')
    # Owner first: never inspect execution outputs after owner substitution.
    if _sha(_read(owner,16384))!=request.expected_owner_sha256:
        raise ValueError('Owned termination changed during export capture.')
    for name,pin in (('request.json',request.expected_request_sha256),
                     ('admission.json',request.expected_admission_sha256),
                     ('project.json',request.expected_project_revision[7:]),
                     ('run/execution.json',request.expected_execution_sha256)):
        if _sha(_read(source/name,MAX_RECEIPT_BYTES))!=pin:
            raise ValueError('Saved source pins changed during export capture.')


def export_retained_run(job_directory,destination,request,checkpoint=lambda:None):
    """Publish a fresh local bundle; publication is the noncancellable commit point."""
    request=ExportRequest.model_validate(request)
    source,destination=_local_path(job_directory),_local_path(destination)
    _reject_staging_name(destination)
    if source==destination or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('Export destination must be outside the source evidence tree.')
    _no_link_path(source);_no_link_path(destination.parent)
    if destination.exists() or destination.is_symlink():raise FileExistsError('Export destination already exists.')
    checkpoint();initial=_review(source,request,checkpoint)
    owner_info=(source/'owner.json').lstat()
    owner_identity=(owner_info.st_dev,owner_info.st_ino,owner_info.st_size,owner_info.st_mtime_ns)
    guard=lambda:_source_guard(source,request,owner_identity,checkpoint)
    guard()
    stage=Path(tempfile.mkdtemp(prefix='.whisper-export-',dir=destination.parent))
    try:
        captured=stage/'source';captured.mkdir()
        hashes=capture_job_snapshot(source,captured,guard)
        if _canonical_hash(hashes)!=request.expected_source_sha256:
            raise ValueError('Source changed before export capture.')
        report=_review(captured,request,checkpoint)
        if report!=initial:raise ValueError('Source assessment changed during capture.')
        derived=_render(captured,report)
        files={'source/'+name:digest for name,digest in hashes.items()}
        for name,raw in derived.items():
            checkpoint();(stage/name).write_bytes(raw);files[name]=_sha(raw)
        receipt=_BundleReceipt(producer_version=__version__,request=request,source_sha256=report['source_sha256'],
            files=files,source_file_count=len(hashes),source_bytes=sum((captured/name).stat().st_size for name in hashes),
            derived_file_count=len(derived),derived_bytes_without_receipt=sum(map(len,derived.values())),
            numerical=report['numerical'],limitations=['Hashes establish consistency, not authenticity.',
                'Owned-job layout only; standalone canonical run layout is unsupported.',
                'Numerical results are not physical or engineering qualification.'])
        raw=_encoded(receipt.model_dump(mode='json'))
        if len(raw)>MAX_RECEIPT_BYTES or receipt.derived_bytes_without_receipt+len(raw)>MAX_DERIVED_BYTES:
            raise ValueError('Export receipt or total derived bytes exceed their budget.')
        (stage/'receipt.json').write_bytes(raw)
        summary=_summary(destination,receipt,raw)
        # Final bounded hash capture checks the whole original source after all
        # cancellable generation. No callback runs between this check and commit.
        with tempfile.TemporaryDirectory(prefix='whisper-export-recheck-') as check_root:
            final_hashes=capture_job_snapshot(source,Path(check_root),guard)
        if final_hashes!=hashes:raise ValueError('Source changed before export publication.')
        _publish_no_replace(stage,destination)
        return summary  # Never call a cancellation checkpoint after publication.
    finally:
        shutil.rmtree(stage,ignore_errors=True)


def inspect_exported_run(directory,expected_receipt_sha256=None,checkpoint=lambda:None):
    """Independently replay the bundled source; cached derived reports are not authority."""
    root=_local_path(directory);_reject_staging_name(root);_no_link_path(root)
    expected=set(_DERIVED)|{'receipt.json','source'};seen=set()
    import os
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name not in expected:raise ValueError('Unexpected export bundle member.')
            seen.add(entry.name)
    if seen!=expected:raise ValueError('Incomplete export bundle.')
    raw=_read(root/'receipt.json',MAX_RECEIPT_BYTES)
    if expected_receipt_sha256 is not None and _sha(raw)!=expected_receipt_sha256:
        raise ValueError('Export receipt differs from supplied pin.')
    receipt=_BundleReceipt.model_validate_json(raw)
    if receipt.source_sha256!=receipt.request.expected_source_sha256:
        raise ValueError('Export source identity differs from saved assessment.')
    initial=_review(root/'source',receipt.request,checkpoint)
    owner_info=(root/'source/owner.json').lstat()
    identity=(owner_info.st_dev,owner_info.st_ino,owner_info.st_size,owner_info.st_mtime_ns)
    guard=lambda:_source_guard(root/'source',receipt.request,identity,checkpoint)
    with tempfile.TemporaryDirectory(prefix='whisper-export-replay-') as temporary:
        captured=Path(temporary)
        hashes=capture_job_snapshot(root/'source',captured,guard)
        if _canonical_hash(hashes)!=receipt.request.expected_source_sha256:
            raise ValueError('Bundled source changed during replay capture.')
        report=_review(captured,receipt.request,checkpoint)
        if report!=initial:raise ValueError('Bundled assessment changed during capture.')
        derived=_render(captured,report)
        source_bytes=sum((captured/name).stat().st_size for name in hashes)
    files={'source/'+name:digest for name,digest in report['source_files'].items()}
    for name,expected_raw in derived.items():
        checkpoint();actual=_read(root/name,MAX_HTML_BYTES if name=='index.html' else MAX_REPORT_BYTES if name=='report.json' else MAX_CSV_BYTES)
        if actual!=expected_raw:raise ValueError('Derived export bytes do not replay from source.')
        files[name]=_sha(actual)
    if (files!=receipt.files or len(files)>261 or receipt.source_file_count!=len(report['source_files'])
            or receipt.source_bytes!=source_bytes or receipt.derived_file_count!=len(derived)
            or receipt.derived_bytes_without_receipt!=sum(map(len,derived.values()))
            or receipt.numerical!=report['numerical'] or len(raw)+sum(map(len,derived.values()))>MAX_DERIVED_BYTES):
        raise ValueError('Export receipt inventory/counts do not replay.')
    with tempfile.TemporaryDirectory(prefix='whisper-export-replay-check-') as check_root:
        final_hashes=capture_job_snapshot(root/'source',Path(check_root),guard)
    if final_hashes!=hashes:
        raise ValueError('Bundled source changed before replay completed.')
    final_members=set()
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name not in expected:raise ValueError('Export inventory changed during replay.')
            final_members.add(entry.name)
    if final_members!=expected or _read(root/'receipt.json',MAX_RECEIPT_BYTES)!=raw:
        raise ValueError('Export receipt or inventory changed during replay.')
    for name,expected_raw in derived.items():
        if _read(root/name,MAX_HTML_BYTES)!=expected_raw:
            raise ValueError('Derived export changed during replay.')
    return {'receipt':_summary(root,receipt,raw).model_dump(mode='json'),'report':report,
            'receipt_binding':'external_receipt_pin_matched' if expected_receipt_sha256 is not None else 'self_consistency_only',
            'scope':'bounded owned-job consistency replay; no authenticity signature or physical validation'}
