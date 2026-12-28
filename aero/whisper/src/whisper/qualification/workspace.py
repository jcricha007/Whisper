"""Persistent desktop/CLI workspace retaining sealed qualification captures."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from whisper.service import write_json
from whisper.execution_campaign import _campaign_lock
from .capture import check_cancel, copy_file, digest, fresh, local, read_json, verify, verify_benchmark
from .review import review_run
from .study import review_study

NAME=re.compile(r'[a-z][a-z0-9-]{0,47}\Z')
KINDS={'benchmark','run','three-grid-study','reference-comparison','campaign-comparison',
       'supersonic-wedge-package','supersonic-wedge-run'}


def _summarize(state):
    statuses=[item['status'] for item in state['items']]
    state['status']=('failed' if any(value=='failed' for value in statuses) else
                     'ready' if all(value=='passed' for value in statuses) else 'pending')
    return state


def _state(root):
    value=read_json(local(root,'workspace.json'))
    if (not isinstance(value,dict) or set(value)!={'format','schema_version','status','revision','items'}
            or value.get('format')!='whisper-qualification-workspace'
            or value.get('schema_version')!='1.0' or type(value.get('revision')) is not int
            or value['revision']<0 or value.get('status') not in {'ready','pending','failed'}
            or not isinstance(value.get('items'),list)):
        raise ValueError('Invalid qualification workspace state.')
    return value


def create_workspace(output):
    output=Path(output).absolute()
    if any(path.is_symlink() for path in (output,*output.parents)):
        raise ValueError('Symlink workspace output or parent is not admitted.')
    root=fresh(output)
    state={'format':'whisper-qualification-workspace','schema_version':'1.0',
           'status':'ready','revision':0,'items':[]}
    write_json(root/'workspace.json',state)
    return state


def _validate_item(item):
    if (not isinstance(item,dict) or set(item)!={'name','kind','status','attempts','latest_attempt',
            'receipt_sha256','summary','error'} or not isinstance(item.get('name'),str)
            or not NAME.fullmatch(item['name']) or item.get('kind') not in KINDS|{None}
            or item.get('status') not in {'running','passed','failed'}
            or type(item.get('attempts')) is not int or item['attempts']<1
            or item.get('latest_attempt')!=f"imports/{item['name']}/attempt-{item['attempts']:03d}"
            or (item.get('receipt_sha256') is not None and not isinstance(item['receipt_sha256'],str))
            or (item.get('summary') is not None and not isinstance(item['summary'],dict))
            or (item.get('error') is not None and not isinstance(item['error'],str))):
        raise ValueError('Malformed workspace item state.')


def _inspect(capture,kind):
    if kind in {'supersonic-wedge-package','supersonic-wedge-run'}:
        from whisper.wedge import inspect_wedge
        return inspect_wedge(capture)
    if kind=='run': return review_run(capture)
    if kind=='three-grid-study':
        if (capture/'campaign-link.json').exists():
            from .campaign_study import review_campaign_study
            return review_campaign_study(capture)
        return review_study(capture)
    if kind in {'reference-comparison','campaign-comparison'}:
        return {'report':read_json(capture/'report.json'),
                'verification_scope':'sealed bytes only; source run/campaign and benchmark required for recomputation',
                'physical_validation':'not_assessed'}
    definition=read_json(capture/'benchmark.json')
    from .catalog import catalog
    names=[name for name,value in catalog().items() if value==definition]
    if len(names)!=1:raise ValueError('Captured benchmark differs from the reviewed catalog.')
    verify_benchmark(capture,names[0])
    return {'kind':'benchmark','integrity':'passed','physical_validation':'not_assessed'}


def workspace_status(root):
    root=Path(root).absolute();state=_state(root)
    names=[]
    for item in state['items']:
        _validate_item(item);names.append(item['name'])
        if item['status']=='passed':
            capture=local(root,item['latest_attempt']+'/artifact')
            receipt=verify(capture,item['kind'])
            if digest(capture/'receipt.json')!=item['receipt_sha256']:
                raise ValueError('Workspace artifact receipt changed: '+item['name'])
            if _inspect(capture,item['kind'])!=item['summary']:
                raise ValueError('Workspace artifact review changed: '+item['name'])
    if len(names)!=len(set(names)):
        raise ValueError('Workspace item names must be unique.')
    expected=_summarize(state.copy())['status']
    if state['status']!=expected:
        raise ValueError('Workspace summary differs from item lifecycle state.')
    return state


def _copy_capture(source,destination,cancel):
    shutil.copytree(source,destination,symlinks=True,
        copy_function=lambda src,dst:copy_file(Path(src),Path(dst),cancel))


def _import_workspace_artifact_unlocked(root,source,name,*,cancel=None,retry=False):
    root=Path(root).absolute();source=Path(source).absolute()
    state=workspace_status(root)
    if not isinstance(name,str) or not NAME.fullmatch(name): raise ValueError('Workspace item name must be a lowercase slug.')
    if (root.resolve()==source.resolve() or root.resolve().is_relative_to(source.resolve())
            or source.resolve().is_relative_to(root.resolve())):
        raise ValueError('Workspace and source capture must not overlap.')
    source_receipt=verify(source);kind=source_receipt['kind']
    if kind not in KINDS: raise ValueError('Unsupported workspace capture kind: '+kind)
    item=next((row for row in state['items'] if row['name']==name),None)
    if item is None:
        if retry: raise ValueError('Cannot retry an unknown workspace item.')
        item={'name':name,'kind':None,'status':'failed','attempts':0,'latest_attempt':None,
              'receipt_sha256':None,'summary':None,'error':'not started'}
        state['items'].append(item)
    elif not retry:
        raise ValueError('Workspace item already exists; use explicit retry after failure.')
    elif item['status']!='failed':
        raise ValueError('Only a failed workspace item can be retried.')
    elif item['kind']!=kind:
        raise ValueError('Workspace retry capture kind differs from the original item.')
    item['attempts']+=1;relative=f"imports/{name}/attempt-{item['attempts']:03d}"
    item.update(kind=kind,status='running',latest_attempt=relative,receipt_sha256=None,summary=None,error=None)
    state['revision']+=1;write_json(root/'workspace.json',_summarize(state))
    try:
        attempt=local(root,relative);attempt.mkdir(parents=True)
        check_cancel(cancel);_copy_capture(source,attempt/'artifact',cancel)
        copied=verify(attempt/'artifact',kind)
        if copied!=source_receipt or digest(attempt/'artifact/receipt.json')!=digest(source/'receipt.json'):
            raise ValueError('Source capture changed during workspace import.')
        summary=_inspect(attempt/'artifact',kind)
        item.update(status='passed',receipt_sha256=digest(attempt/'artifact/receipt.json'),summary=summary)
    except Exception as exc:
        item.update(status='failed',error=type(exc).__name__+': '+str(exc))
    state['revision']+=1;write_json(root/'workspace.json',_summarize(state))
    return workspace_status(root) if item['status']=='passed' else _summarize(state)


def import_workspace_artifact(root,source,name,*,cancel=None,retry=False):
    root=Path(root).absolute()
    _state(root)
    local(root,'.lifecycle.lock')  # Reject a substituted symlink before the lock opens.
    with _campaign_lock(root, cancel=cancel):
        return _import_workspace_artifact_unlocked(root,source,name,cancel=cancel,retry=retry)


def recover_workspace(root, *, cancel=None):
    root=Path(root).absolute()
    _state(root)
    local(root,'.lifecycle.lock')  # Reject a substituted symlink before the lock opens.
    with _campaign_lock(root, cancel=cancel):
        state=workspace_status(root);changed=False
        for item in state['items']:
            if item['status']=='running':
                item.update(status='failed',error='Interrupted import recovered; partial attempt retained.')
                changed=True
        if changed:
            state['revision']+=1;write_json(root/'workspace.json',_summarize(state))
        return _summarize(state)


def retry_workspace_artifact(root,source,name,*,cancel=None):
    return import_workspace_artifact(root,source,name,cancel=cancel,retry=True)
