"""Bounded, portable Slipstream evidence; importing never queues a run."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import zipfile
from whisper.project_bundles import _name
from whisper.service import write_json
from .evidence import MAX_BYTES, MAX_FILES, files, review, seal


def export_evidence(root,output):
    root,output=Path(root).resolve(),Path(output).resolve()
    if output.exists() or output.is_relative_to(root): raise ValueError('Choose a fresh archive outside the evidence folder.')
    report=review(root)
    if report['integrity']!='passed': raise ValueError('Evidence changed; export is blocked.')
    rows=files(root)
    if 'whisper-bundle.json' in rows: raise ValueError('Reserved bundle receipt name.')
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.whisper-slipstream-',dir=output.parent);os.close(fd)
    try:
        with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for entry,sha in rows.items():
                _name(entry);source=root/entry;size=source.stat().st_size;digest=hashlib.sha256();written=0
                with source.open('rb') as src,archive.open(entry,'w') as dst:
                    while chunk:=src.read(1024**2):
                        written+=len(chunk)
                        if written>size: raise ValueError('Evidence changed during export.')
                        digest.update(chunk);dst.write(chunk)
                if written!=size or digest.hexdigest()!=sha: raise ValueError('Evidence changed during export.')
            archive.writestr('whisper-bundle.json',json.dumps({'format':'whisper-slipstream-bundle','schema_version':'1.0','files':rows}))
        with Path(name).open('rb') as src,output.open('xb') as dst:
            try: shutil.copyfileobj(src,dst)
            except BaseException: output.unlink(missing_ok=True);raise
    finally: Path(name).unlink(missing_ok=True)
    return output


def import_evidence(bundle,output):
    output=Path(output).resolve()
    if output.exists(): raise ValueError('Choose a fresh evidence folder; import never enters the live run store.')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.whisper-slipstream-import-',dir=output.parent))
    try:
        with zipfile.ZipFile(bundle) as archive:
            infos=archive.infolist();names=[i.filename for i in infos]
            if len(infos)>MAX_FILES+1 or len(set(n.casefold() for n in names))!=len(names) or names.count('whisper-bundle.json')!=1:
                raise ValueError('Duplicate, missing or excessive bundle entries.')
            total=0
            for info in infos:
                _name(info.filename);total+=info.file_size
                mode=stat.S_IFMT(info.external_attr>>16)
                if info.is_dir() or info.flag_bits&1 or mode not in (0,stat.S_IFREG): raise ValueError('Nonregular archive entry.')
            if total>MAX_BYTES or archive.getinfo('whisper-bundle.json').file_size>8*1024**2:
                raise ValueError('Archive byte limit exceeded.')
            receipt=json.loads(archive.read('whisper-bundle.json'))
            expected=receipt['files']
            if (receipt.get('format')!='whisper-slipstream-bundle' or receipt.get('schema_version')!='1.0'
                    or set(expected)|{'whisper-bundle.json'}!=set(names)):
                raise ValueError('Archive inventory mismatch.')
            for name,sha in expected.items():
                target=stage/name;target.parent.mkdir(parents=True,exist_ok=True)
                digest=hashlib.sha256();written=0;limit=archive.getinfo(name).file_size
                with archive.open(name) as src,target.open('xb') as dst:
                    while chunk:=src.read(1024**2):
                        written+=len(chunk)
                        if written>limit: raise ValueError('Expanded archive exceeds its declared size.')
                        digest.update(chunk);dst.write(chunk)
                if written!=limit or digest.hexdigest()!=sha: raise ValueError('Archive checksum mismatch.')
        if review(stage)['integrity']!='passed': raise ValueError('Imported raw evidence failed review.')
        if output.exists(): raise ValueError('Import output appeared during extraction.')
        stage.rename(output)
    except (zipfile.BadZipFile,KeyError,TypeError) as exc:
        shutil.rmtree(stage,ignore_errors=True);raise ValueError('Invalid Slipstream evidence archive: '+str(exc)) from exc
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True);raise
    return output


def capture_existing(source,output):
    """Capture a terminal external Slipstream folder for offline review only."""
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists() or output.is_relative_to(source): raise ValueError('Choose a fresh separate evidence folder.')
    before=files(source)
    state=json.loads((source/'state.json').read_text())
    if state.get('status') not in ('done','error','cancelled'): raise ValueError('Capture requires a terminal external run.')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.whisper-slipstream-capture-',dir=output.parent))
    try:
        shutil.copytree(source,stage,dirs_exist_ok=True,symlinks=True)
        if files(stage)!=before: raise ValueError('External run changed during capture.')
        if not (stage/'whisper-evidence.json').exists():
            inputs=stage/'whisper-inputs';inputs.mkdir(exist_ok=True)
            write_json(inputs/'request.json',{'config':json.loads((stage/'config.json').read_text()),'external_capture':True})
            receipt=seal(stage,state,[],{'source':'external Slipstream run; runtime identities unavailable'},upstream_commit=None)
            receipt['frame']='External Slipstream frame/producer unverified; no PRISM conversion.'
            write_json(stage/'whisper-evidence.json',receipt)
        if review(stage)['integrity']!='passed': raise ValueError('Captured raw evidence failed review.')
        if output.exists(): raise ValueError('Capture output appeared during copy.')
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True);raise
    return output
