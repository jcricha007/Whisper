"""Runtime capture/bootstrap tests use synthetic bytes, never Gmsh or processes."""
from io import BytesIO
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import pytest
from whisper import mesh_runtime as runtime


@pytest.fixture
def staged(tmp_path, monkeypatch):
    base=tmp_path/'python'; prefix=tmp_path/'venv'; site=prefix/'Lib'/'site-packages'
    files={base/'python.exe':b'python',base/'python312.dll':b'dll',base/'Lib'/'os.py':b'# os',
           base/'DLLs'/'_hashlib.pyd':b'native',prefix/'Scripts'/'python.exe':b'redirector',
           prefix/'pyvenv.cfg':b'include-system-site-packages = false\n',
           site/'gmsh.py':b'# gmsh',prefix/'Lib'/'gmsh-4.15.dll':b'gmshdll',
           site/'numpy'/'__init__.py':b'# numpy',site/'numpy.libs'/'blas.dll':b'blas'}
    whisper=tmp_path/'source'/'whisper'
    for name in runtime.WORKER_FILES:files[whisper/name]=b'# reviewed worker\n'
    files[whisper/'__init__.py']=b'__version__ = \"0.15.0\"\n'
    for package in ('gmsh','numpy'):
        version = '4.15.2' if package == 'gmsh' else '2.3.5'
        files[site/(package+'-1.0.dist-info')/'METADATA']=f'Name: {package}\nVersion: {version}\n'.encode()
    for path,data in files.items():path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    root=tmp_path/'capsule';(root/'inputs').mkdir(parents=True);(root/'outputs').mkdir()
    (root/'inputs'/'source.step').write_bytes(b'captured step')
    (root/'request.json').write_text(json.dumps(dict(protocol=1,operation='measure_step',job_id='job',settings=None)))
    (root/'admission.json').write_text('{}')
    layout=dict(executable=prefix/'Scripts'/'python.exe',prefix=prefix,base=base,site=site,
                gmsh_dll=prefix/'Lib'/'gmsh-4.15.dll',whisper=whisper)
    monkeypatch.setattr(runtime,'_layout',lambda:layout)
    import whisper.mesh_capsule
    monkeypatch.setattr(whisper.mesh_capsule,'verify_mesh',lambda *a,**k:True)
    return root,layout


def test_capture_and_recheck(staged):
    root,layout=staged
    plan=runtime.prepare_mesh_runtime(root)
    assert plan.root==str(root) and plan.executable==str(layout['executable'])
    assert runtime.verify_mesh_runtime(root)
    record=json.loads((root/'runtime.json').read_bytes())
    assert all('_payload' in p['path'] for p in record['files'] if 'numpy' in p['path'] or 'gmsh' in p['path'])
    assert not any(p['path'].endswith('.pyc') for p in record['files'] if '_payload' in p['path'])
    with pytest.raises(ValueError,match='overwrite'):runtime.prepare_mesh_runtime(root)


@pytest.mark.parametrize('target',['stdlib_new','payload_new','payload_change','input_change'])
def test_inventory_or_pin_change_refused(staged,target):
    root,layout=staged;runtime.prepare_mesh_runtime(root)
    path={'stdlib_new':layout['base']/'Lib'/'intruder.py','payload_new':root/'_payload'/'extra.py',
          'payload_change':root/'_payload'/'Lib'/'site-packages'/'gmsh.py','input_change':root/'inputs'/'source.step'}[target]
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):runtime.verify_mesh_runtime(root)


def test_no_bytecode_or_site_hooks_copied(staged):
    root,layout=staged
    (layout['site']/'numpy'/'hook.pth').write_bytes(b'import surprise')
    (layout['site']/'numpy'/'__pycache__').mkdir()
    (layout['site']/'numpy'/'__pycache__'/'mod.pyc').write_bytes(b'bytecode')
    runtime.prepare_mesh_runtime(root)
    assert not list((root/'_payload').rglob('*.pth'))
    assert not list((root/'_payload').rglob('*.pyc'))


def test_unsafe_symlink_refused(staged):
    root,layout=staged
    link=layout['site']/'numpy'/'unexpected.py'
    try:link.symlink_to(layout['site']/'gmsh.py')
    except OSError:pytest.skip('Symlinks unavailable')
    with pytest.raises(ValueError,match='links'):runtime.prepare_mesh_runtime(root)


def _bootstrap(root,monkeypatch,go=b'GO\n'):
    spec=importlib.util.spec_from_file_location('mesh_bootstrap_test',root/'bootstrap.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.chdir(root)
    (root/'_runtime'/'home').mkdir(parents=True)
    (root/'_runtime'/'temp').mkdir()
    fake=SimpleNamespace(flags=SimpleNamespace(isolated=1,no_site=1),dont_write_bytecode=True,
        stdin=SimpleNamespace(buffer=BytesIO(go)),stderr=sys.stderr,path=[],modules=sys.modules)
    monkeypatch.setattr(module,'sys',fake)
    monkeypatch.setattr(module,'_admit_gmsh',lambda roots:None)
    # These placeholders ensure the bootstrap never imports actual worker/native code.
    worker=ModuleType('whisper.workbench.cfd_mesh3d')
    worker.Mesh3dSettings=lambda **k:k
    worker.generate_step_mesh=lambda *a,**k:pytest.fail('Measurement must not mesh')
    worker.step_reference_length=lambda source,**kwargs: 3.25 if source==root/'inputs'/'source.step' else pytest.fail('Wrong source')
    monkeypatch.setitem(sys.modules,'whisper.workbench.cfd_mesh3d',worker)
    monkeypatch.setitem(sys.modules,'whisper',sys.modules['whisper'])
    monkeypatch.setitem(sys.modules,'whisper.workbench',sys.modules['whisper.workbench'])
    return module


def test_bootstrap_requires_go_before_worker(staged,monkeypatch,capsys):
    root,_=staged;plan=runtime.prepare_mesh_runtime(root)
    module=_bootstrap(root,monkeypatch,b'NO\n')
    with pytest.raises(ValueError,match='authorization'):module.main()
    line=json.loads(capsys.readouterr().out)
    assert set(line)=={'protocol','pid','gate_sha256'} and line['gate_sha256']==plan.gate_sha256
    assert not (root/'outputs'/'result.json').exists()


def test_fixed_bootstrap_measurement_dispatch(staged,monkeypatch,capsys):
    root,_=staged;runtime.prepare_mesh_runtime(root)
    module=_bootstrap(root,monkeypatch)
    assert module.main()==0
    report=json.loads((root/'outputs'/'result.json').read_bytes())
    assert report['payload']==dict(reference_length_m=3.25,definition='max_bbox_extent',units='m')
    assert report['operation']=='measure_step'
    assert len(capsys.readouterr().out.splitlines())==1


def test_gate_tamper_refuses_before_ready(staged,monkeypatch,capsys):
    root,_=staged;runtime.prepare_mesh_runtime(root)
    module=_bootstrap(root,monkeypatch)
    (root/'gate.json').write_text('{}')
    with pytest.raises(ValueError,match='Gate changed'):module.main()
    assert not capsys.readouterr().out


def test_mesh_threads_preserved(staged):
    root,_=staged
    (root/'request.json').write_text(json.dumps(dict(protocol=1,operation='mesh3d',job_id='job',settings={'threads':8})))
    assert runtime.prepare_mesh_runtime(root).threads==8


def test_runtime_platform_inventory_refuses_new_dll(staged):
    root,layout=staged;runtime.prepare_mesh_runtime(root)
    (layout['base']/'extra.dll').write_bytes(b'new loader candidate')
    with pytest.raises(ValueError,match='inventory'):runtime.verify_mesh_runtime(root)


@pytest.mark.parametrize('installed',[False,True])
def test_real_worker_closure_source_and_installed_shape(tmp_path,monkeypatch,installed):
    """Exact worker sources load without package init, Gmsh/NumPy/PRISM imports."""
    import shutil
    actual=Path(runtime.__file__).parent
    parent=tmp_path/('Lib/site-packages' if installed else 'src')
    captured=parent/'whisper'
    for relative in runtime.WORKER_FILES:
        target=captured/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(actual/relative,target)
    # Poison package initialization proves the documented fixed namespace route.
    (captured/'__init__.py').write_text("raise RuntimeError('Unrelated package initializer must not execute')")
    for name,path in (('whisper',captured),('whisper.workbench',captured/'workbench')):
        package=ModuleType(name);package.__path__=[str(path)];monkeypatch.setitem(sys.modules,name,package)
    for relative in runtime.WORKER_FILES:
        name='whisper.'+relative[:-3].replace('/','.')
        monkeypatch.setitem(sys.modules,name,sys.modules.get(name,ModuleType(name)))
        monkeypatch.delitem(sys.modules,name)
    import importlib
    worker=importlib.import_module('whisper.workbench.cfd_mesh3d')
    capacity=importlib.import_module('whisper.capacity')
    assert Path(capacity.__file__) == captured/'capacity.py'
    assert worker.Mesh3dSettings().threads==1
    assert worker.domain_bounds((0,0,0,2,3,4),worker.Mesh3dSettings())[1]==4
    calls=[]
    gmsh=SimpleNamespace(isInitialized=lambda:False,initialize=lambda *a,**k:calls.append((a,k)),
        finalize=lambda:None,option=SimpleNamespace(setString=lambda *a:None),
        model=SimpleNamespace(occ=SimpleNamespace(importShapes=lambda *a,**k:[(3,1)],synchronize=lambda:None),
                              getBoundingBox=lambda *a:(0,0,0,2,3,4)))
    monkeypatch.setitem(sys.modules,'gmsh',gmsh)
    assert worker.step_reference_length(tmp_path/'captured.step',read_config_files=False)==4
    assert calls==[(([],),dict(readConfigFiles=False,interruptible=False))]
    calls.clear()
    assert worker.step_reference_length(tmp_path/'captured.step')==4
    assert calls==[((),dict(interruptible=False))]
    with pytest.raises(ValueError,match='boolean'):
        worker.step_reference_length(tmp_path/'captured.step',read_config_files='false')


def test_factory_is_not_runtime_discovery_or_execution(staged,monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('No process launch'))
    monkeypatch.setitem(sys.modules,'gmsh',None)
    monkeypatch.setitem(sys.modules,'numpy',None)
    root,_=staged
    runtime.prepare_mesh_runtime(root)
    assert runtime.verify_mesh_runtime(root)


def test_version_metadata_wrong_identity_refused(staged):
    root,layout=staged
    (layout['site']/'gmsh-1.0.dist-info'/'METADATA').write_text('Name: arbitrary\nVersion: 1\n')
    with pytest.raises(ValueError,match='metadata'):runtime.prepare_mesh_runtime(root)


def test_cancel_capture_keeps_partial_no_launch_or_overwrite(staged):
    root,_=staged
    calls=0
    def cancel():
        nonlocal calls
        calls+=1
        if calls==8:raise InterruptedError('cancel')
    with pytest.raises(InterruptedError):runtime.prepare_mesh_runtime(root,checkpoint=cancel)
    assert not (root/'bootstrap.py').exists()
    assert not (root/'outputs'/'result.json').exists()


def test_bootstrap_runtime_change_before_go_refuses(staged,monkeypatch,capsys):
    root,_=staged;runtime.prepare_mesh_runtime(root)
    module=_bootstrap(root,monkeypatch)
    (root/'_payload'/'Lib'/'site-packages'/'gmsh.py').write_bytes(b'changed')
    with pytest.raises(ValueError,match='runtime changed'):module.main()
    assert json.loads(capsys.readouterr().out)['protocol']==1
    assert not (root/'outputs'/'result.json').exists()


def test_interpreter_unsupported_on_non_windows():
    import os
    if os.name=='nt':pytest.skip('Non-Windows refusal test')
    with pytest.raises(ValueError,match='Windows'):runtime._layout()


@pytest.mark.parametrize('mode',['exact','wrong','fallback','preloaded'])
def test_fixed_gmsh_loader_guard_without_native_load(tmp_path,monkeypatch,mode):
    import ctypes
    import ctypes.util
    import importlib
    from whisper import mesh_bootstrap
    site=tmp_path/'Lib'/'site-packages';site.mkdir(parents=True)
    dll=tmp_path/'Lib'/'gmsh-4.15.dll'
    roots={'site':str(site),'gmsh_dll':str(dll)}
    loaded=[]
    loader=lambda path,*a,**k:loaded.append(path) or SimpleNamespace()
    finder=lambda *a:pytest.fail('Fallback must not execute')
    monkeypatch.setattr(ctypes,'CDLL',loader)
    monkeypatch.setattr(ctypes.util,'find_library',finder)
    def importer(name):
        if name=='numpy':return SimpleNamespace(__version__='2.3.5',__file__=str(site/'numpy'/'__init__.py'))
        assert name=='gmsh'
        if mode=='fallback':ctypes.util.find_library('gmsh')
        elif mode!='preloaded':ctypes.CDLL(str(dll if mode=='exact' else tmp_path/'other.dll'))
        return SimpleNamespace(__file__=str(site/'gmsh.py'),__version__='4.15.2')
    monkeypatch.setattr(importlib,'import_module',importer)
    if mode=='exact':
        mesh_bootstrap._admit_gmsh(roots);assert loaded==[str(dll)]
    else:
        with pytest.raises(ValueError):mesh_bootstrap._admit_gmsh(roots)
        assert not loaded
    assert ctypes.CDLL is loader and ctypes.util.find_library is finder


def test_missing_owner_refuses_before_capture(staged,monkeypatch):
    import oxcart_owned_process
    root,_=staged
    monkeypatch.setattr(oxcart_owned_process,'MESH_API_VERSION',99)
    with pytest.raises(RuntimeError):runtime.prepare_mesh_runtime(root)
    assert not (root/'_payload').exists()


def test_metadata_duplicate_and_oversize_refused(staged):
    root,_=staged;runtime.prepare_mesh_runtime(root)
    (root/'runtime.json').write_bytes(b'{"protocol":1,"protocol":1}')
    with pytest.raises(ValueError,match='Duplicate'):runtime.verify_mesh_runtime(root)
    with (root/'runtime.json').open('wb') as stream:stream.truncate(4*1024**2+1)
    with pytest.raises(ValueError,match='bound'):runtime.verify_mesh_runtime(root)


def test_root_budget_enforced_before_copy_write(staged,monkeypatch):
    root,_=staged
    initial=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    monkeypatch.setattr(runtime,'MAX_ROOT_BYTES',initial+10)
    with pytest.raises(ValueError,match='budget'):runtime.prepare_mesh_runtime(root)
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<=initial+10


def test_nonfresh_stage_refuses_before_capture(staged):
    root,_=staged;(root/'outputs'/'old.json').write_text('{}')
    with pytest.raises(ValueError,match='fresh'):runtime.prepare_mesh_runtime(root)
    assert not (root/'_payload').exists()


def test_metadata_windows_line_endings(staged):
    root,layout=staged
    for package in ('gmsh','numpy'):
        path=layout['site']/(package+'-1.0.dist-info')/'METADATA'
        path.write_bytes(path.read_bytes().replace(b'\n',b'\r\n'))
    assert runtime.prepare_mesh_runtime(root).threads==1


def test_fixed_mesh_dispatch_preserves_settings_and_disables_user_config(staged,monkeypatch):
    from dataclasses import asdict
    from whisper.workbench.cfd_mesh3d import Mesh3dSettings
    root,_=staged
    settings=asdict(Mesh3dSettings(threads=8,max_seconds=3600))
    (root/'request.json').write_text(json.dumps(dict(protocol=1,operation='mesh3d',job_id='exact-job',settings=settings)))
    plan=runtime.prepare_mesh_runtime(root);assert plan.threads==8
    module=_bootstrap(root,monkeypatch)
    worker=sys.modules['whisper.workbench.cfd_mesh3d']
    def generate(source,output,options,**kwargs):
        assert source==root/'inputs/source.step' and output==root/'outputs'
        assert options==settings and kwargs['job_id']=='exact-job' and kwargs['read_config_files'] is False
        (output/'mesh.su2').write_bytes(b'synthetic mesh')
        (output/'mesh_metadata.json').write_text('{}')
        return {'status':'completed'}
    worker.generate_step_mesh=generate
    assert module.main()==0
    result=json.loads((root/'outputs'/'result.json').read_bytes())
    assert result['settings']==settings and result['payload']['mesh_path']=='outputs/mesh.su2'


def test_numpy_local_distributor_override_refused(staged):
    root,layout=staged
    (layout['site']/'numpy'/'_distributor_init_local.py').write_text('raise RuntimeError("override")')
    with pytest.raises(ValueError,match='overrides'):runtime.prepare_mesh_runtime(root)
    assert not (root/'_payload').exists()


def test_pythonw_and_alias_entrypoints_refused_before_inventory(tmp_path,monkeypatch):
    from whisper import mesh_runtime as runtime
    for name in ('pythonw.exe','custom-python.exe'):
        executable=tmp_path/name
        with monkeypatch.context() as scoped:
            scoped.setattr(runtime.os,'name','nt')
            scoped.setattr(runtime.sys,'version_info',(3,12,10))
            scoped.setattr(runtime.struct,'calcsize',lambda fmt:8)
            scoped.setattr(runtime,'_local',lambda path:executable)
            with pytest.raises(ValueError,match='python.exe console entrypoint'):
                runtime._layout()


def test_nested_stdlib_zip_data_is_pinned_and_rechecked(staged):
    root,layout=staged
    archive=layout['base']/'Lib'/'test'/'test_importlib'/'resources'/'ziptestdata.zip'
    archive.parent.mkdir(parents=True);archive.write_bytes(b'stdlib fixture data')
    plan=runtime.prepare_mesh_runtime(root)
    assert str(archive) in {pin.path for pin in plan.runtime_files}
    assert runtime.verify_mesh_runtime(root)
    archive.write_bytes(b'changed archive')
    with pytest.raises(ValueError,match='pin'):runtime.verify_mesh_runtime(root)


@pytest.mark.parametrize('location',['base','prefix','executable'])
@pytest.mark.parametrize('filename',['python312.zip','python312._pth'])
def test_actual_startup_overrides_refused(staged,location,filename):
    root,layout=staged
    folder=layout['executable'].parent if location=='executable' else layout[location]
    (folder/filename).write_bytes(b'override')
    with pytest.raises(ValueError,match='startup'):runtime.prepare_mesh_runtime(root)
    assert not (root/'_payload').exists()


def test_direct_factory_warms_owner_before_platform_inventory(staged,monkeypatch):
    root,layout=staged
    original_platform=runtime._platform_files
    original_warm=runtime._warm_owner_runtime
    observed=[]
    def warm():
        original_warm()
        assert 'ctypes.wintypes' in sys.modules
        assert 'oxcart_owned_process.mesh_process' in sys.modules
        # Simulate the new cache produced by a first trusted stdlib import.
        cache=layout['base']/'Lib'/'ctypes'/'__pycache__'/'wintypes.cpython-312.pyc'
        cache.parent.mkdir(parents=True);cache.write_bytes(b'warmed stdlib bytecode')
        observed.append('warm')
    def inventory(value):
        assert observed==['warm']
        observed.append('inventory')
        return original_platform(value)
    monkeypatch.setattr(runtime,'_warm_owner_runtime',warm)
    monkeypatch.setattr(runtime,'_platform_files',inventory)
    plan=runtime.prepare_mesh_runtime(root)
    assert observed==['warm','inventory']
    assert any(pin.path.endswith('wintypes.cpython-312.pyc') for pin in plan.runtime_files)
    monkeypatch.setattr(runtime,'_platform_files',original_platform)
    assert runtime.verify_mesh_runtime(root)
