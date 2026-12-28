"""Raw Slipstream evidence capture and independent, non-executing review.

The stock UI retains upstream result semantics. This review never treats its
`done`, `converged`, mesh-sweep label or reference report as physical validation.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
import shutil
import stat
import tempfile
from pathlib import Path
from whisper.service import write_json
from whisper.validation import sha256_file
from . import UPSTREAM_COMMIT, backend
from .layer_evidence import measured_layers_pass, read_layer_coverage

MAX_FILES=50000
MAX_BYTES=16*1024**3

def files(root):
    root=Path(root)
    if root.is_symlink(): raise ValueError('Evidence cannot contain links.')
    rows={};total=0
    for p in sorted(root.rglob('*')):
        mode=p.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError('Evidence cannot contain links or special files.')
        if p.is_file():
            total+=p.stat().st_size
            if len(rows)>=MAX_FILES or total>MAX_BYTES: raise ValueError('Evidence exceeds file/byte limits.')
            rows[p.relative_to(root).as_posix()]=sha256_file(p)
    return rows

def inventory_raw(root):
    root=Path(root);out={}
    for name in ('case','whisper-inputs','whisper-stages','mesh_import'):
        if (root/name).exists(): out.update({name+'/'+k:v for k,v in files(root/name).items()})
    for name in ('model.stl','config.json'):
        if (root/name).exists(): out[name]=sha256_file(root/name)
    for path in root.glob('viz_*.json'):
        if path.is_file(): out[path.name]=sha256_file(path)
    return out

def seal(root, state, stages, runtime, error=None, *, upstream_commit=UPSTREAM_COMMIT):
    root=Path(root)
    record={'format':'whisper-slipstream-evidence','schema_version':'1.0','run_id':root.name,
        'upstream_commit':upstream_commit,'phase':state.get('status'),'error':error or state.get('error'),
        'runtime':runtime,'stages':stages,'model':state.get('model'),
        'files':inventory_raw(root),'physical_validation':'not_assessed',
        'frame':'Slipstream native: flow +X, up +Z; model scaled, bbox-centred, Rx(roll), Ry(pitch), Rz(-yaw), re-centred; not a PRISM frame conversion'}
    write_json(root/'whisper-evidence.json',record)
    return record

def mesh_checks(text):
    def number(pattern):
        m=re.search(pattern,text,re.I)
        return float(m.group(1).rstrip('.')) if m else None
    regions=number(r'Number of regions:\s*(\d+)')
    volume=number(r'Min volume\s*=\s*([\deE+.-]+)')
    return {'mesh_ok': 'Mesh OK.' in text and not re.search(r'Failed \d+ mesh checks',text),
        'regions':regions,'min_volume_m3':volume,
        'max_non_orthogonality':number(r'Mesh non-orthogonality Max:\s*([\deE+.-]+)'),
        'max_skewness':number(r'Max skewness\s*=\s*([\deE+.-]+)')}

def review(root):
    """Review saved files only; importing this module cannot launch a solver."""
    root=Path(root)
    if root.is_symlink() or (root/'whisper-evidence.json').is_symlink(): raise ValueError('Linked evidence is unsupported.')
    record=json.loads((root/'whisper-evidence.json').read_text())
    if record.get('format')!='whisper-slipstream-evidence' or record.get('schema_version')!='1.0':
        raise ValueError('Unknown Slipstream evidence format.')
    actual=inventory_raw(root)
    missing=[name for name,sha in record['files'].items() if actual.get(name)!=sha]
    # New on-demand files are derived evidence; original captured artifacts remain pinned.
    report={'format':'whisper-slipstream-review','schema_version':'1.0','run_id':record['run_id'],
        'execution':('timed_out' if any(s.get('status')=='timed_out' for s in record['stages']) else record['phase']),'integrity':'failed' if missing else 'passed',
        'modified_or_missing':missing,'derived_files':sorted(set(actual)-set(record['files'])),
        'physical_validation':'not_assessed','numerical_checks':'inconclusive','coefficients':None,
        'frame':record['frame'],'upstream_commit':record['upstream_commit'],'runtime':record['runtime'],
        'quality_gates':[],'limitations':['Preliminary numerical checks do not establish a validated envelope.',
        'Native Slipstream axes, reference areas and attitude signs are preserved; no automatic PRISM conversion.',
        'Powered flow/trim, compressible/transient models and on-demand views retain upstream behavior and need separate qualification.']}
    if missing: return report
    config=json.loads((root/'whisper-inputs/request.json').read_text())['config']
    post=backend('post');case=root/'case';gates=[]
    report['failed_attempts']=[s for s in record['stages'] if s.get('status') not in {'completed'}]
    report['execution_evidence']='owned_captured' if record['runtime'].get('identities') else 'external_unverified'
    def gate(name,passed,measured,criterion):
        gates.append({'name':name,'passed':bool(passed),'measured':measured,'criterion':criterion})
    successful_solver=any(s.get('return_code')==0 and s.get('status')=='completed'
        and re.search(r'(?:^| )(simpleFoam|rhoSimpleFoam|rhoCentralFoam) -parallel(?: |$)',s.get('command','')) for s in record['stages'])
    gate('owned_execution',record['phase']=='done' and successful_solver and bool(record['runtime'].get('identities')),report['execution_evidence'],'Owned successful solver stage with captured runtime identities')
    if (root/'config.json').exists() and json.loads((root/'config.json').read_text())!=config:
        report.update(integrity='failed',numerical_checks='inconclusive');return report
    mesh_text=(case/'log.checkMesh').read_text(errors='replace') if (case/'log.checkMesh').exists() else ''
    mesh=mesh_checks(mesh_text);report['mesh']=mesh
    gate('mesh',mesh['mesh_ok'] and mesh['regions']==1 and mesh['min_volume_m3'] is not None and mesh['min_volume_m3']>0,mesh,'Mesh OK, one fluid region, positive minimum volume')
    gate('mesh_quality',mesh['max_non_orthogonality'] is not None and mesh['max_non_orthogonality']<=65 and mesh['max_skewness'] is not None and mesh['max_skewness']<=4,mesh,'max non-orthogonality <=65 degrees; max skewness <=4')
    requested=backend('foamcase').layer_settings(config)['count']
    try:
        layers=read_layer_coverage(case/'whisper-layer-evidence')
    except (OSError, ValueError):
        layers=None
    if config.get('mesh_from'):
        # Source receipt explicitly copied before reuse; never infer coverage from absence of a log.
        source=root/'whisper-inputs/reused-mesh-evidence.json'
        if source.exists(): layers=json.loads(source.read_text()).get('layer_coverage')
    report['layer_coverage']=layers
    gate('boundary_layers',requested>0 and measured_layers_pass(layers),layers,'Native nSurfaceLayers face counts: model coverage >=70%; measured layers >0. Thickness ratio is not coverage.')
    yplus=post.parse_y_plus(case/'log.yPlus');report['y_plus']=yplus
    relevant=['model']+(['ground'] if config.get('ground_plane') else [])
    gate('wall_y_plus',yplus and all(p in yplus and 30<=yplus[p]['min']<=yplus[p]['max']<=300 for p in relevant),yplus,'All relevant wall min/max within declared conservative wall-function band 30..300')
    coeffs=post.parse_dat(post._latest_dat(case,'forceCoeffs1','coefficient.dat'))
    required=('Time','Cd','Cl','Cs','CmPitch','CmRoll','CmYaw')
    valid=all(n in coeffs and len(coeffs[n])>=40 and all(math.isfinite(float(x)) for x in coeffs[n]) for n in required)
    gate('finite_native_coefficients',valid,{k:len(v) for k,v in coeffs.items()},'At least 40 finite samples of all six native coefficients plus time')
    stability={}
    if valid:
        for name in required[1:]:
            vals=[float(v) for v in coeffs[name][-40:]];mean=sum(vals)/len(vals)
            stability[name]={'range':max(vals)-min(vals),'limit':max(.002,.02*abs(mean))}
    gate('coefficient_stability',valid and all(v['range']<=v['limit'] for v in stability.values()),stability,'All six trailing-40 ranges <=max(0.002, 2% absolute mean)')
    flow_model=config.get('flow_model','incompressible');solver=backend('foamcase').FLOW_SOLVER[flow_model]
    log=(case/('log.'+solver)).read_text(errors='replace') if (case/('log.'+solver)).exists() else ''
    residuals={}
    for name,value in re.findall(r'Solving for (\w+), Initial residual = ([^,\s]+)',log):
        try:parsed=float(value)
        except ValueError:parsed=float('nan')
        residuals.setdefault(name,[]).append(parsed)
    active=('p','Ux','Uy','Uz','k','omega')
    if flow_model=='transonic': active=active+('h',)
    measured={n:max(residuals[n][-40:]) for n in active if len(residuals.get(n,[]))>=40}
    finite=all(math.isfinite(x) for n in active for x in residuals.get(n,[])[-40:])
    gate('steady_residuals',flow_model!='supersonic' and finite and len(measured)==len(active) and all(v<=1e-4 for v in measured.values()),measured,'All active steady equations have 40 finite initial residuals <=1e-4; transient qualification is separate')
    continuity=[]
    for value in re.findall(r'continuity errors\s*:\s*sum local\s*=\s*([^,\s]+)',log):
        try:continuity.append(float(value))
        except ValueError:continuity.append(float('nan'))
    gate('local_continuity',len(continuity)>=40 and all(math.isfinite(x) and abs(x)<=1e-5 for x in continuity[-40:]),continuity[-40:],'Trailing 40 local continuity errors <=1e-5; global physical mass balance remains unqualified')
    peak=post.read_max_speed(case)
    gate('bounded_speed',peak is not None and math.isfinite(peak) and peak<=10*config['wind_speed'],peak,'Measured trailing peak speed <=10 times freestream (upstream diagnostic limit)')
    if valid and record.get('model'):
        result=post.compute_result(case,config,record['model'],post.parse_cell_count(case/'log.checkMesh'),0)
        if all(math.isfinite(float(result[k])) for k in ('cd','cl','cs','drag_N','lift_N','side_N')):
            report['coefficients']={k:result[k] for k in ('cd','cl','cs','drag_N','lift_N','side_N','drag_pressure_N','drag_viscous_N','ref_area_m2')}
            report['native_moment_coefficients']={name:sum(coeffs[name][-40:])/40 for name in ('CmPitch','CmRoll','CmYaw')}
            pressure,viscous=result['drag_pressure_N'],result['drag_viscous_N']
            total=result['drag_N'];difference=abs(pressure+viscous-total) if pressure is not None and viscous is not None else None
            gate('force_reconciliation',difference is not None and math.isfinite(difference) and difference<=max(1e-6,.01*abs(total)),difference,'Pressure+viscous drag reconciles to coefficient-derived force within 1% or 1e-6 N')
    if report['coefficients'] is None: gate('force_reconciliation',False,None,'Complete finite raw forces and coefficients required')
    gate('runtime_unchanged',record['runtime'].get('unchanged_at_terminal') is True,record['runtime'].get('unchanged_at_terminal'),'Runtime identities must match at run start and terminal capture')
    report['quality_gates']=gates
    report['numerical_checks']=('passed' if all(g['passed'] for g in gates) else 'failed') if record['phase']=='done' else 'inconclusive'
    return clean_json(report)


def clean_json(value):
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [clean_json(v) for v in value]
    return value

