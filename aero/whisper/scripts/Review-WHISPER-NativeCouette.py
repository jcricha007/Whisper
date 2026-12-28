"""Independent read of retained SU2 CSV and ASCII VTK; no campaign imports."""
from pathlib import Path
import argparse,csv,hashlib,json,math


def vectors(values,n):
    return [tuple(values[3*i:3*i+3]) for i in range(n)]


def read_surface(path):
    tokens=path.read_text().split()
    i=tokens.index('POINTS');n=int(tokens[i+1]);i+=3
    points=vectors(list(map(float,tokens[i:i+3*n])),n);i+=3*n
    assert tokens[i]=='CELLS'
    nc=int(tokens[i+1]);i+=3
    cells=[]
    for _ in range(nc):
        size=int(tokens[i]);i+=1
        cells.append(list(map(int,tokens[i:i+size])));i+=size
    assert tokens[i]=='CELL_TYPES';nt=int(tokens[i+1]);i+=2
    assert nt==nc and all(int(v)==9 for v in tokens[i:i+nt]);i+=nt
    assert tokens[i]=='POINT_DATA' and int(tokens[i+1])==n;i+=2
    arrays={}
    while i<len(tokens):
        kind,name=tokens[i:i+2];i+=3
        if kind=='SCALARS':
            components=int(tokens[i]);i+=1
            assert tokens[i]=='LOOKUP_TABLE';i+=2
        else:
            assert kind=='VECTORS';components=3
        values=list(map(float,tokens[i:i+n*components]));i+=n*components
        assert all(math.isfinite(v) for v in values)
        arrays[name]=vectors(values,n) if components==3 else values
    return points,cells,arrays


def numeric_csv(path):
    with path.open() as stream:
        rows=csv.DictReader(stream,skipinitialspace=True)
        return [{k.strip():float(v) for k,v in row.items()} for row in rows]


def review(root,n):
    history=numeric_csv(root/'history.csv');solution=numeric_csv(root/'restart_flow.csv')
    assert len(history)>1 and all(a['Inner_Iter']<b['Inner_Iter'] for a,b in zip(history,history[1:]))
    residuals={key:history[-1][key] for key in ['rms[P]','rms[U]','rms[V]','rms[W]']}
    assert all(v<-10 for v in residuals.values())
    assert abs(history[-1]['RefForce']-.5)<1e-12
    for y,u in [(0,0),(1,1)]:
        walls=[r for r in solution if r['y']==y]
        assert walls and all(abs(r['Velocity_x']-u)<1e-12 for r in walls)
    profile=max(abs(r['Velocity_x']-r['y']) for r in solution)
    transverse=max(math.hypot(r['Velocity_y'],r['Velocity_z']) for r in solution)
    assert profile<1e-6 and transverse<1e-6
    points,cells,arrays=read_surface(root/'surface_flow.vtk')
    nx,nz=n//2,n//4
    force={0:[0.,0.,0.],1:[0.,0.,0.]};seen={0:set(),1:set()}
    cell_traction_error={0:0.,1:0.}
    for ids in cells:
        assert len(ids)==4 and len(set(ids))==4
        coords=[points[k] for k in ids]
        wall=round(coords[0][1]);assert wall in (0,1) and all(p[1]==wall for p in coords)
        x=min(p[0] for p in coords);z=min(p[2] for p in coords)
        ix,iz=round(x*nx),round(z*nz)
        expected={(ix/nx,wall,iz/nz),((ix+1)/nx,wall,iz/nz),((ix+1)/nx,wall,(iz+1)/nz),(ix/nx,wall,(iz+1)/nz)}
        assert set(coords)==expected and 0<=ix<nx and 0<=iz<nz
        assert (ix,iz) not in seen[wall];seen[wall].add((ix,iz))
        traction=[.5*sum(arrays['Skin_Friction_Coefficient'][k][axis] for k in ids)/4 for axis in range(3)]
        reference=.1 if wall==0 else -.1
        cell_traction_error[wall]=max(cell_traction_error[wall],math.sqrt((traction[0]-reference)**2+traction[1]**2+traction[2]**2))
        for axis in range(3):force[wall][axis]+=traction[axis]/(nx*nz)
        for k in ids:
            assert arrays['Grid_Velocity'][k]==(float(wall),0.,0.)
    assert all(seen[w]=={(ix,iz) for ix in range(nx) for iz in range(nz)} for w in (0,1))
    errors={w:math.sqrt((force[w][0]-(.1 if w==0 else -.1))**2+force[w][1]**2+force[w][2]**2)/.1 for w in (0,1)}
    assert all(v<1e-4 for v in errors.values())
    return {'gap_cells':n,'iterations':int(history[-1]['Inner_Iter']),'residuals':residuals,
            'profile_max_error_m_s':profile,'transverse_max_m_s':transverse,
            'wall_forces_n':{'bottom':force[0],'top':force[1]},
            'relative_wall_vector_errors':{'bottom':errors[0],'top':errors[1]},
            'maximum_cell_traction_error_pa':cell_traction_error,
            'wall_mesh_coverage':'exact full structured xz lattice; no duplicates',
            'moving_wall_observed':'saved Grid_Velocity top=(1,0,0), bottom=(0,0,0)',
            'files_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['case.cfg','restart_flow.csv','history.csv','surface_flow.vtk']}}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    results={'review_scope':'Independent actual native fields, perwall signed force, geometry coverage, convergence and actual moving-wall velocity',
             'cases':[review(args.campaign/f'gap-{n}',n) for n in [8,16,32]],'all_review_checks_passed':True,'physical_validation':'not_established'}
    args.output.write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
