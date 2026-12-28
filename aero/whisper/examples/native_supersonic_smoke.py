"""Small real Gmsh/SU2 startup study, not a physical benchmark.

python examples/native_supersonic_smoke.py NEW_FOLDER [--execute PATH_TO_SU2_CFD]
"""
import argparse
import json
import math
from pathlib import Path

from native_3d_smoke import build_mesh
from whisper.project_setup import ProjectSetup
from whisper.supersonic import SupersonicStudy, prepare_study, advance_study, export_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--execute',help='Explicit installed SU2 executable; otherwise prepare only')
    args=parser.parse_args()
    root=args.output.absolute()
    build_mesh(root)
    setup=ProjectSetup(mesh=str(root/'mesh/mesh.su2'),confirmed_mesh_frame=True,
        iterations=15,cfl=.5,area_m2=math.pi*.25,length_m=1)
    request=SupersonicStudy(setup=setup,mach=[1.5,2],timeout_seconds=60)
    (root/'supersonic-setup.json').write_text(request.model_dump_json(indent=2),encoding='utf-8')
    report=prepare_study(request,root/'study')
    if args.execute:
        for _ in request.points():report=advance_study(root/'study',executable=args.execute)
        export_csv(root/'study',root/'startup-results.csv')
    print(json.dumps(report,indent=2))
    print('Coarse 15-iteration startup only. Numerical convergence and physical accuracy are not claimed.')


if __name__=='__main__':main()
