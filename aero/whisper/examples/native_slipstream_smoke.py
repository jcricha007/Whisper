"""Real, optional Slipstream/OpenCFD smoke and portable evidence roundtrip."""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error
import uuid
from whisper.slipstream.client import Session
from whisper.slipstream.models import SlipstreamConfig,FoamRuntime
from whisper.slipstream.bundles import export_evidence,import_evidence
from whisper.slipstream.evidence import review


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=18867)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(exist_ok=False,parents=True)
    import trimesh
    surface=trimesh.creation.icosphere(subdivisions=2,radius=.1).export(file_type='stl')
    cfg=SlipstreamConfig(runtime=FoamRuntime(root=args.root),workspace=str(output/'workspace'),python=sys.executable,port=args.port,cores=2,run_timeout_seconds=600)
    session=Session(cfg)
    def request(path,body=None,content_type='application/json'):
        req=urllib.request.Request(session.base+path,data=body,headers={'Authorization':'Bearer '+session.token,'Content-Type':content_type})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=120) as response:return json.load(response)
    def wait(run_id):
        deadline=time.monotonic()+600
        while time.monotonic()<deadline:
            state=request('/api/runs/'+run_id)
            if state['status'] in ('done','error','cancelled'):
                if state['status']!='done':raise RuntimeError(json.dumps(state))
                try:report=request('/whisper/review/'+run_id)
                except urllib.error.HTTPError as exc:
                    if exc.code==409:time.sleep(.2);continue
                    raise
                assert report['integrity']=='passed',report
                return state,report
            time.sleep(.5)
        raise RuntimeError('Native acceptance timed out.')
    try:
        session.start(output/'engine.log',open_browser=False)
        settings={'name':'WHISPER coarse sphere smoke','unit':'m','quality':'coarse','wind_speed':15,'flow_model':'incompressible','layers':{'count':3}}
        boundary=uuid.uuid4().hex
        data=(f'--{boundary}\r\nContent-Disposition: form-data; name="config"\r\n\r\n'+json.dumps(settings)+f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="stl"; filename="sphere.stl"\r\nContent-Type: model/stl\r\n\r\n').encode()+surface+f'\r\n--{boundary}--\r\n'.encode()
        created=request('/api/runs',data,'multipart/form-data; boundary='+boundary)
        run_id=created['id'];state,report=wait(run_id)
        fields={}
        for name,path in {'surface':'surface','slice':'slice?axis=y&pos=0.01','streamlines':'streamlines?density=low&region=core'}.items():
            fields[name]=bool(request('/api/runs/'+run_id+'/viz/'+path))
        second=request('/api/runs/'+run_id+'/resolve',json.dumps({'wind_speed':16}).encode())['id']
        _,reused=wait(second)
        assert not any('snappyHexMesh' in row['command'] for row in json.loads((output/'workspace/data/runs'/second/'whisper-evidence.json').read_text())['stages'])
        source=output/'workspace/data/runs'/run_id
        archive=export_evidence(source,output/'run.whisper-slipstream')
        imported=import_evidence(archive,output/'imported')
        receipt={'format':'whisper-slipstream-native-acceptance','run_id':run_id,'reused_run_id':second,'fields':fields,'mesh_reuse':reused['integrity']=='passed','archive_integrity':review(imported)['integrity'],'physical_validation':'not_assessed','review':report}
        (output/'acceptance.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt,indent=2))
    finally:session.stop()


if __name__=='__main__':main()
