from pathlib import Path
import json
import pytest
from typer.testing import CliRunner
from test_preparation_3d import case3d
from whisper.project_setup import ProjectSetup,create_from_setup
from whisper.projects import open_project
from whisper.cli import app

def values(case3d):
 return dict(mesh=str(case3d.parent/'mesh.su2'),walls=['body'],farfield=['outer'],confirmed_mesh_frame=True,revision='rev-A')

def test_direct_setup_captures_explicit_state_and_revision(case3d,tmp_path):
 setup=ProjectSetup(**values(case3d))
 out=tmp_path/'project'
 create_from_setup(setup,out)
 record,case,recipe=open_project(out)
 assert case.metadata['geometry_revision']=='rev-A'
 assert case.geometry.coordinates.forward.value=='-x'
 assert case.atmosphere.density_kg_m3==pytest.approx(101325/(287.058*288.15))
 assert recipe.solver=='EULER'
 assert not list((out/'jobs').iterdir())

@pytest.mark.parametrize('change',[{'confirmed_mesh_frame':False},{'mach':0},{'area_m2':-1},{'temperature_k':float('nan')},{'solver':'INC_RANS'},{'moment_x_m':float('inf')}])
def test_unsupported_or_ambiguous_setup_is_blocked(case3d,change):
 with pytest.raises(ValueError):ProjectSetup(**(values(case3d)|change))

def test_bad_marker_rejects_capture_without_output(case3d,tmp_path):
 setup=ProjectSetup(**(values(case3d)|{'walls':['missing']}))
 with pytest.raises(ValueError):create_from_setup(setup,tmp_path/'bad')
 assert not (tmp_path/'bad').exists()

def test_cli_setup_uses_request_relative_mesh(case3d,tmp_path):
 data=values(case3d);data['mesh']='mesh.su2'
 setup=case3d.parent/'setup.json';setup.write_text(json.dumps(data))
 result=CliRunner().invoke(app,['project','create-setup',str(setup),'--output',str(tmp_path/'out')])
 assert result.exit_code==0,result.output
 assert open_project(tmp_path/'out')[1].metadata['geometry_revision']=='rev-A'
 assert CliRunner().invoke(app,['project','setup-schema']).exit_code==0

def test_desktop_setup_creates_project_without_solver(case3d,tmp_path,monkeypatch):
 import tkinter as tk,time
 from types import SimpleNamespace
 from whisper.workbench.project_ui import ProjectFrame
 from whisper.workbench.project_setup_ui import SetupDialog
 try:root=tk.Tk()
 except tk.TclError:pytest.skip('Desktop display required.')
 host=SimpleNamespace(run_su2_executable=tk.StringVar(master=root),run_process=None,_optimization_running=lambda:False)
 frame=ProjectFrame(root,host);frame.pack()
 dialog=SetupDialog(frame)
 try:
  dialog.values['mesh'].set(str(case3d.parent/'mesh.su2'))
  dialog.values['walls'].set('body');dialog.values['farfield'].set('outer')
  with pytest.raises(ValueError):dialog.setup()
  from whisper.mesh_inspection import inspect_mesh_bytes
  report=inspect_mesh_bytes((case3d.parent/'mesh.su2').read_bytes())
  dialog.apply_inspection(str(case3d.parent/'mesh.su2'),report,{'body':'wall','outer':'farfield'})
  assert not dialog.confirm.get()
  dialog.confirm.set(True)
  output=tmp_path/'gui-project'
  monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',lambda **kw:str(output))
  dialog.capture()
  deadline=time.monotonic()+4
  while frame.running and time.monotonic()<deadline:
   root.update();time.sleep(.01)
  assert not frame.running
  assert open_project(output)[1].case_id=='external-flow'
  assert not list((output/'jobs').iterdir())
 finally:root.destroy()


def test_desktop_inspection_repeated_cancel_and_stale(case3d,monkeypatch):
 import tkinter as tk,time
 from types import SimpleNamespace
 from whisper.workbench.project_ui import ProjectFrame
 from whisper.workbench.project_setup_ui import SetupDialog
 try:root=tk.Tk()
 except tk.TclError:pytest.skip('Desktop display required.')
 host=SimpleNamespace(run_su2_executable=tk.StringVar(master=root),run_process=None,_optimization_running=lambda:False)
 frame=ProjectFrame(root,host);dialog=SetupDialog(frame)
 notices=[];monkeypatch.setattr('tkinter.messagebox.showinfo',lambda *a,**k:notices.append(a))
 try:
  path=str(case3d.parent/'mesh.su2');dialog.values['mesh'].set(path)
  dialog.inspect();first=dialog.marker_dialog;dialog.inspect();assert dialog.marker_dialog is first
  deadline=time.monotonic()+4
  while first.report is None and time.monotonic()<deadline:root.update();time.sleep(.01)
  assert first.report and all(v.get()=='unassigned' for v in first.roles.values())
  first.apply();assert dialog.inspection is None and first.winfo_exists()
  first.roles['body'].set('wall');first.roles['outer'].set('farfield');first.apply()
  assert dialog.inspection and not dialog.confirm.get()
  dialog.confirm.set(True);assert dialog.inspected_setup()[1]==dialog.inspection[1]
  dialog.values['walls'].set('changed')
  with pytest.raises(ValueError):dialog.inspected_setup()
  first.worker.join(timeout=2);assert not first.worker.is_alive()
  dialog.inspect();second=dialog.marker_dialog;assert second is not first
  assert not notices
  second.close()
  assert second.cancel_event.is_set()
  dialog.confirm.set(True)
  dialog.values['mesh'].set(path+'changed')
  assert not dialog.confirm.get() and dialog.inspection is None
  with pytest.raises(ValueError):dialog.inspected_setup()
  dialog.values['mesh'].set(path)
  dialog.confirm.set(True)
  dialog.apply_inspection(path,first.report,{'body':'wall','outer':'farfield'})
  assert not dialog.confirm.get()
  with pytest.raises(ValueError):dialog.inspected_setup()
 finally:root.destroy()


def test_inspection_worker_blocks_repeated_reopen(case3d,monkeypatch):
 import tkinter as tk
 from types import SimpleNamespace
 from whisper.workbench.project_ui import ProjectFrame
 from whisper.workbench.project_setup_ui import SetupDialog
 try:root=tk.Tk()
 except tk.TclError:pytest.skip('Desktop display required.')
 host=SimpleNamespace(run_su2_executable=tk.StringVar(master=root),run_process=None,_optimization_running=lambda:False)
 frame=ProjectFrame(root,host);dialog=SetupDialog(frame)
 notices=[];monkeypatch.setattr('tkinter.messagebox.showinfo',lambda *a,**k:notices.append(a))
 try:
  dialog.values['mesh'].set(str(case3d.parent/'mesh.su2'))
  frame._mesh_inspection_worker=SimpleNamespace(is_alive=lambda:True)
  dialog.inspect();dialog.inspect()
  assert dialog.marker_dialog is None and len(notices)==2
 finally:root.destroy()


def test_capture_refuses_modal_draft_change(case3d,tmp_path,monkeypatch):
 import tkinter as tk
 from types import SimpleNamespace
 from whisper.mesh_inspection import inspect_mesh_bytes
 from whisper.workbench.project_ui import ProjectFrame
 from whisper.workbench.project_setup_ui import SetupDialog
 try:root=tk.Tk()
 except tk.TclError:pytest.skip('Desktop display required.')
 host=SimpleNamespace(run_su2_executable=tk.StringVar(master=root),run_process=None,_optimization_running=lambda:False)
 frame=ProjectFrame(root,host);dialog=SetupDialog(frame);notices=[]
 monkeypatch.setattr('tkinter.messagebox.showerror',lambda *a,**k:notices.append(a))
 try:
  path=case3d.parent/'mesh.su2';dialog.values['mesh'].set(str(path))
  dialog.apply_inspection(str(path),inspect_mesh_bytes(path.read_bytes()),{'body':'wall','outer':'farfield'})
  dialog.confirm.set(True)
  def destination(**kwargs):
   dialog.values['mach'].set('.5')
   return str(tmp_path/'stale')
  monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',destination)
  monkeypatch.setattr(frame,'task',lambda *a:pytest.fail('Stale capture scheduled'))
  dialog.capture();assert notices and not (tmp_path/'stale').exists()
 finally:root.destroy()
