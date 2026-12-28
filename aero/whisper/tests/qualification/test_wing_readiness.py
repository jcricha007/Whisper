"""Manufactured source records validate triage, not CFD accuracy."""
import shutil
import threading
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner
from test_wing_flow import native_fixture, reseal, run_fixture  # noqa: F401

from whisper.qualification import native_wing
from whisper.qualification.capture import read_json, verify
from whisper.qualification.cli import app
from whisper.qualification.wing_readiness import (
    KIND, export_wing_readiness, inspect_wing_readiness, review_wing_readiness,
)
from whisper.service import write_json


def test_mesh_review_and_portable_replay(native_fixture, tmp_path):
    source = native_fixture.root
    before = verify(source)
    report = review_wing_readiness(source)
    assert report['next_action']['gate'] == 'flow_execution'
    assert all(c['status'] == 'passed' for c in report['checks'][:5])
    assert all(c['status'] == 'not_assessed' for c in report['checks'][5:])
    output = tmp_path / 'review'
    assert export_wing_readiness(source, output) == report
    relocated = tmp_path / 'relocated'
    shutil.copytree(output, relocated)
    assert inspect_wing_readiness(relocated) == report
    assert verify(source) == before
    assert not native_fixture.calls


def test_layer_shortfall_is_not_qualification(native_fixture):
    source = native_fixture.root
    (source / 'case/layer-coverage.txt').write_text('0.8')
    plan = native_wing.WingPlan.model_validate(read_json(source/'plan.json'))
    write_json(source/'report.json', native_wing._assess(source, plan, read_json(source/'stages.json')))
    reseal(source, native_wing.KIND)
    report = review_wing_readiness(source)
    assert report['next_action']['gate'] == 'layers_in_every_span_bin'
    assert report['numerical_qualification'] == 'blocked'
    assert all(r['area_shortfall_m2'] == pytest.approx(.19) for r in report['span_regions'])
    assert all(r['status'] == 'blocked' for r in report['span_regions'])


def test_flow_review_retains_native_gates(native_fixture, tmp_path):
    output = tmp_path / 'flow'
    run_fixture(native_fixture, output)
    report = review_wing_readiness(output)
    assert report['next_action']['gate'] == 'grid_sensitivity'
    assert report['physical_validation'] == 'not_assessed'
    assert all(c['status'] == 'passed' for c in report['checks'][:10])


@pytest.mark.parametrize('target', ['report.json', 'checks.csv', 'source/case/constant/polyMesh/points'])
def test_corrupt_export_rejected(native_fixture, tmp_path, target):
    output = tmp_path/'review'
    export_wing_readiness(native_fixture.root, output)
    (output/target).write_text('corrupted')
    with pytest.raises(ValueError):
        inspect_wing_readiness(output)


def test_resealed_report_still_recomputed(native_fixture, tmp_path):
    output = tmp_path/'review'
    export_wing_readiness(native_fixture.root, output)
    report=read_json(output/'report.json');report['numerical_qualification']='passed'
    write_json(output/'report.json', report)
    reseal(output, KIND)
    with pytest.raises(ValueError, match='reproduce'):
        inspect_wing_readiness(output)


def test_outputs_and_cancel_preserve_source(native_fixture, tmp_path):
    source=native_fixture.root
    for output in (source, source/'nested', source.parent):
        with pytest.raises(ValueError):
            export_wing_readiness(source, output)
    cancel=threading.Event();cancel.set()
    with pytest.raises(ValueError, match='cancelled'):
        export_wing_readiness(source,tmp_path/'cancelled',cancel=cancel)
    assert not (tmp_path/'cancelled').exists()


def test_cli_parity(native_fixture, tmp_path):
    runner=CliRunner(); output=tmp_path/'review'
    reviewed=runner.invoke(app,['review-wing-readiness',str(native_fixture.root)])
    exported=runner.invoke(app,['export-wing-readiness',str(native_fixture.root),'--output',str(output)])
    replay=runner.invoke(app,['inspect-wing-readiness',str(output)])
    assert reviewed.exit_code == exported.exit_code == replay.exit_code == 0
    assert reviewed.stdout == exported.stdout == replay.stdout


def test_desktop_readiness_windows(native_fixture, tmp_path):
    import tkinter as tk
    from whisper.workbench.wing_ui import WingPane
    from whisper.workbench.wing_flow_ui import WingFlowPane
    root=tk.Tk()
    try:
        owner=SimpleNamespace(closed=False,running=False,cancel=threading.Event(),message=tk.StringVar(master=root),
                              output=lambda _:None,task=lambda work, callback:callback(work()))
        pane=WingPane(root,owner)
        pane.show(native_fixture.root,native_wing.inspect_wing(native_fixture.root))
        pane.readiness(); root.update()
        children=[w for w in pane.winfo_children() if isinstance(w,tk.Toplevel)]
        assert len(children)==1
        children[0].destroy()
        pane.readiness();root.update()
        owner.running=True;pane.readiness()
        assert len([w for w in pane.winfo_children() if isinstance(w,tk.Toplevel)])==1
        owner.running=False
        output=tmp_path/'flow'; report=run_fixture(native_fixture,output)
        flow=WingFlowPane(root,owner);flow.show(output,report);flow.readiness();root.update()
        assert len([w for w in flow.winfo_children() if isinstance(w,tk.Toplevel)])==1
    finally:
        root.destroy()


def test_failed_flow_remains_blocked(native_fixture, tmp_path):
    from whisper.models import ExecutionStatus
    native_fixture.status=ExecutionStatus.FAILED
    output=tmp_path/'failed-flow'
    run_fixture(native_fixture,output)
    report=review_wing_readiness(output)
    assert report['next_action']['gate']=='flow_execution'
    assert report['next_action']['status']=='blocked'
    assert report['execution']=='incomplete'


def test_diagnostic_flow_cannot_hide_mesh_blocker(native_fixture, tmp_path):
    from whisper.qualification.wing_flow import run_wing_flow, WingFlowPlan
    source=native_fixture.root
    (source/'case/layer-coverage.txt').write_text('0.5')
    plan=native_wing.WingPlan.model_validate(read_json(source/'plan.json'))
    write_json(source/'report.json',native_wing._assess(source,plan,read_json(source/'stages.json')))
    reseal(source,native_wing.KIND)
    output=tmp_path/'diagnostic'
    run_wing_flow(source,output,WingFlowPlan(iterations=80,diagnostic=True))
    report=review_wing_readiness(output)
    assert report['diagnostic']
    assert report['next_action']['gate']=='layers_in_every_span_bin'
    assert report['numerical_qualification']=='blocked'


def test_resealed_csv_rejected(native_fixture,tmp_path):
    output=tmp_path/'review';export_wing_readiness(native_fixture.root,output)
    (output/'checks.csv').write_text('gate,status\nmesh_quality,passed\n')
    reseal(output,KIND)
    with pytest.raises(ValueError,match='reproduce'):
        inspect_wing_readiness(output)


def test_unsupported_input_rejected_before_output(native_fixture,tmp_path):
    source=native_fixture.root
    reseal(source,'unrelated-capture')
    output=tmp_path/'review'
    with pytest.raises(ValueError,match='Choose a native'):
        export_wing_readiness(source,output)
    assert not output.exists()
