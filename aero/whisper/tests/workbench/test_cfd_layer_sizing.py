"""External layer planner, active inputs, session round trip and solver limits."""
import json
import math
import os
from pathlib import Path

import pytest

from whisper.workbench.cfd_layer_sizing import (CENTRE, DEFAULT_PLAN, LOG, MANUAL, NODE,
                                                 compare_wall, size_layers)
from whisper.workbench.cfd_results import read_result_table
from whisper.workbench.cfd_run3d import DEFAULT_VALUES
from whisper.workbench.cfd_session import (capture_session, prepare_inputs, read_session,
                                            restore_session, validate_session, write_session)
from test_cfd_study_setup import root, ui


def model(**kw):
    return dict(DEFAULT_VALUES, **dict(dict(SOLVER="RANS", REYNOLDS_LENGTH="1"), **kw))


def test_exact_power_law_and_geometric_minimum():
    plan = size_layers(model(REYNOLDS_NUMBER="1e7", FREESTREAM_PRESSURE="unused"), DEFAULT_PLAN)
    assert plan.friction == pytest.approx(.0027)
    assert plan.delta_mm == pytest.approx(16)
    assert plan.first_mm == pytest.approx(1e-4 / math.sqrt(.0027 / 2))
    assert plan.total_mm == pytest.approx(plan.first_mm * (1.2**plan.count - 1) / .2)
    assert plan.total_mm - plan.last_mm < plan.delta_mm <= plan.total_mm
    assert plan.first_mm == plan.distance_mm
    with pytest.raises(ValueError, match="cell-centred"):
        plan.open_cfd_fields()


def test_manual_and_local_reynolds_are_equivalent():
    settings = dict(DEFAULT_PLAN, length=".25", target=".5", growth="1", count="20")
    local = size_layers(model(), settings)
    manual = size_layers({}, dict(settings, source=MANUAL, reynolds="250000"))
    assert local.mesh_fields() == manual.mesh_fields()
    assert local.last_mm == local.first_mm
    assert local.total_mm == pytest.approx(20 * local.first_mm)
    assert any("thinner" in w for w in local.warnings)
    assert any("Low Reynolds" in w for w in local.warnings)


def test_exported_layers_are_in_metres_and_never_replace_evidence(tmp_path):
    path = tmp_path / "stack.json"
    p = size_layers(model(), DEFAULT_PLAN)
    p.export(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["status"] == "estimate"
    assert manifest["plan"]["method"] == NODE
    layers = manifest["layers"]
    assert len(layers) == p.count
    assert layers[0]["thickness_m"] == pytest.approx(.001 * p.first_mm)
    assert layers[-1]["outer_distance_m"] == pytest.approx(.001 * p.total_mm)
    assert layers[-1]["thickness_m"] == pytest.approx(.001 * p.last_mm)
    with pytest.raises(FileExistsError):
        p.export(path)


def test_thermodynamic_air_and_constant_density():
    settings = dict(DEFAULT_PLAN, length="2")
    air = model(INIT_OPTION="TD_CONDITIONS", FREESTREAM_TEMPERATURE="273.15",
                MACH_NUMBER=".4", REYNOLDS_NUMBER="ignored", REYNOLDS_LENGTH="ignored")
    rt = 287.058 * 273.15
    assert size_layers(air, settings).reynolds == pytest.approx(
        .4 * math.sqrt(1.4 * rt) * 101325 / rt * 2 / 1.716e-5)
    inc = model(SOLVER="INC_RANS", INC_SPEED="10", INC_DENSITY_INIT="2", MU_CONSTANT=".00001",
                MACH_NUMBER="", INIT_OPTION="", REYNOLDS_NUMBER="ignored")
    assert size_layers(inc, settings).reynolds == pytest.approx(4e6)


@pytest.mark.parametrize("values,changes", [
    (DEFAULT_VALUES, {}), (model(SOLVER="NAVIER_STOKES"), {}),
    (model(INIT_OPTION="TD_CONDITIONS", FLUID_MODEL="IDEAL_GAS"), {"length":"1"}),
    (model(REYNOLDS_LENGTH=""), {}), (model(REYNOLDS_NUMBER="nan"), {}),
    (model(SOLVER="INC_RANS", MU_CONSTANT="0"), {"length":"1"}),
    (model(), {"growth":"1"}), (model(), {"growth":"2.1"}), (model(), {"growth":"nan"}),
    (model(), {"target":"0"}), (model(), {"target":"1.01"}), (model(), {"target":"inf"}),
    (model(), {"method":LOG, "target":"29"}), (model(), {"method":LOG, "target":"301"}),
    (model(), {"method":"unknown"}), (model(), {"count":"1.5"}), (model(), {"count":"201"}),
    (model(), {"length":"-1"}), (model(), {"length":"1e308"}), (model(), {"count":"0"}),
])
def test_invalid_or_inactive_flow_cannot_apply(values, changes):
    with pytest.raises(ValueError):
        size_layers(values, dict(DEFAULT_PLAN, **changes))


def test_cell_centre_transfer_validated_without_clamping():
    node = size_layers(model(), DEFAULT_PLAN)
    cell = size_layers(model(), dict(DEFAULT_PLAN, method=CENTRE, count="15"))
    assert cell.first_mm == 2 * node.first_mm
    assert float(cell.open_cfd_fields()["first_layer_m"]) == pytest.approx(cell.first_mm * .001)
    log = size_layers(model(), dict(DEFAULT_PLAN, method=LOG, target="50", count="21"))
    assert log.first_mm == pytest.approx(50 * cell.first_mm)
    with pytest.raises(ValueError, match="20"):
        log.open_cfd_fields()


def test_solved_sample_check(tmp_path):
    path = tmp_path / "wall.csv"
    path.write_text("x,y,Y_Plus\n0,0,.4\n1,0,1\n2,0,100\n")
    wall = read_result_table(path)
    assert "1 above target" in compare_wall(wall, size_layers(model(), DEFAULT_PLAN))
    log = size_layers(model(), dict(DEFAULT_PLAN, method=LOG, target="30"))
    assert "2 outside" in compare_wall(wall, log)
    for text in ("x,Y_Plus\n0,-1\n", "x,Y_Plus\n0,NaN\n", "Iter,Y_Plus\n0,1\n"):
        path.write_text(text)
        with pytest.raises(ValueError):
            compare_wall(read_result_table(path), log)


def open_plan(ui):
    ui.dimension.set("3D")
    ui._refresh_tabs()
    frame = ui.mesh3d_frame
    frame.sizing_button.invoke()
    dialog = frame.sizing_window
    assert dialog is frame.size_layers()
    return dialog


def test_live_draft_and_full_session(ui, tmp_path, monkeypatch):
    dialog = open_plan(ui)
    assert dialog.plan is None and dialog.apply_button.instate(["disabled"])
    run = ui.run3d_frame.inputs
    for key, value in dict(SOLVER="RANS", REYNOLDS_LENGTH=".64607", REYNOLDS_NUMBER="11720000",
                           MACH_NUMBER=".8395").items():
        run[key].set(value)
    dialog.inputs["target"].set(".5")
    dialog.inputs["growth"].set("1.22")
    ui.run3d_frame.sizing_button.invoke()
    assert dialog is ui.mesh3d_frame.sizing_window
    before = dialog.plan
    run["REYNOLDS_NUMBER"].set("5860000")
    assert dialog.plan.first_mm > before.first_mm
    run["REYNOLDS_NUMBER"].set("0")
    assert dialog.plan is None and dialog.copy_button.instate(["disabled"])
    run["REYNOLDS_NUMBER"].set("11720000")
    ui.session_busy = True
    dialog.apply()
    assert "layer_sizing" not in capture_session(ui)
    ui.session_busy = False
    dialog.apply_button.invoke()
    out = tmp_path / "saved.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kwargs: str(out))
    dialog.export_button.invoke()
    assert json.loads(out.read_text(encoding="utf-8"))["plan"]["target"] == .5
    dialog.export_button.invoke()
    assert "unchanged" in dialog.status.get()
    assert ui.mesh3d_frame.collect_settings().layer_mode == "tetrahedra"
    assert ui.run_process is None
    payload = capture_session(ui)
    assert payload["layer_sizing"]["target"] == ".5"
    for key, value in before.mesh_fields().items():
        assert payload["state"]["mesh3d"][key] == value
    path = tmp_path / "plan.whisper-cfd"
    write_session(path, payload)
    restored, _ = prepare_inputs(path, validate_session(ui, read_session(path)))
    restore_session(ui, restored)
    assert not dialog.winfo_exists()
    reopened = ui.mesh3d_frame.size_layers()
    assert reopened.plan == before
    assert "y+ ≈ 0.5" in reopened.preview.get()
    restored.pop("layer_sizing")
    restore_session(ui, validate_session(ui, restored))
    assert "layer_sizing" not in capture_session(ui)
    for invalid in ({}, dict(DEFAULT_PLAN, method="unrecognized"), dict(DEFAULT_PLAN, growth=1.2)):
        with pytest.raises(ValueError):
            validate_session(ui, dict(restored, layer_sizing=invalid))


def test_manual_open_cfd_prefill_and_trace_release(ui):
    dialog = open_plan(ui)
    for key, value in dict(source=MANUAL, reynolds="1e6", length="1", count="10", method=LOG).items():
        dialog.inputs[key].set(value)
    dialog.fields["method"].event_generate("<<ComboboxSelected>>")
    assert dialog.plan.target == 50
    values = dialog.plan.open_cfd_fields()
    generator = dialog.transfer()
    assert generator.worker is None
    assert all(generator.values[k].get() == v for k, v in values.items())
    generator.destroy()
    dialog.destroy()
    assert not dialog.traces


@pytest.mark.skipif(not os.getenv("WHISPER_M6_WALL_TABLE"), reason="Real wall export")
def test_m6_loaded_wall(ui):
    dialog = open_plan(ui)
    for key, value in dict(SOLVER="RANS", MACH_NUMBER=".8395", REYNOLDS_NUMBER="11.72e6",
                           REYNOLDS_LENGTH=".64607").items():
        ui.run3d_frame.inputs[key].set(value)
    table = read_result_table(Path(os.environ["WHISPER_M6_WALL_TABLE"]))
    ui.view_table_frame.table = table
    dialog.check_button.invoke()
    print(json.dumps(dict(first_mm=dialog.plan.first_mm, count=dialog.plan.count,
                          total_mm=dialog.plan.total_mm, wall_check=dialog.status.get())))
    assert f"{len(table.rows)} samples, 0 above target 1" in dialog.status.get() and len(table.rows) >= 39860
    dialog.inputs["target"].set(".1")
    assert not dialog.status.get()
    dialog.check_button.invoke()
    assert "above target 0.1" in dialog.status.get()
    assert f"{len(table.rows)} samples, 0 above" not in dialog.status.get()
    assert max(table.numeric[table.y_plus]) > .1
