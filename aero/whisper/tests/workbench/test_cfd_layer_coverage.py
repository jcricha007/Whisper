"""Check measured SU2 coverage, corrective requests and installed desktop review."""
import json
import os
from pathlib import Path
import time

import pytest

pytest.importorskip("numpy")
from whisper.workbench.cfd_layer_review import export_review, review_su2_mesh
from whisper.workbench.cfd_layer_sizing import (DEFAULT_PLAN, LOG, MANUAL, correction_factor,
                                                corrective_plan, size_layers)
from whisper.workbench.cfd_results import read_result_table
from test_cfd_study_setup import root, ui


def example(tmp_path):
    # First marker has two unequal triangles. The small one gets two layers
    # and the larger one only one. Prism order, face order and winding vary.
    points = [(x, y, z) for z in (0, .1, .22) for x, y in ((0, 0), (1, 0), (0, 1))]
    points += [(x, y, z) for z in (0, .2) for x, y in ((2, 0), (5, 0), (2, 1))]
    points += [(6, 0, 0), (7, 0, 0), (6, 1, 0), (6, 0, 1)]
    mesh = tmp_path/"wing.su2"
    mesh.write_text("NDIME= 3\nNELEM= 4\n% mixed volumes\n13 7 8 6 4 5 3 0\n"
                    "13 9 10 11 12 13 14\n10 15 16 17 18\n13 0 1 2 3 4 5\nNPOIN= 19\n"
                    + "".join(f"{a} {b} {c} {i}\n" for i, (a, b, c) in enumerate(points))
                    + "NMARK= 3\nMARKER_TAG= wing\nMARKER_ELEMS= 2\n5 2 1 0\n5 9 10 11\n"
                      "MARKER_TAG= tail\nMARKER_ELEMS= 1\n5 15 16 17\n"
                      "MARKER_TAG= side\nMARKER_ELEMS= 1\n9 0 1 4 3\n")
    path = tmp_path/"samples.csv"
    path.write_text("x,y,z,Y_Plus\n5,0,0,0.2\n1,0,0,2\n0,1,0,0.1\n0,0,0,0.1\n2,0,0,.6\n2,1,0,1\n")
    return mesh, path


def plan(**options):
    fields = dict(DEFAULT_PLAN, source=MANUAL, reynolds="5e6", length="1", count="2")
    return size_layers({}, dict(fields, **options))


def gates(report):
    return {c["gate"]: c for c in report["checks"]}


def test_columns_area_accounting_units_and_unsupported(tmp_path):
    mesh, _ = example(tmp_path)
    report = review_su2_mesh(mesh, walls=["wing", "side", "tail"], requested=2, unit="mm")
    wing, side, tail = report["coverage"]["markers"].values()
    assert wing["covered_area"] == 1 and wing["requested_area"] == .25
    assert wing["short_area"] == .75 and wing["example_gap"]["layers"] == 1
    assert wing["requested_faces"] == 1 and wing["faces"] == 2
    assert wing["area_m2"] == pytest.approx(2e-6)
    assert wing["first_mm"] == pytest.approx(dict(min=.1, mean=.175, max=.2))
    assert wing["total_mm"] == pytest.approx(dict(min=.2, mean=.205, max=.22))
    assert wing["max_growth"] == pytest.approx(1.2)
    assert tail["missing_area"] == 1 and tail["first_mm"] is None
    assert side["unsupported_area"] == 1 and side["covered_area"] == 0
    assert gates(report)["wall_layers"]["status"] == "not_assessed"
    assert "early termination" in gates(report)["wall_layers"]["action"]
    report = review_su2_mesh(mesh, walls=["wing"], requested=1)
    assert gates(report)["wall_layers"]["status"] == "passed"
    assert report["coverage"]["markers"]["wing"]["first_mm"]["max"] == pytest.approx(200)
    assert gates(report)["y_plus"]["status"] == "not_assessed"
    assert report["numerical_qualification"] == "not_assessed"


@pytest.mark.parametrize("options", [
    dict(walls=["wing"], requested=0), dict(walls=["wing"], requested=201),
    dict(walls=["wing"], requested=True), dict(walls=["none"], requested=1),
    dict(walls=["wing", "wing"], requested=1), dict(walls=["wing"], unit="inch", requested=1),
    dict(requested=1), dict(walls=["wing"], plan=plan(method=LOG, target="30")),
])
def test_invalid_selections(tmp_path, options):
    with pytest.raises(ValueError):
        review_su2_mesh(example(tmp_path)[0], **options)


@pytest.mark.parametrize("a,b", [
    ("5 9 10 11", "5 0 1 2"), ("13 9 10 11 12 13 14", "13 0 1 2 12 13 14"),
    ("5 9 10 11", "5 9 9 11"), ("0 0 0.1 3", "0 0 -0.1 3"),
    ("0 0 0 0", "0 0 0 2"), ("5 9 10 11", "5 6 7 8"),
])
def test_ambiguous_overlapping_or_folded(tmp_path, a, b):
    mesh, _ = example(tmp_path)
    mesh.write_text(mesh.read_text().replace(a, b))
    with pytest.raises(ValueError):
        review_su2_mesh(mesh, walls=["wing"], requested=1)


def test_area_y_plus_requires_complete_coordinate_match(tmp_path):
    mesh, path = example(tmp_path)
    source = path.read_text()

    def review():
        return review_su2_mesh(mesh, walls=["wing"], plan=plan(), table=read_result_table(path))

    report = review()
    wing = report["coverage"]["markers"]["wing"]
    assert wing["y_plus_area"] == .75
    assert wing["above_first_area"] == 1
    assert gates(report)["wall_layers"]["status"] == "warning"
    assert "0.45" in gates(report)["y_plus"]["action"]
    assert json.loads(export_review(report, tmp_path/"review.json").read_text()) == report
    for bad in ("0,0,0,2", "1.001,0,0,2", "1,0,0,nan", "1,0,0,-1", "1,0,0", ""):
        path.write_text(source.replace("1,0,0,2", bad))
        invalid = review()
        assert "solved" not in invalid["coverage"]
        assert gates(invalid)["y_plus"]["status"] == "not_assessed"
        assert invalid["coverage"]["markers"]["wing"]["requested_area"] == .25


def test_corrective_sizing_conserves_estimated_thickness(tmp_path):
    _, path = example(tmp_path)
    table = read_result_table(path)
    p = plan()
    revised = corrective_plan(table, p, ".005")
    assert revised.first_mm == pytest.approx(.00225)
    assert revised.correction["estimated_peak"] == pytest.approx(.9)
    assert revised.total_mm - revised.last_mm < p.delta_mm <= revised.total_mm
    assert revised.count > p.count and revised.target == p.target
    assert correction_factor(p, .1, 1) is None
    for bad in (0, -1, "nan", "inf", None):
        with pytest.raises(ValueError):
            corrective_plan(table, p, bad)
    log = plan(method=LOG, target="50")
    assert correction_factor(log, 30, 300) is None
    assert correction_factor(log, 15, 60) == 2
    assert correction_factor(log, 60, 400) == .5
    for low, peak in ((0, 0), (0, 90), (29, 301), (2, 1000)):
        with pytest.raises(ValueError):
            correction_factor(log, low, peak)


def open_dialog(ui):
    ui.dimension.set("3D")
    ui._refresh_tabs()
    dialog = ui.mesh3d_frame.size_layers()
    for key, value in dict(source=MANUAL, reynolds="5e6", length="1", count="2").items():
        dialog.inputs[key].set(value)
    return dialog


def finish(window, root, timeout=10):
    end = time.monotonic() + timeout
    while window.busy and time.monotonic() < end:
        root.update()
        time.sleep(.025)
    assert window.report is not None, window.message.get()


def test_desktop_read_only_review_and_correction(root, ui, tmp_path, monkeypatch):
    mesh, path = example(tmp_path)
    dialog = open_dialog(ui)
    ui.run3d_frame.mesh.set(str(mesh))
    ui.run3d_frame.walls.set("wing")
    table = ui.view_table_frame.table = read_result_table(path)
    dialog.check_wall()
    assert "0.45" in dialog.status.get() and dialog.revise_button.instate(["disabled"])
    dialog.actual.set(".005")
    dialog.check_wall()
    revised = dialog.revised
    assert revised and "Revised first" in dialog.status.get()
    out = tmp_path/"corrected.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(out))
    dialog.revise_button.invoke()
    assert json.loads(out.read_text(encoding="utf-8"))["plan"]["correction"] == revised.correction
    dialog.inputs["target"].set(".5")
    assert dialog.revised is None and not dialog.status.get()
    dialog.check_wall()
    ui.view_table_frame.table = None
    dialog.export_correction()
    assert "changed" in dialog.status.get() and dialog.revised is None
    ui.view_table_frame.table = table
    window = dialog.coverage()
    assert window.depth.get() == "2" and window.walls.get() == "wing"
    window.compare.set(True)
    window.current()
    finish(window, root)
    assert "25.000%" in window.summary() and "75.000%" in window.summary()
    assert window.report["coverage"]["markers"]["wing"]["y_plus_area"] == 0
    window.walls.set("tail")
    assert window.report is None
    window.destroy()
    assert ui.run3d_frame.mesh.get() == str(mesh) and ui.view_table_frame.table is table
    assert ui.run_process is None


@pytest.mark.skipif(not os.getenv("WHISPER_M6_COVERAGE"), reason="Optional sealed M6 capture and wall table")
def test_real_m6_coverage(root, ui):
    case = Path(os.environ["WHISPER_M6_COVERAGE"])
    mesh, = case.glob("*.su2")
    dialog = open_dialog(ui)
    ui.run3d_frame.mesh.set(str(mesh))
    ui.run3d_frame.walls.set("WING")
    ui.view_table_frame.table = read_result_table(Path(os.environ["WHISPER_M6_WALL_TABLE"]))
    if os.getenv("WHISPER_M6_WALL_CSV"):
        export = read_result_table(Path(os.environ["WHISPER_M6_WALL_CSV"]))
        assert export.numeric == ui.view_table_frame.table.numeric
    for key, value in dict(length=".64607", reynolds="11720000", count="23").items():
        dialog.inputs[key].set(value)
    window = dialog.coverage()
    window.compare.set(True)
    window.current()
    finish(window, root, timeout=240)
    report = window.report
    print(json.dumps(dict(source_sha256=report["source_sha256"], coverage=report["coverage"],
                          checks=report["checks"])))
    wing = report["coverage"]["markers"]["WING"]
    assert wing["faces"] == wing["requested_faces"] == 86750
    assert wing["depth"] == [dict(layers=23, faces=86750, area=1.)]
    assert wing["area_m2"] == pytest.approx(1.56672852)
    assert wing["first_mm"]["max"] == pytest.approx(.0006)
    assert wing["total_mm"]["max"] == pytest.approx(2.84)
    assert report["coverage"]["solved"]["vertices"] == 43434
    assert wing["y_plus_area"] == 1 and 0 < wing["peak_y_plus"] < 1
    assert "100.000%" in window.summary()
    window.destroy()
