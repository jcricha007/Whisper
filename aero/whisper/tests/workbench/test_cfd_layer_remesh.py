"""Independent SU2 prism, hexahedral and mixed wall spacing checks."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import os

import pytest

np = pytest.importorskip("numpy")
from whisper.workbench.cfd_layer_review import review_su2_mesh, export_review
from whisper.workbench.cfd_layer_remesh import preview, remesh
from whisper.workbench.cfd_results import read_result_table
from test_cfd_layer_coverage import finish, open_dialog, plan
from test_cfd_study_setup import root, ui


def build(tmp_path, *, kind=12, axis=2, reverse=False, layers=3, side=True):
    # Rotate the geometry and reindex the hex so all six entry faces are exercised.
    template = np.array([(0,0,0), (1,0,0), (1,1,0), (0,1,0),
                         (0,0,1), (1,0,1), (1,1,1), (0,1,1)])
    coords = np.roll(template, 2-axis, axis=1)
    if reverse:
        coords[:, [0, 2]] = 1-coords[:, [0, 2]]
    footprint = template[:4, :2] if kind == 12 else template[[0, 1, 3], :2]
    n = len(footprint)
    cells = []
    for level in reversed(range(layers)):
        if kind == 13:
            block = np.arange(6)+n*level
        else:
            block = [n*(level+z) + {(0,0):0, (1,0):1, (1,1):2, (0,1):3}[x,y] for x,y,z in coords]
        cells.append(str(kind)+" "+" ".join(map(str, block)))
    points = [(x,y,z) for z in (0, .1, .22, .364)[:layers+1] for x,y in footprint]
    surfaces = ["MARKER_TAG= base", "MARKER_ELEMS= 1", "9 2 1 0 3" if n == 4 else "5 1 0 2"]
    if side:
        surfaces += ["MARKER_TAG= edge", f"MARKER_ELEMS= {layers}"] + [
            f"9 {i*n} {i*n+1} {(i+1)*n+1} {(i+1)*n}" for i in range(layers)]
    mesh = tmp_path/"block.su2"
    mesh.write_text("\n".join(["NDIME= 3", f"NELEM= {layers}", *cells, f"NPOIN= {len(points)}",
                              "% ordered points", *[f"{x} {y} {z} {i} % p" for i,(x,y,z) in enumerate(points)],
                              f"NMARK= {1+int(side)}", *surfaces])+"\n")
    path = tmp_path/"wall.csv"
    path.write_text("x,y,z,Y_Plus\n"+"".join(f"{x},{y},0,{2 if i == 0 else .5}\n"
                                           for i,(x,y) in reversed(list(enumerate(footprint)))))
    return mesh, read_result_table(path)


def reviewed(mesh, table, count=2):
    return review_su2_mesh(mesh, walls=["base"], plan=plan(count=str(count)), unit="mm", table=table)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("reverse", (True, False))
def test_all_hex_face_pairs_and_depth_cap(tmp_path, axis, reverse):
    mesh, table = build(tmp_path, axis=axis, reverse=reverse)
    row = reviewed(mesh, table)["coverage"]["markers"]["base"]
    assert row["depth"] == [dict(layers=2, faces=1, area=1.)]
    assert row["hex_faces"] == 1 and row["hex_area"] == 1
    assert row["unsupported_area"] == row["y_plus_area"] == 0
    assert row["first_mm"]["mean"] == pytest.approx(.1)
    assert row["total_mm"]["mean"] == pytest.approx(.22)
    assert row["max_growth"] == pytest.approx(1.2)
    short = reviewed(mesh, table, 4)
    row = short["coverage"]["markers"]["base"]
    assert row["short_area"] == row["covered_area"] == 1
    assert row["example_gap"]["layers"] == 3
    with pytest.raises(ValueError, match="short"):
        preview(short, plan(count="4"))


@pytest.mark.parametrize("kind", (12, 13))
def test_correction_keeps_skin_outer_cells_and_input(tmp_path, kind):
    mesh, table = build(tmp_path, kind=kind)
    old = mesh.read_bytes()
    report = reviewed(mesh, table)
    output = tmp_path/"resized.su2"
    revised = remesh(report, plan(), table, output)
    row = revised["coverage"]["markers"]["base"]
    assert row["first_mm"]["mean"] == pytest.approx(.045)
    assert "solved" not in revised["coverage"] and "y_plus_area" not in row
    assert revised["correction"]["moved_points"] == (3 if kind == 13 else 4)
    assert revised["correction"]["affected_cells"][str(kind)]["cells"] == 2
    assert revised["correction"]["expected_peak"] == pytest.approx(.9)
    assert revised["numerical_qualification"] == "not_assessed"
    original = report["coverage"]["markers"]["base"]
    assert row["total_mm"] == pytest.approx(original["total_mm"], abs=1e-14)
    n = 3 if kind == 13 else 4
    def coordinates(path):
        return [line for line in path.read_bytes().splitlines() if line.endswith(b"% p")]
    a, b = coordinates(mesh), coordinates(output)
    assert len(a) == len(b) == 4*n and a[:n] == b[:n] and a[2*n:] == b[2*n:]
    assert json.loads(export_review(revised, tmp_path/"review.json").read_text()) == revised
    assert mesh.read_bytes() == old and output.read_bytes() != old
    assert output.read_bytes().split(b"NMARK=")[1] == old.split(b"NMARK=")[1]
    with pytest.raises(ValueError, match="new .su2"):
        remesh(report, plan(), table, output)


def test_recheck_refuses_changed_values_plan_mesh_and_cancel(tmp_path):
    source, table = build(tmp_path)
    report = reviewed(source, table)
    target = tmp_path/"new.su2"
    changed = dict(table.numeric)
    changed[table.y_plus] = (.45, *changed[table.y_plus][1:])
    with pytest.raises(ValueError, match="changed"):
        remesh(report, plan(), replace(table, numeric=changed), target)
    with pytest.raises(ValueError):
        remesh(report, plan(target=".5"), table, target)
    def stop():
        raise RuntimeError("stop")
    with pytest.raises(RuntimeError, match="stop"):
        remesh(report, plan(), table, target, checkpoint=stop)
    source.write_text(source.read_text()+"% changed\n")
    with pytest.raises(ValueError, match="changed"):
        remesh(report, plan(), table, target)
    assert not target.exists()


def test_weighted_hex_area_partial_coverage_and_unmatched_quad(tmp_path):
    # A 1 by 1 stack with two layers and a 3 by 1 stack with one layer.
    points = [(x, y, z) for z in (0, .1, .22) for y in (0, 1) for x in (0, 1, 4)]
    path = tmp_path/"strip.su2"
    path.write_text("NDIME= 3\nNELEM= 3\n12 1 2 5 4 7 8 11 10\n"
                    "12 6 7 10 9 12 13 16 15\n12 0 1 4 3 6 7 10 9\nNPOIN= 18\n"
                    + "".join(f"{x} {y} {z}\n" for x,y,z in points)
                    + "NMARK= 1\nMARKER_TAG= base\nMARKER_ELEMS= 2\n9 1 2 5 4\n9 3 4 1 0\n")
    csv = tmp_path/"values.csv"
    csv.write_text("x,y,z,Y_Plus\n"+"".join(f"{x},{y},{z},{2 if x == 4 else .5}\n"
                                            for x,y,z in points[:6]))
    row = reviewed(path, read_result_table(csv))["coverage"]["markers"]["base"]
    assert row["short_faces"] == row["requested_faces"] == 1
    assert row["short_area"] == .75 and row["requested_area"] == row["y_plus_area"] == .25
    assert row["example_gap"]["xyz"] == [2.5, .5, 0.]
    path.write_text(path.read_text().replace("NELEM= 3\n12 1 2 5 4 7 8 11 10\n", "NELEM= 2\n"))
    row = reviewed(path, read_result_table(csv))["coverage"]["markers"]["base"]
    assert row["unsupported_quads"] == 1 and row["unsupported_area"] == .75
    assert row["depth"] == [dict(layers=2, faces=1, area=.25)]


def test_joined_prism_and_hex_share_two_columns(tmp_path):
    # Five vertices per plane, including the two shared ones on x=1.
    footprint = [(0,0), (1,0), (1,1), (0,1), (3,0)]
    source = tmp_path/"joined.su2"
    data = ("NDIME= 3\nNELEM= 4\n12 0 1 2 3 5 6 7 8\n13 6 9 7 11 14 12\n"
            "12 5 6 7 8 10 11 12 13\n13 1 4 2 6 9 7\nNPOIN= 15\n"
            + "".join(f"{x} {y} {z}\n" for z in (0, .1, .22) for x,y in footprint)
            + "NMARK= 1\nMARKER_TAG= base\nMARKER_ELEMS= 2\n5 2 4 1\n9 3 2 1 0\n")
    source.write_text(data)
    wall = tmp_path/"joined.csv"
    wall.write_text("x,y,z,y+\n"+"".join(f"{x},{y},0,{2 if x == 3 else .6}\n" for x,y in footprint))
    table = read_result_table(wall)
    report = reviewed(source, table)
    measured = report["coverage"]["markers"]["base"]
    assert measured["hex_area"] == measured["y_plus_area"] == .5
    revised = remesh(report, plan(), table, tmp_path/"joined-new.su2")
    change = revised["correction"]
    assert change["moved_points"] == 5
    assert {k:v["cells"] for k,v in change["affected_cells"].items()} == {"12":2, "13":2}
    assert revised["coverage"]["markers"]["base"]["first_mm"]["min"] == pytest.approx(.045)
    source.write_text(data.replace("NELEM= 4\n", "NELEM= 5\n14 0 1 6 5 8\n"))
    with pytest.raises(ValueError, match="pyramid"):
        remesh(reviewed(source, table), plan(), table, tmp_path/"unsupported.su2")
    assert not (tmp_path/"unsupported.su2").exists()


def test_no_correction_at_target_or_inside_receipt(tmp_path):
    path, table = build(tmp_path)
    values = dict(table.numeric)
    values[table.y_plus] = (.5,)*4
    with pytest.raises(ValueError, match="meets"):
        preview(reviewed(path, replace(table, numeric=values)), plan())
    (tmp_path/"receipt.json").write_text("{}")
    with pytest.raises(ValueError, match="sealed"):
        remesh(reviewed(path, table), plan(), table, tmp_path/"child.su2")


@pytest.mark.parametrize("mutation", ("winding", "overlap", "inverted", "degenerate", "section", "crease"))
def test_fail_closed(tmp_path, mutation):
    source, table = build(tmp_path)
    data = source.read_text()
    if mutation == "winding":
        data = data.replace("9 2 1 0 3", "9 2 0 1 3")
    if mutation == "overlap":
        data = data.replace("MARKER_ELEMS= 1\n9 2", "MARKER_ELEMS= 2\n9 0 1 5 4\n9 2")
    if mutation == "inverted":
        data = data.replace("12 0 1 2 3 4 5 6 7", "12 0 3 2 1 4 7 6 5")
    if mutation == "degenerate":
        data = data.replace("0 0 0.1 4", "0 0 0 4")
    if mutation == "section":
        data += "NPERIODIC= 1\n"
    if mutation == "crease":
        data = data.replace("0 0 0.1 4", "0 .01 0.1 4")
    assert data != source.read_text()
    source.write_text(data)
    target = tmp_path/"new.su2"
    with pytest.raises(ValueError):
        remesh(reviewed(source, table), plan(), table, target)
    assert not target.exists()


def test_installed_corrected_mesh_workflow(tmp_path, root, ui, monkeypatch):
    source, table = build(tmp_path)
    target = tmp_path/"corrected.su2"
    dialog = open_dialog(ui)
    ui.run3d_frame.mesh.set(str(source))
    ui.run3d_frame.walls.set("base")
    ui.view_table_frame.table = table
    window = dialog.coverage()
    window.compare.set(True)
    window.unit.set("mm")
    window.current()
    finish(window, root)
    assert "quad faces" in window.summary()
    assert window.correct_button.instate(["!disabled"])
    monkeypatch.setattr("tkinter.messagebox.askokcancel", lambda *a, **k: False)
    window.correct_button.invoke()
    assert not window.busy
    monkeypatch.setattr("tkinter.messagebox.askokcancel", lambda *a, **k: True)
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(target))
    window.correct_button.invoke()
    finish(window, root)
    assert window.report["correction"]["factor"] == pytest.approx(.45)
    assert target.is_file() and window.correct_button.instate(["disabled"])
    assert ui.run3d_frame.mesh.get() == str(source) and ui.view_table_frame.table is table
    assert ui.run_process is None
    window.current()
    finish(window, root)
    ui.view_table_frame.table = None
    window.correct_button.invoke()
    assert window.report is None and "changed" in window.message.get()
    window.destroy()


def test_archived_hex_pair():
    # Re-integrate using the four corner samples of each nonuniform panel.
    folder = Path(__file__).resolve().parents[2]/"validation/layer_sizing/hex"
    report = json.loads((folder/"summary.json").read_bytes())
    with (folder/"wall.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 339 and {float(r["y"]) for r in rows} == {0.}
    xs, zs = (sorted({float(r[k]) for r in rows}) for k in ("x", "z"))
    assert len(xs) == 113 and len(zs) == 3
    a, b = report["original"], report["corrected"]
    step = report["correction"]
    assert a["sha256"]["case.cfg"] == b["sha256"]["case.cfg"]
    assert step["parent_sha256"] == a["sha256"]["mesh.su2"] != b["sha256"]["mesh.su2"]
    assert step["fixed_depth"] == 36 and step["moved_points"] == 339*35
    assert step["affected_cells"]["12"]["minimum_bound"] > 0
    assert step["factor"] == pytest.approx(.9/a["wall"]["peak_y_plus"])
    assert b["wall"]["first_mm"]["mean"] == pytest.approx(a["wall"]["first_mm"]["mean"]*step["factor"])
    assert a["wall"]["total_mm"] == pytest.approx(b["wall"]["total_mm"])
    for tag in ("original", "corrected"):
        sample = report[tag]
        wall = sample["wall"]
        assert sample["iterations"] == 1201 and sample["cells"] == 26112
        assert set(sample["nonfinite"]) <= {"Buffet"}
        assert wall["requested_faces"] == wall["hex_faces"] == 224
        assert wall["requested_area"] == 1 and wall["unsupported_area"] == 0
        yplus = {(float(r["x"]), float(r["z"])): float(r[tag]) for r in rows}
        assert max(yplus.values()) == wall["peak_y_plus"]
        assert sum(y > 1 for y in yplus.values()) == sample["above"]
        area = sum((x1-x0)*(z1-z0) for x0,x1 in zip(xs, xs[1:]) for z0,z1 in zip(zs, zs[1:])
                   if max(yplus[x,z] for x in (x0,x1) for z in (z0,z1)) <= 1)
        assert area/.08 == pytest.approx(wall["y_plus_area"], abs=1e-7)
    assert b["wall"]["peak_y_plus"] < a["wall"]["peak_y_plus"]
    assert b["wall"]["y_plus_area"] > a["wall"]["y_plus_area"]


@pytest.mark.skipif(not os.getenv("WHISPER_HEX_PAIR"), reason="Retained matched native plate runs")
def test_native_hex_pair(tmp_path):
    root = Path(os.environ["WHISPER_HEX_PAIR"])
    mesh = root/"original"/"mesh.su2"
    table = read_result_table(mesh.with_name("wall.vtu"))
    p = plan(count="")
    original = review_su2_mesh(mesh, walls=["viscous_solid"], plan=p, table=table)
    candidate = remesh(original, p, table, tmp_path/"candidate.su2")
    actual = root/"corrected"/"mesh.su2"
    assert (tmp_path/"candidate.su2").read_bytes() == actual.read_bytes()
    revised = review_su2_mesh(actual, walls=["viscous_solid"], plan=p, table=read_result_table(actual.with_name("wall.vtu")))
    assert candidate["source_sha256"] == revised["source_sha256"]
    before, after = [r["coverage"]["markers"]["viscous_solid"] for r in (original, revised)]
    assert before["hex_faces"] == after["hex_faces"] == 224
    assert after["peak_y_plus"] < before["peak_y_plus"]


@pytest.mark.skipif(not os.getenv("WHISPER_HEX_PAIR"), reason="Retained 3D plate and native wall VTU")
def test_native_hex_desktop_round_trip(tmp_path, root, ui, monkeypatch):
    case = Path(os.environ["WHISPER_HEX_PAIR"])
    parent = case/"original"/"mesh.su2"
    output = tmp_path/"saved.su2"
    dialog = open_dialog(ui)
    dialog.inputs["count"].set("36")
    ui.run3d_frame.mesh.set(str(parent))
    ui.run3d_frame.walls.set("viscous_solid")
    table = ui.view_table_frame.table = read_result_table(parent.with_name("wall.vtu"))
    window = dialog.coverage()
    window.compare.set(True)
    window.current()
    finish(window, root, timeout=90)
    assert window.report["coverage"]["solved"]["vertices"] == 339
    assert window.correct_button.instate(["!disabled"])
    monkeypatch.setattr("tkinter.messagebox.askokcancel", lambda *a, **k: True)
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(output))
    window.correct_button.invoke()
    finish(window, root, timeout=90)
    assert output.read_bytes() == (case/"corrected"/"mesh.su2").read_bytes()
    assert ui.run3d_frame.mesh.get() == str(parent) and ui.view_table_frame.table is table
    assert ui.run_process is None
    window.destroy()
