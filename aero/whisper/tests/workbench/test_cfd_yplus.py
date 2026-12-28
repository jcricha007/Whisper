"""Wall point distributions, chord coordinates and SU2 output contracts."""

import csv
import math
import os
import subprocess

import pytest

from whisper.workbench.cfd_results import CHORD_AXIS, read_result_table, export_summary, y_plus_summary
from whisper.workbench.cfd_run import parse_config, update_config, wall_visualization_updates
from whisper.workbench.cfd_study_run import surface_y_plus
from whisper.workbench.cfd_view import scan_case_results


def surface_text(values=(9., 2., 3., 4.), *, cell_type=3):
    count = len(values)
    coordinates = "\n".join(f"{2 + 3 * i / (count - 1)} {(.1 if i % 2 else -.1)} 0" for i in range(count))
    return (f"# vtk DataFile Version 3.0\nsurface\nASCII\nDATASET UNSTRUCTURED_GRID\n"
            f"POINTS {count} double\n{coordinates}\nCELLS 1 3\n2 0 1\nCELL_TYPES 1\n{cell_type}\n"
            f"POINT_DATA {count}\nSCALARS Pressure double 1\nLOOKUP_TABLE default\n" +
            " ".join("101325" for _ in values) + "\nSCALARS Y_Plus double 1\nLOOKUP_TABLE default\n" +
            "\n".join(str(v) for v in values) + "\n")


def test_wall_reader_matches_mesh_optimizer_and_uses_all_points(tmp_path):
    path = tmp_path / "surface_flow.vtk"
    path.write_text(surface_text((90., *([1.] * 200))))
    table = read_result_table(path)
    stats, percentile, invalid = y_plus_summary(table, table.indices())
    assert table.spatial and table.default_axis(table.indices()) == CHORD_AXIS
    assert stats.maximum == surface_y_plus(path) == 90
    assert stats.mean == pytest.approx(290 / 201) and stats.count == 201
    assert percentile == 1 and invalid == 0
    assert table.chord_extent() == (2., 3.)
    assert table.chord_positions(2, 3)[-1] == 1
    target = tmp_path / "statistics.csv"
    export_summary(table, target, table.indices(), 1)
    with target.open() as stream:
        row = next(row for row in csv.DictReader(stream) if row["Column"] == "Y_Plus")
    assert float(row["Max"]) == 90 and row["Window"] == "201"
    assert float(row["P95"]) == 1 and "point-weighted" in row["Sampling"]


@pytest.mark.parametrize("alias", ["Y_Plus", "y+", "yplus", "Y_PLUS"])
def test_csv_wall_aliases_are_not_confused_with_y_coordinate(tmp_path, alias):
    path = tmp_path / "surface.csv"
    path.write_text(f"x,y,{alias}\n2,-.1,1\n5,.2,-1\n3,.1,nan\n4,.2,3\n")
    table = read_result_table(path)
    assert table.y_plus == alias and table.groups()["Wall y+"] == [alias]
    stats, percentile, invalid = y_plus_summary(table, table.indices())
    assert stats.count == 2 and stats.mean == 2 and stats.maximum == 3
    assert percentile == pytest.approx(2.9) and invalid == 2 and table.warnings
    assert table.numeric["y"][0] == -.1
    path.write_text("x,y\n0,-.1\n1,.1\n")
    assert read_result_table(path).y_plus is None


def test_invalid_wall_points_stay_unavailable(tmp_path):
    path = tmp_path / "surface.vtk"
    path.write_text(surface_text((math.nan, -1, math.inf, math.nan)))
    table = read_result_table(path)
    stats, percentile, invalid = y_plus_summary(table, table.indices())
    assert stats.count == 0 and math.isnan(stats.maximum) and math.isnan(percentile)
    assert invalid == 4 and table.warnings


def test_empty_yplus_column_remains_visible_as_unavailable(tmp_path):
    path = tmp_path / "surface.csv"
    path.write_text("x,y,Y_Plus\n0,.1,\n1,.2,\n")
    table = read_result_table(path)
    assert table.spatial and table.y_plus == "Y_Plus"
    stats, percentile, invalid = y_plus_summary(table, table.indices())
    assert stats.count == 0 and math.isnan(percentile) and invalid == 2


@pytest.mark.parametrize("text,match", [
    (surface_text(cell_type=10), "surface dataset"),
    (surface_text().replace("ASCII", "BINARY"), "SURFACE_PARAVIEW_ASCII"),
    (surface_text().replace("Y_Plus", "Temperature"), "viscous run"),
    (surface_text().replace("POINT_DATA 4", "POINT_DATA 3"), "scalar per surface point"),
    (surface_text().rsplit("4.0", 1)[0], "incomplete"),
    (surface_text().replace("2.0 -0.1 0", "nan -0.1 0"), "coordinates"),
])
def test_unsupported_or_partial_wall_output_reports_errors(tmp_path, text, match):
    path = tmp_path / "surface.vtk"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        read_result_table(path)


@pytest.mark.parametrize("chord", [0, -1, math.nan, math.inf])
def test_invalid_chord_does_not_produce_misleading_axis(tmp_path, chord):
    path = tmp_path / "surface.vtk"
    path.write_text(surface_text())
    with pytest.raises(ValueError, match="positive chord"):
        read_result_table(path).chord_positions(2, chord)


def test_custom_surface_basename_including_transient_snapshot(tmp_path):
    (tmp_path / "wing_wall_00002.vtk").write_text(surface_text())
    assert scan_case_results(tmp_path, expected_surface_stems=("wing_wall",))[0].kind == "Surface dataset"


def test_output_updates_preserve_custom_fields_and_product_frequencies():
    original = {"SOLVER": "RANS", "OUTPUT_FILES": "( RESTART, PARAVIEW, SURFACE_CSV )",
                "VOLUME_OUTPUT": "( COORDINATES, PRESSURE, MACH )", "OUTPUT_WRT_FREQ": "( 10, 20, 30 )"}
    updates = wall_visualization_updates(original)
    assert updates["OUTPUT_WRT_FREQ"] == "( 10, 20, 30, 30 )"
    assert updates["VOLUME_OUTPUT"] == "( COORDINATES, PRESSURE, MACH, Y_PLUS )"
    assert "SURFACE_PARAVIEW_ASCII" in updates["OUTPUT_FILES"]
    assert wall_visualization_updates({**original, **updates}) == {k: v for k, v in updates.items() if k != "OUTPUT_WRT_FREQ"}
    assert wall_visualization_updates({"SOLVER": "EULER"}) == {}


# Reuse the real model setup and mesh fixtures to exercise normal Run output,
# rather than the optimizer's separate case configuration.
from test_cfd_models import native_mesh, root, ui, select  # noqa: E402,F401


@pytest.mark.parametrize("solver", ["RANS", "INC_RANS", "NAVIER_STOKES"])
def test_manual_viscous_run_exports_wall_distribution(ui, native_mesh, solver):
    folder, _settings = native_mesh
    text = select(ui, solver, "NONE")
    surface = f"wall_{solver.lower()}"
    (folder / "case.cfg").write_text(update_config(text, {"MESH_FILENAME": "mesh.su2", "SURFACE_FILENAME": surface}))
    result = subprocess.run([os.environ["WHISPER_TEST_SU2"], "--threads", "1", "case.cfg"],
                            cwd=folder, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SURFACE_PARAVIEW_ASCII" in parse_config(text)["OUTPUT_FILES"]
    table = read_result_table(folder / f"{surface}.vtk")
    assert table.spatial and len(table.rows) > 10
    assert y_plus_summary(table, table.indices())[0].maximum == surface_y_plus(table.path)
    assert table.chord_extent()[1] == pytest.approx(1)
