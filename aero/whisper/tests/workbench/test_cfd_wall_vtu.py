"""Native SU2 volume y+ recovery without including interior flow points."""

import math
import struct

import pytest

from whisper.workbench.cfd_results import CHORD_AXIS, read_result_table, y_plus_summary


def make_volume(tmp_path, *, order="<", header="Q", kind="f", ascii=False,
                volume="flow", surface="surface_flow", suffix="", wall_values=(1., 4., 2.)):
    points = [(9., 9., 0.), (.5, .1, 0.), (8., 8., 0.), (0., .0, 0.),
              (7., 7., 0.), (6., 6., 0.), (5., 5., 0.), (1., -.1, 0.)]
    yplus = [999., wall_values[0], 888., wall_values[1], 777., 666., 555., wall_values[2]]
    coordinate_data = struct.pack(order + kind * 24, *(value for point in points for value in point))
    scalar_data = struct.pack(order + kind * 8, *yplus)
    coords = struct.pack(order + header, len(coordinate_data)) + coordinate_data
    scalars = struct.pack(order + header, len(scalar_data)) + scalar_data
    dtype = "Float32" if kind == "f" else "Float64"
    endian = "LittleEndian" if order == "<" else "BigEndian"
    header_type = "UInt64" if header == "Q" else "UInt32"
    if ascii:
        coordinate_array = f'format="ascii">{" ".join(str(v) for p in points for v in p)}</DataArray>'
        scalar_array = f'format="ascii">{" ".join(str(v) for v in yplus)}</DataArray>'
    else:
        coordinate_array = 'format="appended" offset="0"/>'
        scalar_array = f'format="appended" offset="{len(coords)}"/>'
    xml = (f'<VTKFile type="UnstructuredGrid" byte_order="{endian}" header_type="{header_type}">'
           '<UnstructuredGrid><Piece NumberOfPoints="8" NumberOfCells="0">'
           f'<Points><DataArray type="{dtype}" NumberOfComponents="3" {coordinate_array}</Points>'
           '<Cells><DataArray type="Int32" Name="connectivity" format="ascii"></DataArray>'
           '<DataArray type="Int32" Name="offsets" format="ascii"></DataArray>'
           '<DataArray type="UInt8" Name="types" format="ascii"></DataArray></Cells>'
           f'<PointData><DataArray type="{dtype}" Name="Y_Plus" NumberOfComponents="1" {scalar_array}</PointData>'
           '</Piece></UnstructuredGrid>')
    path = tmp_path / f"{volume}{suffix}.vtu"
    path.write_bytes((xml + '</VTKFile>').encode() if ascii else
                     xml.encode() + b'<AppendedData encoding="raw">\n_' + coords + scalars + b'\n</AppendedData></VTKFile>')
    csv = tmp_path / f"{surface}{suffix}.csv"
    csv.write_text('"PointID","x","y","Density"\n1,.5,.1,42\n3,0,0,42\n7,1,-.1,42\n')
    if volume != "flow" or surface != "surface_flow":
        (tmp_path / "case.cfg").write_text(f"VOLUME_FILENAME= {volume}\nSURFACE_FILENAME= {surface}\n")
    return path, csv


@pytest.mark.parametrize("order,header,kind,ascii", [("<", "Q", "f", False), (">", "I", "d", False),
                                                    ("<", "I", "f", False), ("<", "Q", "d", True)])
def test_reader_maps_wall_ids_and_excludes_interior_values(tmp_path, order, header, kind, ascii):
    path, csv = make_volume(tmp_path, order=order, header=header, kind=kind, ascii=ascii)
    table = read_result_table(path)
    assert table.source_paths == (csv,) and table.numeric["PointID"] == (1., 3., 7.)
    assert table.numeric["Y_Plus"] == (1., 4., 2.)
    assert "Density" not in table.headers
    assert table.default_axis(table.indices()) == CHORD_AXIS
    stats, percentile, invalid = y_plus_summary(table, table.indices())
    assert stats.count == 3 and stats.maximum == 4 and stats.mean == pytest.approx(7 / 3)
    assert percentile == pytest.approx(3.8) and invalid == 0


def test_custom_names_and_transient_pairing_never_mix_snapshot_suffixes(tmp_path):
    path, csv = make_volume(tmp_path, volume="solution", surface="wall", suffix="_00005")
    (tmp_path / "wall_00004.csv").write_text(csv.read_text())
    assert read_result_table(path).source_paths == (csv,)
    csv.unlink()
    with pytest.raises(ValueError, match="matching surface CSV"):
        read_result_table(path)


@pytest.mark.parametrize("text,match", [
    ('PointID,x,y\n1,.6,.1\n', "coordinates do not match"),
    ('PointID,x,y\n1,.5,.1\n1,.5,.1\n', "unique nonnegative"),
    ('PointID,x,y\n99,.5,.1\n', "outside"),
    ('PointID,x,y\n1.5,.5,.1\n', "unique nonnegative"),
    ('Iter,CL\n0,.5\n', "PointID, x and y"),
    ('PointID,x,y\n1,nan,.1\n', "coordinates do not match"),
])
def test_reader_rejects_unsafe_wall_mapping(tmp_path, text, match):
    path, csv = make_volume(tmp_path)
    csv.write_text(text)
    with pytest.raises(ValueError, match=match):
        read_result_table(path)


def test_invalid_wall_values_do_not_become_zeros_or_include_interior(tmp_path):
    path, _csv = make_volume(tmp_path, wall_values=(math.nan, -1, math.inf))
    table = read_result_table(path)
    stats, percentile, invalid = y_plus_summary(table, table.indices())
    assert stats.count == 0 and math.isnan(stats.maximum) and math.isnan(percentile) and invalid == 3
    assert "3 invalid" in " ".join(table.warnings)


@pytest.mark.parametrize("edit,match", [
    (lambda b: b.replace(b'Name="Y_Plus"', b'Name="Temperature"'), "no point y"),
    (lambda b: b.replace(b'<PointData>', b'<CellData>').replace(b'</PointData>', b'</CellData>'), "no point y"),
    (lambda b: b.replace(b'<VTKFile ', b'<VTKFile compressor="vtkZLibDataCompressor" '), "Compressed VTU"),
    (lambda b: b.replace(b'offset="0"', b'offset="999999999"'), "offset is invalid"),
    (lambda b: b.split(b'<AppendedData')[0], "incomplete"),
    (lambda b: b.split(b'<AppendedData')[0] + b'<AppendedData encoding="raw">\n_', "incomplete"),
    (lambda _b: b'', "empty"),
])
def test_unsupported_or_partial_vtu_reports_an_explanation(tmp_path, edit, match):
    path, _csv = make_volume(tmp_path)
    path.write_bytes(edit(path.read_bytes()))
    with pytest.raises(ValueError, match=match):
        read_result_table(path)


def surface_file(tmp_path):
    path = tmp_path / "surface_flow_00300.vtu"
    path.write_text(
        '<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="2">'
        '<Points><DataArray type="Float64" NumberOfComponents="3">0 0 0 1 0 0 1 1 0 0 1 1</DataArray></Points>'
        '<Cells><DataArray type="Int32" Name="connectivity">0 1 2 0 2 3</DataArray>'
        '<DataArray type="Int32" Name="offsets">3 6</DataArray>'
        '<DataArray type="UInt8" Name="types">5 5</DataArray></Cells>'
        '<PointData><DataArray type="Float32" Name="Y_Plus">1 2 3 4</DataArray></PointData>'
        '</Piece></UnstructuredGrid></VTKFile>')
    return path


def test_direct_surface_has_no_volume_ids_and_honours_case_names(tmp_path):
    path = surface_file(tmp_path)
    table = read_result_table(path)
    assert table.headers == ("x", "y", "z", "Y_Plus")
    assert table.numeric["Y_Plus"] == (1., 2., 3., 4.)
    assert table.numeric["z"] == (0., 0., 0., 1.)
    assert not table.source_paths
    (tmp_path/"case.cfg").write_text("VOLUME_FILENAME= surface_flow\nSURFACE_FILENAME= wing\n")
    with pytest.raises(ValueError, match="matching surface CSV"):
        read_result_table(path)
    assert read_result_table(path.rename(tmp_path/"wing.vtu")).numeric == table.numeric


@pytest.mark.parametrize("before,after", [
    (">5 5<", ">10 5<"), (">3 6<", ">3 7<"), ("0 2 3<", "0 2 1<"),
    ("0 2 3<", "0 2 4<"), ("0 2 3<", "0 0 3<"), ("0 2 3<", "0 2<"),
    ('Name="types"', 'Name="other"'), ("</VTKFile>", ""),
])
def test_direct_surface_rejects_volume_incomplete_and_unused_nodes(tmp_path, before, after):
    path = surface_file(tmp_path)
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError):
        read_result_table(path)
