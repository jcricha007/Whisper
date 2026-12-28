import json

import pytest

from whisper import paraview_review as review


def vtu(piece_body="", extra=""):
    return (f'<VTKFile type="UnstructuredGrid"><UnstructuredGrid>'
            f'<Piece NumberOfPoints="4" NumberOfCells="1">{piece_body}</Piece>'
            f'</UnstructuredGrid>{extra}</VTKFile>').encode()


def test_distinguishes_same_name_point_and_cell(tmp_path, capsys):
    path = tmp_path / "reference.vtu"
    path.write_bytes(vtu(
        '<PointData><DataArray Name="Pressure" type="Float32">1 2 3 4</DataArray></PointData>'
        '<CellData><DataArray Name="Pressure" type="Float32">5</DataArray></CellData>'
        '<CellData><DataArray Name="Velocity" type="Float64" NumberOfComponents="3">1 0 0</DataArray></CellData>'))
    before = path.read_bytes()
    assert review.main([str(path), "--mesh-unit", "m", "--frame", "fixture X/Y/Z"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [(a["association"], a["name"], a["components"]) for a in result["pieces"][0]["arrays"]] == [
        ("point", "Pressure", 1), ("cell", "Pressure", 1), ("cell", "Velocity", 3)]
    assert result["mesh_unit_user_declared"] == "m"
    assert result["coordinate_frame_user_declared"] == "fixture X/Y/Z"
    assert "metadata_only" in result["scope"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("encoding,tail", [("raw", b"\x00\xff"), ("base64", b"YQ==")])
def test_appended_payload_not_interpreted(tmp_path, encoding, tail):
    path = tmp_path / "flow.vtu"
    prefix = vtu('<PointData><DataArray Name="Density" type="Float32" format="appended" offset="0"/></PointData>')
    path.write_bytes(prefix.removesuffix(b"</VTKFile>") + f'<AppendedData encoding="{encoding}">_'.encode()
                     + tail * (review.MAX_HEADER_BYTES + 1) + b"</AppendedData></VTKFile>")
    result = review.describe(path)
    assert result["appended_encoding"] == encoding
    assert result["mesh_unit_user_declared"] is None
    assert result["coordinate_frame_user_declared"] is None
    assert result["pieces"][0]["arrays"][0]["storage"] == "appended"


@pytest.mark.parametrize(("raw", "message"), [
    (b'<!DOCTYPE VTKFile [<!ENTITY e SYSTEM "file:///missing">]>' + vtu(), "entity"),
    (b'<VTKFile type="PUnstructuredGrid"/>', "serial"),
    (vtu().replace(b'NumberOfCells="1"', b'NumberOfCells="-1"'), "cell count"),
    (vtu().removesuffix(b"</VTKFile>"), "incomplete"),
    (vtu('<PointData><DataArray Name="P" type="Float32" format="appended"/></PointData>'),
     "appended metadata"),
    (vtu('<CellData>' + '<DataArray Name="P" type="Float32"/>' * 2 + '</CellData>'),
     "duplicate"),
])
def test_refuses_unsupported_or_malformed_metadata(tmp_path, raw, message):
    path = tmp_path / "flow.vtu"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=message):
        review.describe(path)


def test_byte_limit_and_non_file(tmp_path, monkeypatch):
    path = tmp_path / "flow.vtu"
    path.write_bytes(vtu())
    monkeypatch.setattr(review, "MAX_HEADER_BYTES", 20)
    with pytest.raises(ValueError, match="review limit"):
        review.describe(path)
    folder = tmp_path / "not-a-file.vtu"
    folder.mkdir()
    with pytest.raises(ValueError, match="regular"):
        review.describe(folder)


def test_grid_field_and_piece_separation(tmp_path):
    path = tmp_path / "pieces.vtu"
    raw = vtu().replace(b'<Piece', b'<FieldData><DataArray Name="TimeValue" type="Float64"/></FieldData><Piece')
    raw = raw.replace(b'</UnstructuredGrid>', b'<Piece NumberOfPoints="2" NumberOfCells="0"/></UnstructuredGrid>')
    path.write_bytes(raw)
    result = review.describe(path)
    assert result["grid_fields"][0]["association"] == "field"
    assert [p["points"] for p in result["pieces"]] == [4, 2]


def test_selected_vtu_replaced_during_open_does_not_describe_new_file(tmp_path, monkeypatch):
    import os

    from whisper import paraview_review

    xml = b'<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="1" NumberOfCells="0"/></UnstructuredGrid></VTKFile>'
    selected = tmp_path / "flow.vtu"
    replacement = tmp_path / "replacement.vtu"
    selected.write_bytes(xml)
    replacement.write_bytes(xml.replace(b'Points="1"', b'Points="2"'))
    stamp = selected.stat().st_mtime_ns
    os.utime(replacement, ns=(stamp, stamp))
    open_file = os.open

    def replace_first(path, flags):
        os.replace(replacement, selected)
        return open_file(path, flags)

    monkeypatch.setattr(paraview_review.os, "open", replace_first)
    with pytest.raises(ValueError, match="changed before review"):
        paraview_review.describe(selected)


def test_selected_vtu_rename_after_open_does_not_describe_old_file(tmp_path, monkeypatch):
    import os

    from whisper import paraview_review

    path = tmp_path / "flow.vtu"
    path.write_bytes(b'<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="1" NumberOfCells="0"/></UnstructuredGrid></VTKFile>')
    original_create = paraview_review.expat.ParserCreate

    class ReplaceAtParse:
        def __init__(self):
            object.__setattr__(self, "p", original_create())
            object.__setattr__(self, "pending", True)

        def __setattr__(self, key, value):
            setattr(self.p, key, value)

        def Parse(self, raw, final):
            if self.pending:
                try:
                    os.replace(path, path.with_name("moved.vtu"))
                except PermissionError:
                    pytest.skip("This platform does not allow replacement of an open file")
                object.__setattr__(self, "pending", False)
            return self.p.Parse(raw, final)

    monkeypatch.setattr(paraview_review.expat, "ParserCreate", ReplaceAtParse)
    with pytest.raises(ValueError, match="removed during review"):
        paraview_review.describe(path)
