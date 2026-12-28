import json

from whisper.paraview_review import main


def test_piece_coverage_is_opt_in_and_distinguishes_declared_shapes(tmp_path, capsys):
    source = tmp_path / "example.vtu"
    source.write_text("""<VTKFile type="UnstructuredGrid"><UnstructuredGrid>
    <Piece NumberOfPoints="1" NumberOfCells="0"><PointData>
    <DataArray Name="sample" type="Float32"/>
    <DataArray Name="label" type="Int32"/>
    </PointData></Piece>
    <Piece NumberOfPoints="1" NumberOfCells="0"><PointData>
    <DataArray Name="sample" type="Float64" NumberOfComponents="2"/>
    </PointData></Piece>
    </UnstructuredGrid></VTKFile>""", encoding="utf-8")
    assert main([str(source)]) == 0
    assert "piece_coverage" not in json.loads(capsys.readouterr().out)
    assert main([str(source), "--piece-coverage"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert [(row["name"], row["declared_in_pieces"], row["piece_count"])
            for row in record["piece_coverage"]] == [("label", [1], 2), ("sample", [1, 2], 2)]
    assert record["piece_coverage"][1]["variants"] == [
        {"type": "Float32", "components": 1, "pieces": [1]},
        {"type": "Float64", "components": 2, "pieces": [2]},
    ]
    assert record["scope"].startswith("metadata_only")
