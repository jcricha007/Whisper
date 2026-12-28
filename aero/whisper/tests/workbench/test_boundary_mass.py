"""Analytical tetrahedron, file-basis guards and real SU2 execution reviews."""
import json
import os
from pathlib import Path
import struct
import time

import numpy as np
import pytest

from whisper.workbench import boundary_mass as flux
from whisper.workbench.attempt_review import read_result_table, review_attempt, review_execution
from whisper.workbench.results_readiness import review_table


MESH = b"""NDIME= 3
NELEM= 1
10 0 1 2 3 0
NPOIN= 4
0 0 0 0
1 0 0 1
0 1 0 2
0 0 1 3
NMARK= 2
MARKER_TAG= wall
MARKER_ELEMS= 1
5 0 1 2
MARKER_TAG= far
MARKER_ELEMS= 3
5 0 1 3
5 0 2 3
5 1 2 3
"""
CFG = dict(SOLVER="EULER", TIME_DOMAIN="NO", SYSTEM_MEASUREMENTS="SI",
           REF_DIMENSIONALIZATION="DIMENSIONAL", VOLUME_FILENAME="flow",
           MARKER_EULER="( wall )", MARKER_FAR="( far )")


def volume(*, slope=0., connect=(0, 1, 2, 3), x=1.):
    raw = bytearray()

    def field(name, dtype, kind, data, width=1):
        offset = len(raw)
        body = np.asarray(data, dtype=dtype).tobytes()
        raw.extend(struct.pack("<Q", len(body)) + body)
        return (f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{width}" '
                f'offset="{offset}" format="appended"/>')

    points = field("", "<f4", "Float32", [[0, 0, 0], [x, 0, 0], [0, 1, 0], [0, 0, 1]], 3)
    momentum = field("Momentum", "<f4", "Float32",
                     [[1, 0, 0], [1+slope, 0, 0], [1, 0, 0], [1, 0, 0]], 3)
    cells = (field("connectivity", "<i4", "Int32", connect) +
             field("types", "u1", "UInt8", [10]) + field("offsets", "<i4", "Int32", [4]))
    header = ('<VTKFile type="UnstructuredGrid" byte_order="LittleEndian" header_type="UInt64">'
              '<UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="1">'
              f'<Points>{points}</Points><Cells>{cells}</Cells><PointData>{momentum}</PointData>'
              '</Piece></UnstructuredGrid><AppendedData encoding="raw">_')
    return header.encode() + raw + b"</AppendedData></VTKFile>"


@pytest.mark.parametrize("slope", [0, 3, -1])
def test_divergence_theorem_with_fluid_outward_sign(slope):
    result = flux.reconstruct(CFG, MESH, volume(slope=slope))
    assert result["markers"]["far"]["incoming_kg_s"] == .5
    assert result["absolute_wall_transport_kg_s"] == 0
    # Integral of div(1 + slope*x, 0, 0) over the unit tetrahedron.
    assert result["net_out_kg_s"] == pytest.approx(slope / 6)
    assert result["imbalance_fraction"] == pytest.approx(abs(slope) / 3)


@pytest.mark.parametrize("bad", [
    volume(x=2), volume(connect=(0, 1, 2, 2)), volume(slope=float("inf")), volume()[:-40],
    volume().replace(b"Momentum", b"Velocity"), volume().replace(b'offset="56"', b'offset="0"'),
    volume().replace(b'NumberOfPoints="4"', b'NumberOfPoints="5"')])
def test_volume_mismatch_or_corruption(bad):
    with pytest.raises(ValueError):
        flux.reconstruct(CFG, MESH, bad)


@pytest.mark.parametrize("change", [dict(TIME_DOMAIN="YES"), dict(SOLVER="RANS"),
                                    dict(SYSTEM_MEASUREMENTS="US"), dict(MARKER_FAR="wall"),
                                    dict(MARKER_EULER="wall,other"), dict(GRID_MOVEMENT="ROTATING_FRAME")])
def test_unsupported_scaling_or_markers_rejected(change):
    with pytest.raises(ValueError):
        flux.reconstruct(CFG | change, MESH, volume())


def test_omitted_boundary_and_oversized_mesh():
    with pytest.raises(ValueError, match="entire VTU exterior"):
        flux.reconstruct(CFG, MESH.replace(b"ELEMS= 3", b"ELEMS= 2").replace(b"5 0 2 3\n", b""), volume())
    with pytest.raises(ValueError, match="200,000"):
        flux.reconstruct(CFG, MESH.replace(b"NELEM= 1", b"NELEM= 200001"), volume())


def test_changing_volume_cannot_produce_measurements(tmp_path):
    report = review_table(None)
    attempt = dict(execution="completed", mesh_sha256="0" * 64)
    flux.attach_flux(report, tmp_path, {}, attempt)
    assert "boundary_mass_estimate" not in report
    (tmp_path / "native_case").mkdir()
    (tmp_path / "native_case/flow.vtu").write_bytes(volume())
    (tmp_path / "native_case/mesh.su2").write_bytes(MESH)
    with pytest.raises(ValueError, match="changed"):
        flux.attach_flux(report, tmp_path, {"native_case/flow.vtu": "0" * 64}, attempt)


def native_pair():
    if not os.environ.get("WHISPER_NATIVE_PAIR"):
        pytest.skip("Requires native SI Euler results.")
    return Path(os.environ["WHISPER_NATIVE_PAIR"])


def test_native_pair_metrics_are_attempt_specific():
    pins = set()
    for name in ("nativeA", "nativeB"):
        root = native_pair() / name / "run"
        table = read_result_table(root / "native_case/history.csv")
        assert "boundary_mass_estimate" not in review_attempt(table)
        result = review_execution(root, boundary_mass=True)
        summary = result["boundary_mass_estimate"]
        assert summary["markers"]["farfield"]["incoming_kg_s"] > 0
        assert next(r["status"] for r in result["checks"] if r["key"] == "conservation") == "partial"
        pins.add(summary["volume_sha256"])
        json.dumps(result, allow_nan=False)
    assert len(pins) == 2


def test_desktop_estimate_and_reset(tmp_path, monkeypatch):
    if os.environ.get("WHISPER_TEST_RESULTS_DESKTOP") != "1":
        pytest.skip("Opt into desktop review.")
    import tkinter as tk
    import weakref
    from whisper.workbench.results_readiness_ui import ResultsReadinessWindow

    table = read_result_table(native_pair() / "nativeA/run/native_case/history.csv")
    output = tmp_path / "review.json"
    monkeypatch.setattr("tkinter.filedialog.asksaveasfilename", lambda **kw: str(output))
    root = tk.Tk()
    root.withdraw()
    try:
        win = ResultsReadinessWindow(root, table)
        window_ref = weakref.ref(win)
        win.flux_toggle.invoke()
        win.verify_attempt()
        end = time.monotonic() + 40
        while win.attempt_poll_id is not None and time.monotonic() < end:
            root.update()
            time.sleep(.02)
        assert "boundary_mass_estimate" in win.report, win.attempt_status.get()
        win.export()
        assert json.loads(output.read_text())["boundary_mass_estimate"] == win.report["boundary_mass_estimate"]
        win.flux_toggle.invoke()
        assert "boundary_mass_estimate" not in win.report
    finally:
        root.destroy()
    del win
    assert window_ref() is None, "Polling retained a closed Results window"
