"""A successful Compute must not hide which post-compute count gate failed."""
import json
from types import SimpleNamespace

import pytest

from whisper.salome_worker import check_mesh_counts


@pytest.mark.parametrize("nodes,cells,status,exceeded", [
    (0, 0, "empty_mesh", []), (20, 0, "empty_mesh", []),
    (250001, 900000, "limit_exceeded", ["nodes"]),
    (200000, 1000001, "limit_exceeded", ["cells"]),
    (250001, 1000001, "limit_exceeded", ["nodes", "cells"]),
    (250000, 1000000, "count_limits_passed", []),
])
def test_counts_and_exact_reason_survive_post_compute_failure(tmp_path, capsys, nodes, cells, status, exceeded):
    mesh = SimpleNamespace(NbNodes=lambda: nodes, NbVolumes=lambda: cells)
    settings = dict(max_nodes=250000, max_cells=1000000)
    if status == "count_limits_passed":
        assert check_mesh_counts(tmp_path, mesh, settings) == (nodes, cells)
    else:
        with pytest.raises(ValueError) as error:
            check_mesh_counts(tmp_path, mesh, settings)
        assert f"nodes={nodes:,}" in str(error.value) and f"cells={cells:,}" in str(error.value)
        assert ("Mesh is empty" if status == "empty_mesh" else "exceeded post-compute limits") in str(error.value)
    receipt = json.loads((tmp_path / "mesh-counts.json").read_text())
    assert receipt == dict(status=status, nodes=nodes, cells=cells,
                           limits=dict(nodes=250000, cells=1000000), exceeded=exceeded,
                           qualification="not_assessed")
    output = capsys.readouterr().out
    assert f"nodes={nodes:,}" in output and f"cells={cells:,}" in output
