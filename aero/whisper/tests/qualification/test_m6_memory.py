"""The WSL limit, host reserve and cgroups constrain the same allocation."""
import json
import math
import os
from pathlib import Path
import runpy
import subprocess

import pytest

if not (Path(__file__).resolve().parents[2] / "validation/m6_recovery/wall-sectors.json").is_file():
    pytest.skip("Requires the separate WHISPER validation archive (m6_recovery/wall-sectors.json)", allow_module_level=True)


CHECK = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/check_m6_memory.py"))
GIB = CHECK["GIB"]
MODEL = json.loads((CHECK["DATA"] / "wall-sectors.json").read_bytes())


def test_recorded_guest_alone_rules_out_allocation(capsys):
    assert CHECK["main"](["--recorded"]) == 2
    report = json.loads(capsys.readouterr().out)
    result = report["screen"]
    assert report["snapshot"] == "recorded" and report["wall_treatment"] == "wall_resolved"
    assert result["guest_only_max_cells"] == 18536942
    assert result["available_cell_budget"] == 11834983
    assert result["model_bytes_per_cell"] == 1742 and result["fixed_bytes"] == 86182912
    assert result["guest_required_gib"] == pytest.approx(369.13903618)
    assert result["guest_required_gib"] * GIB > 260 * result["required_cells"]
    assert result["host_alone_blocks"] and result["guest_total_too_small"]
    assert result["cgroup_blocks"] is None
    assert result["max_bytes_per_cell"] == 90
    assert result["first_ten_cells"] == 152289280
    assert result["first_ten_over_budget_cells"] == 140454297
    assert result["remaining_after_first_ten_cells"] == 0
    assert result["first_ten_gib"] > result["guest_available_gib"]
    assert result["guest_available_gib"] < 31 < result["guest_required_gib"]
    assert not result["fits_snapshot"] and not result["flow_authorized"]


def test_capacity_does_not_admit_flow():
    host = dict(total=64 * GIB, available=64 * GIB)
    linux = dict(total=60 * GIB, available=56 * GIB, cgroup_available=None)
    assert not CHECK["screen"](MODEL, host, linux)["fits_snapshot"]
    modeled = json.loads((CHECK["DATA"] / "wall-function-sectors.json").read_bytes())
    sample = CHECK["screen"](modeled, host, linux)
    assert sample["fits_snapshot"] and not sample["flow_authorized"]
    assert sample["first_ten_over_budget_cells"] == 0
    assert sample["remaining_after_first_ten_cells"] > 0
    with pytest.raises(ValueError, match="Inconsistent"):
        invalid = dict(MODEL["memory"], cells_first_ten=MODEL["memory"]["cells_total"])
        CHECK["screen"](dict(MODEL, memory=invalid), host, linux)
    needed = modeled["memory"]["cells_total"] * 1742 + 86182912
    assert CHECK["screen"](modeled, host, dict(linux, cgroup_available=needed))["fits_snapshot"]
    limited = CHECK["screen"](modeled, host, dict(linux, cgroup_available=needed - 1))
    assert limited["limiting_factor"] == "cgroup_available" and not limited["fits_snapshot"]
    with pytest.raises(ValueError):
        CHECK["screen"](MODEL, host, dict(linux, available=61 * GIB))


@pytest.mark.skipif(not os.getenv("WHISPER_WING_REPLAY"), reason="Requires retained level 4 solve")
def test_optimistic_pitch_still_exceeds_snapshot():
    """Remove end penalties, scale cap and rounding, while retaining the missing-area reserve."""
    sector = runpy.run_path(str(CHECK["DATA"].parents[1] / "scripts/m6_wall_sectors.py"))
    root = Path(os.environ["WHISPER_WING_REPLAY"])
    assert sector["DIGEST"](root / "receipt.json") == MODEL["source_receipt_sha256"]
    wall = sector["P"]["inspect_wing"](root)["wall"]
    faces = sector["BUDGET"]["projections"](wall, 1e-6)
    area = math.fsum(a / k**2 for a, k in faces)
    extra = MODEL["memory"]["area_difference_at_minimum_scale"] / sector["LOW"]**2
    pitch = sector["PITCH"] * 1e-6
    ten = math.ceil(10 * (area + extra) / pitch**2)
    assert ten == 110496942
    recorded = json.loads((CHECK["DATA"] / "sector-memory.json").read_bytes())
    result = CHECK["screen"](MODEL, recorded["windows"], recorded["ubuntu"])
    assert result["available_cell_budget"] < ten < result["first_ten_cells"]


def test_probe_denial_never_uses_recorded_capacity(monkeypatch):
    def denied(cmd, **kwargs):
        msg = "Access is denied.\r\nError code: Wsl/E_ACCESSDENIED\r\n".encode("utf-16-le")
        return subprocess.CompletedProcess(cmd, 1, msg, b"")

    monkeypatch.setattr(subprocess, "run", denied)
    with pytest.raises(ValueError, match="Wsl/E_ACCESSDENIED"):
        CHECK["live_guest"]("Ubuntu-24.04")
    with pytest.raises(ValueError, match="Invalid WSL distribution"):
        CHECK["live_guest"]("--all")


def test_live_snapshot_uses_mapped_script_and_current_guest(monkeypatch):
    seen = []
    data = dict(total=20 * GIB, available=17 * GIB, cgroup_available=10 * GIB)

    def success(cmd, **kwargs):
        seen.append(cmd)
        result = b"/mnt/c/folder with spaces/test.py\n" if len(seen) == 1 else json.dumps(data).encode()
        return subprocess.CompletedProcess(cmd, 0, result, b"")

    monkeypatch.setattr(subprocess, "run", success)
    assert CHECK["live_guest"]("Ubuntu-24.04") == data
    assert seen[1][-4:] == ["python3", "-I", "/mnt/c/folder with spaces/test.py", "--guest"]
    sample = CHECK["screen"](MODEL, dict(total=64 * GIB, available=64 * GIB), data)
    assert sample["cgroup_blocks"] and sample["host_alone_blocks"]


def test_guest_obeys_current_and_parent_limits(tmp_path):
    proc = tmp_path / "proc"
    root = tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 8192 kB\nMemAvailable: 4096 kB\nSwapFree: 12345 kB\n")
    (proc / "self/cgroup").write_text("0::/a/b\n")
    (root / "a/b").mkdir(parents=True)
    (root / "memory.max").write_text("max")
    for sub, used in (("a", 900), ("a/b", 800)):
        (root / sub / "memory.max").write_text("1000")
        (root / sub / "memory.current").write_text(str(used))
    assert CHECK["guest"](proc, root) == dict(total=8192*1024, available=4096*1024, cgroup_available=100)
    (root / "a/b/memory.current").write_text("1001")
    assert CHECK["guest"](proc, root)["cgroup_available"] == 0
    (proc / "self/cgroup").write_text("0::/../unsafe\n")
    with pytest.raises(ValueError):
        CHECK["guest"](proc, root)
