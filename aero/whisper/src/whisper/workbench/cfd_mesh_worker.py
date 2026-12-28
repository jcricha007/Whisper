"""Isolated 2D meshing with native Gmsh output and a completed result record."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .cfd_mesh import MeshSettings, generate_mesh


STAGE_PREFIX = "WHISPER_STAGE: "


def worker_command(request_path: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--mesh2d-worker", str(request_path)]
    return [sys.executable, "-u", "-B", "-m", "whisper.workbench.cfd_mesh_worker", str(request_path)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Whisper 2D mesh worker")
    parser.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    directory = args.request.resolve().parent
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        settings = MeshSettings(**request["settings"])
        # The UI publishes this file only after successful completion. Failed or
        # cancelled jobs cannot overwrite an existing mesh with the same name.
        output = directory / "generated.su2"
        def emit(stage):
            # Windowed packaged apps can have sys.stdout=None. Stage reporting
            # must work even when Python has no console stream.
            with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"stage": stage, "silent_console": sys.stdout is None}) + "\n")
            print(STAGE_PREFIX + stage, flush=True)
        generate_mesh(request["points"], output, settings=settings,
                      show_gui=request["show_gui"],
                      progress=emit)
        result = {"status": "completed", "job_id": request["job_id"]}
        code = 0
    except Exception as exc:
        print(f"Mesh generation failed: {exc}", flush=True)
        result = {"status": "failed", "reason": str(exc)}
        code = 1
    result_path = directory / "result.json"
    temporary = directory / "result.tmp"
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(result_path)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
