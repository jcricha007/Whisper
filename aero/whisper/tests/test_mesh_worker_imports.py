"""Check the Windows STEP worker's import closure without a desktop or Gmsh."""
from pathlib import Path
import shutil
import subprocess
import sys

from whisper.mesh_capsule import WORKER_FILES


def test_mesh_worker_imports_from_only_declared_payload(tmp_path):
    source = Path(__file__).resolve().parents[1]/"src/whisper"
    for relative in WORKER_FILES:
        target = tmp_path/"whisper"/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/relative, target)
    # -I removes the working directory and PYTHONPATH, -S excludes installed
    # packages that would mask a missing module in the staged worker.
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "from whisper.workbench.cfd_mesh3d import Mesh3dSettings, generate_step_mesh, step_reference_length; "
            "Mesh3dSettings()")
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(tmp_path)],
                   cwd=tmp_path, timeout=30, check=True)
