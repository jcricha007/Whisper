"""Start the standalone WHISPER workbench from this checkout."""

from pathlib import Path
import os
import sys


ROOT = Path(__file__).resolve().parent
SOURCES = (ROOT / "aero/whisper/src", ROOT / "software/owned-process/src")


def check():
    """Verify local Python interfaces and bundled data without starting a solver."""
    import json
    import tkinter

    import gmsh
    import matplotlib
    import numpy
    import scipy
    import yaml
    import oxcart_owned_process as owner
    import whisper
    from whisper.airframe_sample import sample_preview
    from whisper.slipstream import verify_vendor
    from whisper.workbench.cfd_ui import CfdUI

    for package, source in zip((whisper, owner), SOURCES):
        if not Path(package.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"{package.__name__} was loaded from outside this checkout")
    owner.require_mesh_compatible()
    owner.require_openmp_compatible()
    if sys.platform == "win32" and (gmsh.__version__, numpy.__version__) != ("4.15.2", "2.3.5"):
        raise RuntimeError("Windows STEP meshing requires Gmsh 4.15.2 and NumPy 2.3.5")
    preview = sample_preview()
    if not preview["curves"]:
        raise ValueError("Vulcan preview has no curves")
    snapshot = verify_vendor()
    print(json.dumps({
        "whisper": whisper.__version__,
        "workbench": CfdUI.__name__,
        "owned_process": owner.__version__,
        "tk": tkinter.TkVersion,
        "gmsh": gmsh.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
        "slipstream_files_verified": len(snapshot["files"]),
        "vulcan_preview_curves": len(preview["curves"]),
        "solver_run": False,
    }, indent=2))
    return 0


def main():
    # Workers launched with python -m need the same sources as their parent.
    paths = [str(path) for path in SOURCES]
    sys.path[:0] = paths
    previous = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + ([previous] if previous else []))
    if sys.argv[1:2] == ["--valinor"]:
        from whisper.portable import main as transfer
        return transfer(sys.argv[2:])
    if sys.argv[1:] == ["--check"]:
        try:
            return check()
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"WHISPER setup check failed: {exc}", file=sys.stderr)
            return 1
    if sys.argv[1:] in (["--help"], ["-h"]):
        print("Usage: python run_whisper.py [--check | --version | --help | --valinor COMMAND]")
        print("Use --valinor --help for SKYFALL import and portable project copies.")
        print("No arguments opens the desktop. Use python -m whisper.cli --help for CLI tools.")
        return 0
    from whisper.__main__ import main as launch

    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
