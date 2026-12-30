"""OpenFOAM setup sees zero positional parameters even for file imports."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from whisper.qualification import native_wing, wing_flow
from whisper.slipstream import foamshim, runtime


def test_all_launchers_isolate_setup_arguments():
    assert native_wing.FOAM_EXEC == wing_flow.FOAM_EXEC == runtime.FOAM_EXEC
    assert runtime.FOAM_SETUP.startswith('readonly -a _whisper_argv=("$@"); set --; source ')
    for command in (runtime._PROBE, runtime.FOAM_EXEC, foamshim.BOOT):
        assert command.startswith(runtime.FOAM_SETUP)
        assert command.count('"$@"') == 1


@pytest.mark.parametrize("tool", ["gmshToFoam", "fluent3DMeshToFoam"])
def test_import_argument_is_passed_separately(tmp_path, monkeypatch, tool):
    case = tmp_path / "space in case"
    case.mkdir()
    monkeypatch.setenv("WHISPER_SLIPSTREAM_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("WHISPER_FOAM_ROOT", "/opt/foam")
    monkeypatch.setattr(sys, "argv", ["openfoam", "-c", f"cd '{case}' && {tool} 'input file.msh'"])
    seen = []
    monkeypatch.setattr(os, "execvp", lambda exe, args: seen.append((exe, args)))
    foamshim.main()
    assert seen == [("bash", ["bash", "--noprofile", "--norc", "-c", foamshim.BOOT,
                              "whisper-foam", "/opt/foam", str(case.resolve()), tool, "input file.msh"])]


@pytest.mark.skipif(os.name == "nt", reason="Runs inside the Linux environment that loads OpenFOAM")
def test_bash_keeps_setup_and_tool_arguments_separate(tmp_path):
    root = tmp_path / "installation"
    (root / "etc").mkdir(parents=True)
    case = tmp_path / "space in case"
    case.mkdir()
    data = case / "input file.msh"
    data.write_bytes(b"data-only\n")
    setup = root / "etc/bashrc"
    setup.write_text('[[ "$#" == 0 ]] || return 19\nexport WM_PROJECT_VERSION=v2612 WM_PROJECT_DIR="${_whisper_argv[0]}"\nexport WHISPER_SETUP_OK=yes\nset -- changed\n')
    tool = Path(sys.executable).resolve()
    code = ("import json, os, sys; from pathlib import Path; "
            "print(json.dumps([os.environ['WHISPER_SETUP_OK'], sys.argv[1:], Path.cwd().name]))")
    for boot, prefix in ((runtime.FOAM_EXEC, []), (foamshim.BOOT, [str(case)])):
        result = subprocess.run(["bash", "--noprofile", "--norc", "-c", boot, "test", str(root),
                                 *prefix, str(tool), "-c", code, data.name, "-allGeometry"],
                                cwd=tmp_path if prefix else case, capture_output=True, text=True,
                                timeout=10, check=True)
        assert json.loads(result.stdout) == ["yes", [data.name, "-allGeometry"], case.name]
    setup.write_text("return 1\n")
    result = subprocess.run(["bash", "--noprofile", "--norc", "-c", runtime.FOAM_EXEC,
                             "test", str(root), str(tool), "-V"], timeout=10)
    assert result.returncode == 71
