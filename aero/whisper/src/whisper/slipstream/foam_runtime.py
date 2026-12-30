"""VALINOR OpenCFD runtime v1. Kept identical in the standalone packages."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess

VERSION = "2612"
ROOT = "/opt/OpenFOAM/OpenFOAM-v2612"
DISTRO = "Ubuntu"
PROFILE = "opencfd-v2612/1"
TOOLS = ("blockMesh", "checkMesh", "simpleFoam", "snappyHexMesh", "surfaceCheck", "topoSet")

# Keep case paths out of arguments seen by the OpenFOAM setup script.
# Retain the Slipstream variable name for compatibility with existing launchers.
SETUP = (
    'readonly -a _whisper_argv=("$@"); set --; '
    'source "${_whisper_argv[0]}/etc/bashrc" >/dev/null || exit 71; '
    '[[ "$WM_PROJECT_VERSION" == 2612 || "$WM_PROJECT_VERSION" == v2612 ]] || exit 72; '
    '[[ "$WM_PROJECT_DIR" -ef "${_whisper_argv[0]}" ]] || exit 73; '
)
_CHECK = SETUP + r'''
set -o pipefail
root=$(realpath "$WM_PROJECT_DIR") || exit 74
lib=$(realpath "$FOAM_LIBBIN/libOpenFOAM.so") || exit 74
[[ "$lib" == "$root/"* ]] || exit 74
printf 'root\t%s\n' "$root"
sha256sum "$root/etc/bashrc" "$lib" || exit 75
for name in "${_whisper_argv[@]:1}"; do
  file=$(type -P "$name") || exit 76
  file=$(realpath "$file") || exit 76
  [[ "$file" == "$root/"* ]] || exit 76
  banner=$("$file" -help 2>&1) || exit 77
  [[ "$banner" == *www.openfoam.com* ]] || exit 78
  [[ "$banner" =~ (OpenFOAM-|OPENFOAM=|Version:[[:space:]]*)v?2612([^0-9]|$) ]] || exit 78
  printf 'tool\t%s\t%s\n' "$name" "$file"
  sha256sum "$file" || exit 79
done
'''
_RUN = SETUP + r'''
actual=$(sha256sum -- "${_whisper_argv[1]}") || exit 79
[[ "${actual%% *}" == "${_whisper_argv[2]}" ]] || exit 79
exec -- "${_whisper_argv[1]}" "${_whisper_argv[@]:3}"
'''


def inspect(commands=TOOLS):
    requested = tuple(dict.fromkeys(commands))
    if not requested or not set(requested) <= set(TOOLS):
        raise ValueError("Unsupported OpenFOAM tool selection")
    tools = {name: dict(path=None, state="missing") for name in requested}
    record = dict(profile=PROFILE, root=ROOT, version=VERSION, available=False, tools=tools)
    try:
        result = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", _CHECK,
                                 "valinor-probe", ROOT, *requested], capture_output=True,
                                text=True, errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(record, reason=str(exc))
    if result.returncode:
        return dict(record, reason=f"OpenCFD v2612 probe failed ({result.returncode}) at {ROOT}")
    lines = result.stdout.splitlines()
    paths = dict(re.findall(r"^tool\t(\w+)\t(/[^\n\t]+)$", result.stdout, re.M))
    hashes = {p: h for h, p in re.findall(r"^([a-f0-9]{64})  (/[^\n]+)$", result.stdout, re.M)}
    if (not lines or lines[0] != "root\t" + ROOT or set(paths) != set(requested)
            or len(hashes) != len(requested) + 2 or ROOT + "/etc/bashrc" not in hashes
            or not any(p.endswith("/libOpenFOAM.so") for p in hashes)
            or any(not p.startswith(ROOT + "/") for p in hashes)
            or any(p not in hashes or not p.endswith("/" + n) for n, p in paths.items())):
        return dict(record, reason="Incomplete or mixed OpenFOAM installation")
    for name, path in paths.items():
        tools[name].update(path=path, state="ready", sha256=hashes[path])
    tag = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return dict(record, available=True, identities=hashes, fingerprint=tag)


def argv(runtime, command):
    """Use the live probe only. Recheck the executable immediately before exec."""
    name, *args = command
    if not runtime["available"] or name not in TOOLS:
        raise ValueError("OpenCFD v2612 is unavailable")
    tool = runtime["tools"][name]
    return ["/bin/bash", "--noprofile", "--norc", "-c", _RUN, "valinor-run",
            ROOT, tool["path"], tool["sha256"], *args]


if __name__ == "__main__":
    result = inspect()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["available"] else 1)
