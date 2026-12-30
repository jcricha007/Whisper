#!/usr/bin/env bash
# Explicit user-invoked setup. Stock Slipstream runs in a Linux workspace.
set -euo pipefail
whisper_source=$1
whisper_workspace=$2
if [[ $(. /etc/os-release; printf '%s:%s' "$ID" "$VERSION_ID") != ubuntu:24.04 ]]; then
  echo 'This setup recipe requires Ubuntu 24.04. Select Ubuntu-24.04 in WSL.' >&2
  exit 2
fi
root=/opt/OpenFOAM/OpenFOAM-v2612
if [[ ! -r "$root/etc/bashrc" ]]; then
  echo "Provision the shared OpenCFD v2612 source build first. See OPENFOAM.md." >&2
  exit 2
fi
python3 "$whisper_source/src/whisper/slipstream/foam_runtime.py"
sudo apt-get update
sudo apt-get install -y python3-venv ca-certificates
mkdir -p "$whisper_workspace"
python3 -m venv "$whisper_workspace/.venv"
"$whisper_workspace/.venv/bin/python" -m pip install "$whisper_source[slipstream]"
"$whisper_workspace/.venv/bin/python" -m whisper.cli slipstream verify-component >/dev/null
printf 'Slipstream engine installed in %s\n' "$whisper_workspace"
