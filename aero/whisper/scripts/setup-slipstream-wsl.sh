#!/usr/bin/env bash
# Explicit user-invoked setup. Stock Slipstream runs in a Linux workspace.
set -euo pipefail
whisper_source=$1
whisper_workspace=$2
if [[ $(. /etc/os-release; printf '%s:%s' "$ID" "$VERSION_ID") != ubuntu:24.04 ]]; then
  echo 'This setup recipe requires Ubuntu 24.04. Select Ubuntu-24.04 in WSL.' >&2
  exit 2
fi
sudo apt-get update
sudo apt-get install -y python3-venv curl ca-certificates
if [[ ! -f /usr/lib/openfoam/openfoam2606/etc/bashrc ]]; then
  whisper_download=$(mktemp -d)
  trap 'rm -rf "$whisper_download"' EXIT
  curl --fail --location --retry 2 --output "$whisper_download/runtime.deb" 'https://dl.openfoam.com/repos/deb/dists/noble/main/pool/2606_0/binary-amd64/openfoam2606_2606.0~rc2-1_amd64.deb'
  curl --fail --location --retry 2 --output "$whisper_download/common.deb" 'https://dl.openfoam.com/repos/deb/dists/noble/main/pool/2606_0/binary-all/openfoam2606-common_2606.0~rc2-1_all.deb'
  printf '%s  %s\n' ef129961af180427090ff04938845c54a21419376474baa371559bad31e19a26 "$whisper_download/runtime.deb" db8b1e75f3e8af5a5ec39f3f0a37f601b31c05eed6667aac25de58034a11f6ba "$whisper_download/common.deb" | sha256sum --check --strict
  # Exact tested upstream package is labelled rc2 by its distributor. Do not silently upgrade it.
  sudo apt-get install -y "$whisper_download/common.deb" "$whisper_download/runtime.deb"
fi
mkdir -p "$whisper_workspace"
python3 -m venv "$whisper_workspace/.venv"
"$whisper_workspace/.venv/bin/python" -m pip install "$whisper_source[slipstream]"
"$whisper_workspace/.venv/bin/python" -m whisper.cli slipstream verify-component >/dev/null
printf 'Slipstream engine installed in %s\n' "$whisper_workspace"
