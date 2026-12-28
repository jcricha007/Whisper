#!/usr/bin/env bash
# Run a real WHISPER native case, preserving every attempt and rejecting skips.
set -Eeuo pipefail
source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case_name=sphere
if [[ "${1:-}" == --case ]]; then
    [[ $# -ge 2 ]] || { echo 'Usage: validate-salome-native.sh [--case sphere|vulcan] [launcher]' >&2; exit 2; }
    case_name="$2"
    shift 2
fi
case "$case_name" in
    sphere) test_target='test_salome_job.py::test_native_salome_external_sphere'; time_limit=10m ;;
    vulcan) test_target='test_salome_vulcan.py::test_native_salome_vulcan'; time_limit=30m ;;
    *) echo "Unknown native case: $case_name" >&2; exit 2 ;;
esac
launcher="${1:-$HOME/opt/whisper-salome-9.16.0/SALOME-9.16.0-native-UB24.04-SRC/salome}"
[[ -f "$launcher" ]] || { echo "SALOME launcher missing: $launcher" >&2; exit 1; }
mkdir -p "$HOME/.cache/whisper-salome"
run_dir="$(mktemp -d "$HOME/.cache/whisper-salome/whisper-$case_name.XXXXXX")"
printf 'Results: %s\n' "$run_dir"
trap 'code=$?; printf "VALIDATION STOPPED at line %s (exit %s). Keep %s\n" "$LINENO" "$code" "$run_dir" >&2; exit "$code"' ERR

if ! python3 -c 'import ensurepip' >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends python3-venv
fi
python3 -m venv --system-site-packages "$run_dir/venv"
"$run_dir/venv/bin/python" -m pip install --disable-pip-version-check \
    'pydantic>=2.9,<3' 'typer>=0.12,<1' 'pytest>=8,<9' 2>&1 | tee "$run_dir/dependencies.log"
"$run_dir/venv/bin/python" -m pip freeze > "$run_dir/python-packages.txt"
printf '%s\n' "$launcher" > "$run_dir/launcher.txt"
git -C "$source_root" rev-parse HEAD > "$run_dir/source-commit.txt"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1

# A fresh temporary base is owned exclusively by this attempt. pytest preserves it.
# Load WHISPER's configured source path inside pytest, after SALOME sets its environment.
timeout --signal=TERM --kill-after=20s "$time_limit" "$launcher" shell -- \
    "$run_dir/venv/bin/python" -m pytest -q -s --tb=short -p no:cacheprovider \
    -c "$source_root/pyproject.toml" -o addopts= \
    "$source_root/tests/$test_target" \
    --basetemp="$run_dir/pytest-work" --junitxml="$run_dir/native.xml" \
    2>&1 | tee "$run_dir/native.log"

# SALOME launch wrappers may obscure a subprocess exit code. Require affirmative
# evidence from both the test report and the completed mesh read-back record.
"$run_dir/venv/bin/python" "$source_root/scripts/verify_salome_native.py" "$run_dir" --case "$case_name"
