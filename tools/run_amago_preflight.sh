#!/usr/bin/env bash
# Separate learner dependencies from BAGI native Gymnasium; no fits or ref writes.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=${1:?Usage: run_amago_preflight.sh NEW_WORK_DIRECTORY}
python_bin=${PYTHON_BIN:-python3.11}
: "${TORCH_VERSION:?Set TORCH_VERSION to the exact audited native torch release (without +cpu)}"
pin=54c25ab6da9371614c47352f569a56c0fe938d3b
# Never reuse or overwrite an old environment or outputs.
mkdir -- "$work"
work=$(cd -- "$work" && pwd)
"$python_bin" -m venv "$work/learner"
py="$work/learner/bin/python"
git clone --no-checkout https://github.com/UT-Austin-RPL/amago.git "$work/upstream"
git -C "$work/upstream" checkout --detach "$pin"
test "$(git -C "$work/upstream" rev-parse HEAD)" = "$pin"
test -z "$(git -C "$work/upstream" status --porcelain)"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==$TORCH_VERSION"
# Do not install BAGI or MiniGrid here. These belong in the separate native environment.
"$py" -m pip install -e "$work/upstream" 'gymnasium==0.29.1' pytest ruff
"$py" -m pip check
"$py" -m pip freeze > "$work/learner-freeze.txt"
PYTHONPATH="$root" "$py" -c 'import amago, gymnasium; assert gymnasium.__version__ == "0.29.1"; import bagi.agents.amago_masked_actor; print(amago.__version__)'
"$work/learner/bin/ruff" check --line-length 100 "$root/bagi" "$root/tests"
# Eager-mode contract only; compiled parity and native execution are separate gates.
PYTHONPATH="$root" TORCH_COMPILE_DISABLE=1 "$py" -m pytest -q -rs \
    "$root/tests/test_amago_mask_contract.py" "$root/tests/test_amago_upstream_preflight.py" \
    | tee "$work/pytest.log"
# The required real integration suite must execute, not merely collect a skip.
if grep -qi 'skipped' "$work/pytest.log"; then
    echo 'FAIL: a required integration test was skipped' >&2
    exit 1
fi
