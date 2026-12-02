#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SHOT_PID=${TIEBREAK_SHOT_PID:-24869}
SHOT_DIR=${TIEBREAK_MULTISHOT_DIR:-${ROOT_DIR}/experiments/tiebreak_multishot_20260811}
DESIGN_DIR=${TIEBREAK_DESIGN_DIR:-${ROOT_DIR}/experiments/tiebreak_design_20260811}
BACKBONE_DIR=${TIEBREAK_BACKBONE_DIR:-${ROOT_DIR}/experiments/tiebreak_backbones_20260811}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"

# Wait for the already-running shot job by its exact PID and command.  This is
# queue sequencing on the host, not an assistant-side polling loop.
while [[ -r "/proc/${SHOT_PID}/cmdline" ]]; do
  command_line=$(tr '\0' ' ' <"/proc/${SHOT_PID}/cmdline")
  if [[ "${command_line}" != *"run_multishot_multiscore_queue.sh"* ]]; then
    break
  fi
  sleep 20
done

"${PYTHON_BIN}" - "${SHOT_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit("shot campaign ended without analysis")
d=json.loads(p.read_text())
checks=d.get("integrity",{})
if not checks or not all(bool(value) for value in checks.values()):
    raise SystemExit("shot campaign integrity failure")
PY

TIEBREAK_DESIGN_DIR="${DESIGN_DIR}" \
  bash "${DESIGN_DIR}/code_v1/run_design_multiscore_queue.sh"
"${PYTHON_BIN}" - "${DESIGN_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit("design campaign ended without analysis")
d=json.loads(p.read_text())
if not d.get("all_integrity_pass"):
    raise SystemExit("design campaign integrity failure")
PY

TIEBREAK_BACKBONE_DIR="${BACKBONE_DIR}" \
  bash "${BACKBONE_DIR}/code_v1/run_backbone_multiscore_queue.sh"
"${PYTHON_BIN}" - "${BACKBONE_DIR}/analysis/analysis.json" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit("backbone campaign ended without analysis")
d=json.loads(p.read_text())
if not d.get("all_pass"): raise SystemExit("backbone campaign integrity failure")
PY

date --iso-8601=seconds >"${BACKBONE_DIR}/STRICT_FINAL_FOLLOWON_COMPLETE"
