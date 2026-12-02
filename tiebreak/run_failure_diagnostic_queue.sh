#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
SOURCE_DIR=${TIEBREAK_DIAGNOSTIC_SOURCE_DIR:-${ROOT_DIR}/experiments/tiebreak_failure_diagnostic_source_20260814/current}
ADAPTIVE_DIR=${TIEBREAK_ADAPTIVE_DIR:-${ROOT_DIR}/experiments/tiebreak_adaptive_20260813}
RUN_DIR=${TIEBREAK_DIAGNOSTIC_RUN_DIR:-${ROOT_DIR}/experiments/tiebreak_failure_diagnostic_20260814}
CODE_DIR=${RUN_DIR}/code_v1
OUT_DIR=${RUN_DIR}/diagnostics
LOG_DIR=${RUN_DIR}/logs
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

test -x "${PYTHON_BIN}"
test -f "${SOURCE_DIR}/diagnose_tiebreak_failures.py"
test -d "${ADAPTIVE_DIR}/code_v1"
test -f "${ADAPTIVE_DIR}/FINAL_METHOD.json"
"${PYTHON_BIN}" - "${ADAPTIVE_DIR}/FINAL_METHOD.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
assert payload["decision_complete"] is True
assert payload["adaptive_promoted"] is False
assert payload["final_variant"] == "support_selected_semantic_predictive_t"
assert payload["target_supports_materialized"] is False
PY

# Never evict another experiment.  Start only on an empty compute GPU.
if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
  | grep -Eq '[0-9]'; then
  printf 'GPU has an active compute process; diagnostic not started.\n' >&2
  exit 3
fi

mkdir -p "${CODE_DIR}" "${OUT_DIR}" "${LOG_DIR}"
cp -a -- "${ADAPTIVE_DIR}/code_v1/." "${CODE_DIR}/"
cp -- "${SOURCE_DIR}/diagnose_tiebreak_failures.py" \
  "${CODE_DIR}/diagnose_tiebreak_failures.py"
test -f "${RUN_DIR}/STARTED" || date --iso-8601=seconds >"${RUN_DIR}/STARTED"

write_status() {
  printf '%s state=%s\n' "$(date --iso-8601=seconds)" "$1" >"${RUN_DIR}/STATUS"
}
on_error() {
  status=$?
  printf '%s status=%d\n' "$(date --iso-8601=seconds)" "${status}" \
    >"${RUN_DIR}/FAILED.$(date +%Y%m%dT%H%M%S)"
  exit "${status}"
}
trap on_error ERR

write_status unit_tests
(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest test_design_tiebreak.py test_adaptive_extension.py -v
) >"${LOG_DIR}/unit_tests.log" 2>&1

write_status consumed_split_failure_diagnostic
for dataset in cifar100 cub200 miniimagenet; do
  for anchor in clip_zeroshot cosine_ncm bimc_ens; do
    stem=${dataset}_${anchor}
    fit=${ADAPTIVE_DIR}/derived/${stem}_support_selected_semantic_predictive_t.json
    test -f "${fit}"
    "${PYTHON_BIN}" "${CODE_DIR}/diagnose_tiebreak_failures.py" \
      "${dataset}" "${anchor}" \
      --fit "${fit}" \
      --episodes 6 \
      --episode-offset 1201 \
      --out "${OUT_DIR}/${stem}.json" \
      >"${LOG_DIR}/${stem}.log" 2>&1
  done
done

(
  cd "${RUN_DIR}"
  find code_v1 diagnostics -type f -print0 | sort -z | xargs -0 sha256sum \
    >SHA256SUMS
)
date --iso-8601=seconds >"${RUN_DIR}/COMPLETED"
write_status complete
