#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_DERIVATION_V2_DIR:-${ROOT_DIR}/experiments/tiebreak_derivation_v2_20260811}
CODE_DIR=${RUN_DIR}/code_v1
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

mount_point=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
mount_type=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")
[[ "${mount_point}" == ${WORK_ROOT}/data && "${mount_type}" == ext4 ]]
test -x "${PYTHON_BIN}"
test -f "${CODE_DIR}/compact_tiebreak.py"
test -f "${CODE_DIR}/derive_compact_exact.py"
test -f "${CODE_DIR}/test_compact_tiebreak.py"
test -f "${CODE_DIR}/test_derive_compact_exact.py"

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/logs"
"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_*compact*.py' -v \
  >"${RUN_DIR}/logs/unit_tests.log" 2>&1

for dataset in cifar100 cub200 miniimagenet; do
  "${PYTHON_BIN}" "${CODE_DIR}/derive_compact_exact.py" "${dataset}" \
    --out "${RUN_DIR}/derived/${dataset}.json" \
    >"${RUN_DIR}/logs/derive_${dataset}.log" 2>&1
done

"${PYTHON_BIN}" - "${RUN_DIR}" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
summary = {"schema": "tiebreak_compact-derivation-v2-audit", "datasets": {}}
for dataset in ("cifar100", "cub200", "miniimagenet"):
    path = run / "derived" / (dataset + ".json")
    payload = json.loads(path.read_text())
    assert payload["schema"] == "tiebreak_compact-derivation-v2"
    assert payload["dataset"] == dataset
    assert set(payload["public_config"]) == {"K", "eta"}
    assert payload["decision_rule"].endswith("shortlist only")
    assert payload["isolation_audit"]["all_pseudo_sessions_included"] is True
    row_counts = set(payload["isolation_audit"]["rows_by_K"].values())
    assert len(row_counts) == 1
    summary["datasets"][dataset] = {
        "public_config": payload["public_config"],
        "rows": next(iter(row_counts)),
        "pseudo_sessions": payload["best"]["pseudo_sessions"],
        "accuracy": payload["best"]["acc_selector"]["accuracy"],
        "accuracy_improvement": payload["best"]["acc_selector"]["accuracy_improvement"],
        "shortlist_truth_coverage": payload["best"]["shortlist_truth_coverage"],
    }
(run / "derivation_audit.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
PY

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
