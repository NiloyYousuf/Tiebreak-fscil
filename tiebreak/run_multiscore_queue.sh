#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_MULTISCORE_DIR:-${ROOT_DIR}/experiments/tiebreak_multiscore_20260811}
CODE_DIR=${RUN_DIR}/code_v1
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

mount_point=$(findmnt -n -o TARGET -T "${ROOT_DIR}")
mount_type=$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")
[[ "${mount_point}" == ${WORK_ROOT}/data && "${mount_type}" == ext4 ]]
test -x "${PYTHON_BIN}"
for source in compact_tiebreak.py derive_compact_exact.py derive_multiscore_compact.py \
  multiscore_anchors.py run_exact_multiscore.py analyze_exact_multiscore.py; do
  test -f "${CODE_DIR}/${source}"
done

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_*.py' -v \
  >"${RUN_DIR}/logs/unit_tests.log" 2>&1

for dataset in cifar100 cub200 miniimagenet; do
  for anchor in clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens; do
    "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
      "${dataset}" "${anchor}" \
      --out "${RUN_DIR}/derived/${dataset}_${anchor}.json" \
      >"${RUN_DIR}/logs/derive_${dataset}_${anchor}.log" 2>&1
  done
done

"${PYTHON_BIN}" - "${RUN_DIR}" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
datasets = ("cifar100", "cub200", "miniimagenet")
anchors = ("clip_zeroshot", "cosine_ncm", "teen", "shared_lda", "bimc_sgl", "bimc_ens")
summary = {"schema": "tiebreak_compact-multiscore-derivation-audit-v1", "cells": {}}
for dataset in datasets:
    summary["cells"][dataset] = {}
    for anchor in anchors:
        path = run / "derived" / (dataset + "_" + anchor + ".json")
        payload = json.loads(path.read_text())
        assert payload["schema"] == "tiebreak_compact-multiscore-derivation-v1"
        assert payload["dataset"] == dataset and payload["anchor"] == anchor
        assert set(payload["public_config"]) == {"K", "eta"}
        assert payload["anchor_parameters_selected"] is False
        assert payload["isolation_audit"]["all_pseudo_sessions_included"] is True
        rows = set(payload["isolation_audit"]["rows_by_K"].values())
        assert len(rows) == 1
        summary["cells"][dataset][anchor] = {
            "public_config": payload["public_config"],
            "rows": next(iter(rows)),
            "pseudo_sessions": payload["best"]["pseudo_sessions"],
            "accuracy_improvement": payload["best"]["acc_selector"]["accuracy_improvement"],
            "shortlist_truth_coverage": payload["best"]["shortlist_truth_coverage"],
        }
(run / "derivation_audit.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
PY

for dataset in cifar100 cub200 miniimagenet; do
  "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
    --operating-dir "${RUN_DIR}/derived" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_exact_multiscore.py" \
  --input-dir "${RUN_DIR}/results" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* >"${RUN_DIR}/RESULT_SHA256SUMS"

