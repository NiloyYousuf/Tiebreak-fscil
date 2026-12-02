#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
MULTISHOT=${EXP}/tiebreak_final_guardfree_multishot_20260816
RUN=${EXP}/tiebreak_novel_orders_20260811_final_guardfree_20260816
CODE=${RUN}/code_v1
FINAL=failure2_semantic_soft
export BIMC_ROOT="${ROOT_DIR}"
export TIEBREAK_PYTHON="${PYTHON_BIN}"

test "$(hostname)" = cse-System-Product-Name
test -x "${PYTHON_BIN}"
test -f "${RUN}/FAILED"
test "$(find "${RUN}/orders" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 34
test "$(find "${RUN}/results" -maxdepth 1 -type f -name '*.json' | wc -l)" -eq 33
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"

"${PYTHON_BIN}" "${CODE}/analyze_novel_orders.py" \
  --run-dir "${RUN}" --clean-dir "${MULTISHOT}/results/rederived/k5" \
  --out "${RUN}/analysis/analysis.json" \
  --markdown "${RUN}/analysis/RESULTS.md" >"${RUN}/logs/analysis_resume.log" 2>&1

"${PYTHON_BIN}" - "${RUN}" "${FINAL}" <<'PY'
import json, pathlib, sys
r=pathlib.Path(sys.argv[1]); variant=sys.argv[2]
results=list((r/'results').glob('*.json')); assert len(results)==33
for p in results:
    d=json.loads(p.read_text())
    assert d['variant']==variant
    assert d['completed_seeds']==list(range(1,21))
    assert d['integrity']['all_pass'] is True
analysis=json.loads((r/'analysis/analysis.json').read_text())
assert analysis['schema']=='tiebreak_novel-order-multiscore-analysis-v2'
assert analysis['all_pass'] is True
assert max(x['max_abs_accuracy_drift_pp'] for x in analysis['canonical_replay_vs_primary_diagnostic'].values()) < 0.12
print('validated novel-order results:',len(results))
PY
sha256sum "${CODE}"/*.py "${CODE}"/*.sh >"${RUN}/CODE_SHA256SUMS"
sha256sum "${RUN}"/orders/*.json >"${RUN}/ORDER_SHA256SUMS"
sha256sum "${RUN}"/results/*.json "${RUN}"/analysis/* >"${RUN}/RESULT_SHA256SUMS"
mv -- "${RUN}/FAILED" "${RUN}/FAILED_RESOLVED_REPLAY_PARITY_ASSUMPTION_20260816"
printf '%s\n' workera >"${RUN}/HOST"
printf '%s\n' "${FINAL}" >"${RUN}/FROZEN_VARIANT"
date --iso-8601=seconds >"${RUN}/COMPLETE"
exec bash "${SOURCE}/run_frozen_guardfree_workera.sh"
