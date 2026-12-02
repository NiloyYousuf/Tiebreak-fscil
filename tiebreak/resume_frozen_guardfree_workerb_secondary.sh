#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT}
PYTHON_BIN=${CONDA_ENV}/bin/python
EXP=${ROOT_DIR}/experiments
SOURCE=${EXP}/tiebreak_final_guardfree_source_20260816
RUN=${EXP}/tiebreak_prompt_members_all_datasets_20260812_final_guardfree_20260816
QUEUE=${RUN}/code_v2/run_pair_member_bimc_ens_all_datasets_queue.sh
FINAL=failure2_semantic_soft

test "$(hostname)" = WORKERB-M-Lab
test -x "${PYTHON_BIN}"
test -f "${QUEUE}"
test -f "${RUN}/reference/canonical_analysis.json"
test -d "${EXP}/tiebreak_hycal_20260811/support_maps_k5"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')"

if test -f "${RUN}/FAILED"; then
  resolved=${RUN}/FAILED_RESOLVED_PREMATURE_HYCAL_DEPENDENCY_20260816
  test ! -e "${resolved}"
  mv -- "${RUN}/FAILED" "${resolved}"
fi

env BIMC_ROOT="${ROOT_DIR}" TIEBREAK_MEMBER_ALL_DIR="${RUN}" \
  TIEBREAK_PYTHON="${PYTHON_BIN}" TIEBREAK_VARIANT="${FINAL}" \
  bash "${QUEUE}" \
  >"${EXP}/tiebreak_prompt_members_all_datasets_20260812_final_guardfree_20260816.resume.log" 2>&1

"${PYTHON_BIN}" - "${RUN}" "${FINAL}" <<'PY'
import json, pathlib, sys
r=pathlib.Path(sys.argv[1]); variant=sys.argv[2]
derived=list((r/'derived').glob('*/*/*.json'))
results=list((r/'results').glob('*/*.json'))
assert len(derived)==21 and len(results)==21
for p in derived:
    d=json.loads(p.read_text())
    assert d['variant']==variant
    assert set(d['public_config'])=={'K','eta'}
    assert d['isolation_audit']['all_pseudo_sessions_included'] is True
for p in results:
    d=json.loads(p.read_text())
    assert d['variant']==variant
    assert d['completed_seeds']==list(range(1,21))
    assert d['integrity']['all_pass'] is True
assert (r/'analysis/analysis.json').is_file()
assert (r/'analysis/RESULTS.md').is_file()
print('validated prompt-member artifacts:',len(derived),len(results))
PY
printf '%s\n' workerb >"${RUN}/HOST"
printf '%s\n' "${FINAL}" >"${RUN}/FROZEN_VARIANT"
date --iso-8601=seconds >"${RUN}/COMPLETE"
exec bash "${SOURCE}/run_frozen_guardfree_workerb.sh"
