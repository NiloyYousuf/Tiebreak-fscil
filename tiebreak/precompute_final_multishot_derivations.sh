#!/usr/bin/env bash
set -Eeuo pipefail

# Base-only precomputation for a second campaign worker.  This stage reads no
# target labels or target results and writes the same paths later validated by
# run_final_repair_multishot.sh.
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
SOURCE_ROOT=${BIMC_ROOT:-${RUN_ROOT}/canonical_bimc_source}
MS_ROOT=${RUN_ROOT}/multishot
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
VARIANT=repaired
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
DATASETS=(cifar100 cub200 miniimagenet)
SHOTS=(1 3 10 15 20)

export BIMC_ROOT=${SOURCE_ROOT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test "$(hostname)" = WORKERB-M-Lab
test "$(findmnt -n -o TARGET -T "${SOURCE_ROOT}")" = ${WORK_ROOT}/newVolume
test -f "${RUN_ROOT}/CANONICAL_INPUTS_MATCH"
test -x "${PYTHON_BIN}"
test -d "${SOURCE_ROOT}"
mkdir -p "${MS_ROOT}"/{derived,logs} "${RUN_ROOT}"/{tmp,cache}
date --iso-8601=seconds >"${MS_ROOT}/BASE_ONLY_PRECOMPUTE_STARTED"

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset") == sys.argv[2]
    and d.get("anchor") == sys.argv[3]
    and d.get("variant") == "repaired"
    and d.get("method_revision") == "final-repaired-isotropic-prior-stable-ties-v2"
    and int(d.get("shots", -1)) == int(sys.argv[4])
    and int(d.get("episodes", -1)) == 6
    and set(d.get("public_config", {})) == {"K", "eta"}
    and d.get("best", {}).get("acc_selector", {}).get("algorithm")
        == "exact deployment-stable affine interval sweep"
    and d.get("trace")
    and all(
        row.get("acc_selector", {}).get("deployment_validation")
            == "exact per-row correctness vector"
        for row in d["trace"]
    )
    and all(
        row.get("acc_selector", {}).get("selection_domain")
            == "eta=0 plus deployment-representable open affine regions"
        for row in d["trace"]
    )
    and d.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
)
raise SystemExit(0 if ok else 1)
PY
}

for shots in "${SHOTS[@]}"; do
  mkdir -p "${MS_ROOT}/derived/k${shots}"
  for dataset in "${DATASETS[@]}"; do
    for anchor in "${ANCHORS[@]}"; do
      artifact="${MS_ROOT}/derived/k${shots}/${dataset}_${anchor}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
          "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
          "${dataset}" "${anchor}" --shots "${shots}" --episodes 6 \
          --variant "${VARIANT}" --out "${artifact}" \
          >"${MS_ROOT}/logs/derive_k${shots}_${dataset}_${anchor}.log" 2>&1
      fi
      complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"
    done
  done
done

sha256sum "${MS_ROOT}"/derived/k*/*.json \
  >"${MS_ROOT}/BASE_ONLY_PRECOMPUTE_SHA256SUMS"
date --iso-8601=seconds >"${MS_ROOT}/BASE_ONLY_PRECOMPUTE_COMPLETE"
