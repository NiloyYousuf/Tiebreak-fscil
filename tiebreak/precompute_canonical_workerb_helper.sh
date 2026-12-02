#!/usr/bin/env bash
set -Eeuo pipefail

# Optional second derivation lane for disjoint, far-ahead shot blocks.  The
# primary precompute queue remains authoritative and validates/skips every
# completed artifact.  Helpers write unique temporary files and promote only
# validated results, so interruption merely leaves work for the primary lane.
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
SOURCE_ROOT=${BIMC_ROOT:-${RUN_ROOT}/canonical_bimc_source}
MS_ROOT=${RUN_ROOT}/multishot
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
DATASETS=(cifar100 cub200 miniimagenet)

test "$(hostname)" = WORKERB-M-Lab
test -f "${RUN_ROOT}/CANONICAL_INPUTS_MATCH"
test "$#" -gt 0
export BIMC_ROOT=${SOURCE_ROOT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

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
    and d.get("best", {}).get("acc_selector", {}).get("algorithm")
        == "exact affine true-winner interval sweep"
    and d.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
)
raise SystemExit(0 if ok else 1)
PY
}

for shots in "$@"; do
  case "${shots}" in 10|15|20) ;; *) printf 'unsupported helper shot: %s\n' "${shots}" >&2; exit 2;; esac
  mkdir -p "${MS_ROOT}/derived/k${shots}"
  for dataset in "${DATASETS[@]}"; do
    for anchor in "${ANCHORS[@]}"; do
      artifact=${MS_ROOT}/derived/k${shots}/${dataset}_${anchor}.json
      if complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        continue
      fi
      temporary=${artifact}.helper.$$
      /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
        "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        "${dataset}" "${anchor}" --shots "${shots}" --episodes 6 \
        --variant repaired --out "${temporary}" \
        >"${MS_ROOT}/logs/helper_derive_k${shots}_${dataset}_${anchor}.log" 2>&1
      complete_derivation "${temporary}" "${dataset}" "${anchor}" "${shots}"
      if complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        rm -f -- "${temporary}"
      else
        mv -- "${temporary}" "${artifact}"
      fi
    done
  done
done

date --iso-8601=seconds >"${RUN_ROOT}/CANONICAL_PRECOMPUTE_HELPER_COMPLETE"
