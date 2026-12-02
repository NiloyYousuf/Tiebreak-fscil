#!/usr/bin/env bash
set -Eeuo pipefail

SOURCE_ROOT=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_ROOT=${TIEBREAK_REPAIR_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
CODE_DIR=${RUN_ROOT}/code
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${SOURCE_ROOT}/experiments/ojcs_extensions_20260810/support_maps
VARIANT=repaired
ANCHORS=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
DATASETS=(cifar100 cub200 miniimagenet)

export BIMC_ROOT=${SOURCE_ROOT}
export TMPDIR=${RUN_ROOT}/tmp
export PYTHONPYCACHEPREFIX=${RUN_ROOT}/cache/pycache
export TORCH_HOME=${RUN_ROOT}/cache/torch
export XDG_CACHE_HOME=${RUN_ROOT}/cache/xdg
export HF_HOME=${RUN_ROOT}/cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

test "$(hostname)" = cse-System-Product-Name
test -x "${PYTHON_BIN}"
test -d "${SOURCE_ROOT}"
test -d "${CODE_DIR}"
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k5_seed*.json' | wc -l)" -eq 60
mkdir -p "${RUN_ROOT}"/{derived/primary/k5,results/primary/k5,analysis/primary,logs/primary,tmp,cache}
date --iso-8601=seconds >"${RUN_ROOT}/PRIMARY_STARTED"
printf '%s\n' "${VARIANT}" >"${RUN_ROOT}/FROZEN_REPAIR_VARIANT"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest test_final_tiebreak.py test_derive_compact_exact.py \
    test_variant_bridge.py test_multiscore_anchors.py -v
) >"${RUN_ROOT}/logs/primary/unit_tests.log" 2>&1

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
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
    and int(d.get("shots", -1)) == 5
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

for dataset in "${DATASETS[@]}"; do
  for anchor in "${ANCHORS[@]}"; do
    artifact="${RUN_ROOT}/derived/primary/k5/${dataset}_${anchor}.json"
    if ! complete_derivation "${artifact}" "${dataset}" "${anchor}"; then
      /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
        "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        "${dataset}" "${anchor}" --shots 5 --episodes 6 --variant "${VARIANT}" \
        --out "${artifact}" \
        >"${RUN_ROOT}/logs/primary/derive_${dataset}_${anchor}.log" 2>&1
    fi
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d = json.loads(p.read_text())
i = d.get("integrity", {})
ok = (
    d.get("dataset") == sys.argv[2]
    and d.get("variant") == "repaired"
    and i.get("final_method_revision") == "final-repaired-isotropic-prior-stable-ties-v2"
    and d.get("completed_seeds") == list(range(1, 21))
    and i.get("all_pass") is True
    and i.get("correction_bounded") is True
    and i.get("correction_zero_sum") is True
    and i.get("base_pair_differences_preserved") is True
)
raise SystemExit(0 if ok else 1)
PY
}

joined_anchors=$(IFS=,; echo "${ANCHORS[*]}")
for dataset in "${DATASETS[@]}"; do
  result="${RUN_ROOT}/results/primary/k5/${dataset}.json"
  if ! complete_result "${result}" "${dataset}"; then
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
      --anchors "${joined_anchors}" --seeds 1-20 --shots 5 \
      --variant "${VARIANT}" --rich-failure-profile \
      --operating-dir "${RUN_ROOT}/derived/primary/k5" \
      --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
      >"${RUN_ROOT}/logs/primary/eval_${dataset}.log" 2>&1
  fi
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_exact_multiscore.py" \
  --input-dir "${RUN_ROOT}/results/primary/k5" \
  --out "${RUN_ROOT}/analysis/primary/analysis.json" \
  --markdown "${RUN_ROOT}/analysis/primary/RESULTS.md" \
  >"${RUN_ROOT}/logs/primary/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_ROOT}/PRIMARY_CODE_SHA256SUMS"
sha256sum "${RUN_ROOT}"/derived/primary/k5/*.json >"${RUN_ROOT}/PRIMARY_DERIVATION_SHA256SUMS"
sha256sum "${RUN_ROOT}"/results/primary/k5/*.json \
  "${RUN_ROOT}"/analysis/primary/* >"${RUN_ROOT}/PRIMARY_RESULT_SHA256SUMS"
date --iso-8601=seconds >"${RUN_ROOT}/PRIMARY_COMPLETE"
