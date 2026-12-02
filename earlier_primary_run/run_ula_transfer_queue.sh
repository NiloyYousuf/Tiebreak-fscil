#!/usr/bin/env bash
set -Eeuo pipefail

VARIANT=${TIEBREAK_VARIANT:-canonical}
ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_ULA_DIR:-${ROOT_DIR}/experiments/tiebreak_ula_transfer_20260813}
CODE_DIR=${TIEBREAK_ULA_CODE_DIR:-${RUN_DIR}/code_v1}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${CODE_DIR}"
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

for source in core.py derive.py arms.py run_exact_bimc_eval.py \
  compact_tiebreak.py final_tiebreak.py variant_bridge.py derive_compact_exact.py \
  derive_multiscore_compact.py \
  multiscore_anchors.py run_exact_multiscore.py analyze_ula_transfer.py \
  test_multiscore_anchors.py test_ula_anchor.py ula_anchor.py fdr_anchor.py \
  hycal.py backbone_bundle.py; do
  test -f "${CODE_DIR}/${source}"
done

on_error() {
  local status=$?
  printf '%s status=%d\n' "$(date --iso-8601=seconds)" "${status}" >"${RUN_DIR}/FAILED"
  exit "${status}"
}
trap on_error ERR

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest test_multiscore_anchors.py test_ula_anchor.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

test -d "${SUPPORT_DIR}"
"${PYTHON_BIN}" - "${SUPPORT_DIR}" <<'PY'
import json, pathlib, sys

root = pathlib.Path(sys.argv[1])
for dataset in ("cifar100", "cub200", "miniimagenet"):
    for shots in (1, 5, 10, 20):
        for seed in range(1, 21):
            path = root / f"support_{dataset}_k{shots}_seed{seed}.json"
            if not path.is_file():
                raise SystemExit(f"missing support manifest: {path}")
            record = json.loads(path.read_text())
            widths = {len(rows) for rows in record.get("support_by_class", {}).values()}
            valid = (
                record.get("schema") == "ojcs-support-map-v2"
                and record.get("dataset") == dataset
                and int(record.get("shots", -1)) == shots
                and int(record.get("seed", -1)) == seed
                and widths == {shots}
                and float(record.get("reconstruction_error", 1.0)) <= 1e-5
            )
            if not valid:
                raise SystemExit(f"invalid support manifest: {path}")
PY

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" "${VARIANT}" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset")==sys.argv[2] and d.get("anchor")==sys.argv[3]
    and int(d.get("shots",-1))==int(sys.argv[4])
    and d.get("variant")==sys.argv[5]
    and d.get("method_revision")=="final-repaired-isotropic-prior-stable-ties-v2"
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("anchor_parameters_selected") is False
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True
    and d.get("isolation_audit",{}).get("target_rows_deleted_before_derivation",0)>0)
raise SystemExit(0 if ok else 1)
PY
}

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "${VARIANT}" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
required={"anchor_cosine_ncm","tiebreak_cosine_ncm","anchor_ula_ncm","tiebreak_ula_ncm",
          "anchor_ula_ncm_readme","tiebreak_ula_ncm_readme"}
ok=(d.get("schema")=="tiebreak_compact-multiscore-exact-eval-v1"
    and d.get("dataset")==sys.argv[3]
    and d.get("completed_seeds")==list(range(1,21))
    and int(d.get("shots",-1))==int(sys.argv[2])
    and int(d.get("operating_shots",-1))==int(sys.argv[2])
    and d.get("selected_anchors")==["cosine_ncm","ula_ncm","ula_ncm_readme"]
    and d.get("variant")==sys.argv[4]
    and required.issubset(d.get("arms",{}))
    and d.get("integrity",{}).get("all_pass") is True
    and d.get("integrity",{}).get("final_method_revision")
        =="final-repaired-isotropic-prior-stable-ties-v2"
    and len(d.get("integrity",{}).get("support_manifests",[]))==20)
raise SystemExit(0 if ok else 1)
PY
}

anchors=(cosine_ncm ula_ncm ula_ncm_readme)
for shots in 1 5 10 20; do
  mkdir -p "${RUN_DIR}/derived/k${shots}" "${RUN_DIR}/results/k${shots}"
  for dataset in cifar100 cub200 miniimagenet; do
    for anchor in "${anchors[@]}"; do
      artifact="${RUN_DIR}/derived/k${shots}/${dataset}_${anchor}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
          "${dataset}" "${anchor}" --shots "${shots}" --episodes 6 \
          --variant "${VARIANT}" --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_k${shots}_${dataset}_${anchor}.log" 2>&1
        complete_derivation "${artifact}" "${dataset}" "${anchor}" "${shots}"
      fi
    done
    result="${RUN_DIR}/results/k${shots}/${dataset}.json"
    if ! complete_result "${result}" "${shots}" "${dataset}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
        --shots "${shots}" --seeds 1-20 \
        --variant "${VARIANT}" \
        --anchors cosine_ncm,ula_ncm,ula_ncm_readme \
        --support-map-dir "${SUPPORT_DIR}" \
        --operating-dir "${RUN_DIR}/derived/k${shots}" --out "${result}" \
        >"${RUN_DIR}/logs/eval_k${shots}_${dataset}.log" 2>&1
      complete_result "${result}" "${shots}" "${dataset}"
    fi
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_ula_transfer.py" \
  --run-dir "${RUN_DIR}" --variant "${VARIANT}" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
find "${RUN_DIR}/derived" -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/DERIVATION_SHA256SUMS"
find "${RUN_DIR}/results" "${RUN_DIR}/analysis" -type f ! -name '*.tmp' -print0 \
  | sort -z | xargs -0 sha256sum >"${RUN_DIR}/RESULT_SHA256SUMS"
"${PYTHON_BIN}" - "${SUPPORT_DIR}" "${RUN_DIR}/SUPPORT_SHA256SUMS" <<'PY'
import hashlib, pathlib, sys

root = pathlib.Path(sys.argv[1])
output = pathlib.Path(sys.argv[2])
lines = []
for dataset in ("cifar100", "cub200", "miniimagenet"):
    for shots in (1, 5, 10, 20):
        for seed in range(1, 21):
            path = root / f"support_{dataset}_k{shots}_seed{seed}.json"
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")
temporary = output.with_suffix(output.suffix + ".tmp")
temporary.write_text("\n".join(lines) + "\n")
temporary.replace(output)
PY
printf '%s\n' "$(date --iso-8601=seconds)" >"${RUN_DIR}/COMPLETE"
trap - ERR
