#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
UPGRADE_DIR=${TIEBREAK_UPGRADE_DIR:-${ROOT_DIR}/experiments/tiebreak_upgrade_20260813}
RUN_DIR=${TIEBREAK_SIMPLIFICATION_DIR:-${ROOT_DIR}/experiments/tiebreak_simplification_20260813}
SOURCE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${RUN_DIR}/support_maps_seed41_60
OPERATING_DIR=${UPGRADE_DIR}/derived
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
PROTOCOL_SOURCE=${SOURCE_DIR}/TIEBREAK_SIMPLIFICATION_PROTOCOL_20260813.json
PROTOCOL_SHA256=50d1cce3af45212b08c74e1fe8c640c740c7e356d77a30692ac026063436f2da
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${UPGRADE_DIR}/code_v1"
test -d "${OPERATING_DIR}"
test -f "${UPGRADE_DIR}/FINAL_METHOD.json"
test -f "${PROTOCOL_SOURCE}"
test "$(sha256sum "${PROTOCOL_SOURCE}" | cut -d' ' -f1)" = "${PROTOCOL_SHA256}"
test ! -e "${RUN_DIR}"

mapfile -t gpu_pids < <(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | sed '/^[[:space:]]*$/d'
)
if ((${#gpu_pids[@]})); then
  printf 'GPU already has compute processes; no process was signaled: %s\n' \
    "${gpu_pids[*]}" >&2
  exit 3
fi

mkdir -p "${CODE_DIR}" "${RUN_DIR}/results" "${RUN_DIR}/analysis" \
  "${RUN_DIR}/logs" "${SUPPORT_DIR}"
cp -a -- "${UPGRADE_DIR}/code_v1/." "${CODE_DIR}/"
for source in analyze_tiebreak_simplification.py test_tiebreak_simplification.py; do
  test -f "${SOURCE_DIR}/${source}"
  cp -- "${SOURCE_DIR}/${source}" "${CODE_DIR}/${source}"
done
cp -- "${PROTOCOL_SOURCE}" "${RUN_DIR}/FROZEN_PROTOCOL.json"
test "$(sha256sum "${RUN_DIR}/FROZEN_PROTOCOL.json" | cut -d' ' -f1)" = "${PROTOCOL_SHA256}"
printf '%s  %s\n' "${PROTOCOL_SHA256}" FROZEN_PROTOCOL.json \
  >"${RUN_DIR}/PROTOCOL_SHA256SUMS"

on_error() {
  status=$?
  printf '%s status=%d\n' "$(date --iso-8601=seconds)" "${status}" \
    >"${RUN_DIR}/FAILED"
  exit "${status}"
}
trap on_error ERR
printf '%s\n' "$(date --iso-8601=seconds)" >"${RUN_DIR}/STARTED"

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest \
    test_design_tiebreak.py test_tiebreak_simplification.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

datasets=(cifar100 cub200 miniimagenet)
anchors=(clip_zeroshot cosine_ncm bimc_ens)
variants=(
  canonical
  support_selected_semantic
  support_selected_semantic_predictive_t
)
variant_csv=$(IFS=,; printf '%s' "${variants[*]}")
anchor_csv=$(IFS=,; printf '%s' "${anchors[*]}")

for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      artifact="${OPERATING_DIR}/${dataset}_${anchor}_${variant}.json"
      "${PYTHON_BIN}" - "${artifact}" "${dataset}" "${anchor}" "${variant}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
valid = (
    record.get("schema") == "tiebreak_design-multiscore-derivation-v1"
    and record.get("dataset") == sys.argv[2]
    and record.get("anchor") == sys.argv[3]
    and record.get("variant") == sys.argv[4]
    and int(record.get("shots", -1)) == 5
    and set(record.get("public_config", {})) == {"K", "eta"}
    and record.get("anchor_parameters_selected") is False
    and record.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
    and record.get("isolation_audit", {}).get("target_rows_deleted_before_derivation", 0) > 0
)
raise SystemExit(0 if valid else 1)
PY
    done
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/prepare_support_maps.py" \
  --datasets cifar100,cub200,miniimagenet --shots 5 --seeds 41-60 \
  --out-dir "${SUPPORT_DIR}" >"${RUN_DIR}/logs/support_maps.log" 2>&1
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k5_seed*.json' | wc -l)" -eq 60
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f | wc -l)" -eq 61
"${PYTHON_BIN}" - "${SUPPORT_DIR}" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
summary = json.loads((root / "summary.json").read_text())
valid = (
    summary.get("schema") == "ojcs-support-map-campaign-v2"
    and summary.get("datasets") == ["cifar100", "cub200", "miniimagenet"]
    and summary.get("shots") == [5]
    and summary.get("seeds") == list(range(41, 61))
    and summary.get("all_reconstruction_errors_within_1e-5") is True
    and len(summary.get("runs", [])) == 60
)
if not valid:
    raise SystemExit("invalid seed-41--60 support summary")
for dataset in ("cifar100", "cub200", "miniimagenet"):
    for seed in range(41, 61):
        path = root / f"support_{dataset}_k5_seed{seed}.json"
        record = json.loads(path.read_text())
        widths = {len(rows) for rows in record.get("support_by_class", {}).values()}
        if not (
            record.get("schema") == "ojcs-support-map-v2"
            and record.get("dataset") == dataset
            and int(record.get("shots", -1)) == 5
            and int(record.get("seed", -1)) == seed
            and widths == {5}
            and float(record.get("reconstruction_error", 1.0)) <= 1e-5
        ):
            raise SystemExit(f"invalid support manifest: {path}")
PY

for dataset in "${datasets[@]}"; do
  "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
    --seeds 41-60 --shots 5 --anchors "${anchor_csv}" \
    --variants "${variant_csv}" --operating-dir "${OPERATING_DIR}" \
    --support-map-dir "${SUPPORT_DIR}" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_tiebreak_simplification.py" \
  --protocol "${RUN_DIR}/FROZEN_PROTOCOL.json" \
  --input-dir "${RUN_DIR}/results" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

"${PYTHON_BIN}" - "${UPGRADE_DIR}/FINAL_METHOD.json" \
  "${RUN_DIR}/FROZEN_PROTOCOL.json" "${RUN_DIR}/analysis/analysis.json" \
  "${RUN_DIR}/FINAL_METHOD.json" <<'PY'
import hashlib, json, pathlib, sys
prior_path, protocol_path, analysis_path, output_path = map(pathlib.Path, sys.argv[1:])
prior = json.loads(prior_path.read_text())
analysis = json.loads(analysis_path.read_text())
if (
    prior.get("schema") != "tiebreak_final-method-decision-v1"
    or prior.get("final_variant") != "support_selected_semantic_predictive_t"
    or prior.get("decision_complete") is not True
    or analysis.get("schema") != "tiebreak_prospective-simplification-decision-v1"
):
    raise SystemExit("invalid prior or simplification decision")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
record = {
    "schema": "tiebreak_final-method-decision-v2",
    "decision_complete": True,
    "prior_final_variant": prior["final_variant"],
    "candidate_variant": analysis["candidate_variant"],
    "simplification_passed": analysis["simplified"],
    "final_variant": analysis["final_variant"],
    "frozen_protocol": str(protocol_path),
    "frozen_protocol_sha256": digest(protocol_path),
    "prospective_analysis": str(analysis_path),
    "prospective_analysis_sha256": digest(analysis_path),
    "prior_decision": str(prior_path),
    "prior_decision_sha256": digest(prior_path),
    "decision_rule": "simplify iff every frozen efficacy and noninferiority criterion passes; otherwise retain the prospectively promoted incumbent"
}
output_path.write_text(json.dumps(record, indent=1) + "\n")
PY

(
  cd "${RUN_DIR}"
  find code_v1 -type f -print0 | sort -z | xargs -0 sha256sum >CODE_SHA256SUMS
  find support_maps_seed41_60 -type f -print0 | sort -z | xargs -0 sha256sum \
    >SUPPORT_SHA256SUMS
  find results analysis -type f -print0 | sort -z | xargs -0 sha256sum \
    >RESULT_SHA256SUMS
  sha256sum FINAL_METHOD.json >>RESULT_SHA256SUMS
)
printf '%s\n' "$(date --iso-8601=seconds)" >"${RUN_DIR}/COMPLETE"
printf 'complete: %s\n' "${RUN_DIR}"
