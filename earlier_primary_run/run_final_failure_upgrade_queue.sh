#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
UPGRADE_DIR=${TIEBREAK_UPGRADE_DIR:-${ROOT_DIR}/experiments/tiebreak_upgrade_20260813}
PRIOR_DIR=${TIEBREAK_PRIOR_DIR:-${ROOT_DIR}/experiments/tiebreak_failure_upgrade_20260814}
RUN_DIR=${TIEBREAK_FINAL_FAILURE_DIR:-${ROOT_DIR}/experiments/tiebreak_final_failure_20260814}
SOURCE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=${RUN_DIR}/code_v1
FIT_DIR=${RUN_DIR}/derived
VALIDATION_DIR=${RUN_DIR}/base_validation
SUPPORT_DIR=${RUN_DIR}/support_maps_seed61_80
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
PROTOCOL_SOURCE=${SOURCE_DIR}/TIEBREAK_FINAL_FAILURE_PROTOCOL_20260814.json
PROTOCOL_SHA256=5fd18537eb07a0f931aa6b32df23dab3b5304060066267d767aeee7061fffd66
INCUMBENT=support_selected_semantic_predictive_t
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${UPGRADE_DIR}/derived"
test -d "${PRIOR_DIR}/code_v1"
test -d "${PRIOR_DIR}/derived"
test -f "${PRIOR_DIR}/FINAL_METHOD.json"
test -f "${PRIOR_DIR}/base_selection.json"
test -f "${PRIOR_DIR}/COMPLETE"
test -f "${PROTOCOL_SOURCE}"
test "$(sha256sum "${PROTOCOL_SOURCE}" | cut -d' ' -f1)" = "${PROTOCOL_SHA256}"
"${PYTHON_BIN}" - "${PRIOR_DIR}/FINAL_METHOD.json" \
  "${PRIOR_DIR}/base_selection.json" <<'PY'
import json, sys
prior=json.load(open(sys.argv[1])); selection=json.load(open(sys.argv[2]))
assert prior["schema"] == "tiebreak_final-method-decision-v4"
assert prior["decision_complete"] is True
assert prior["final_variant"] == "support_selected_semantic_predictive_t"
assert prior["target_supports_materialized"] is False
assert selection["schema"] == "tiebreak_failure-driven-base-selection-v1"
assert selection["selected_variant"] == "support_selected_semantic_predictive_t"
assert selection["replacement_eligible"] is False
assert selection["prospective_seed61_80_supports_or_results_opened"] is False
PY

# Fail closed if another GPU experiment is active.  No process is signaled.
mapfile -t gpu_pids < <(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | sed '/^[[:space:]]*$/d'
)
if ((${#gpu_pids[@]})); then
  printf 'GPU already has compute processes; no process was signaled: %s\n' \
    "${gpu_pids[*]}" >&2
  exit 3
fi

mkdir -p "${CODE_DIR}" "${FIT_DIR}" "${VALIDATION_DIR}" \
  "${RUN_DIR}/results" "${RUN_DIR}/analysis" "${RUN_DIR}/logs"
cp -a -- "${PRIOR_DIR}/code_v1/." "${CODE_DIR}/"
for source in \
  design_tiebreak.py derive_design_multiscore.py run_design_multiscore.py \
  test_design_tiebreak.py validate_failure_driven_base.py \
  select_final_failure_tiebreak.py analyze_final_failure_upgrade.py \
  test_final_failure_extension.py; do
  test -f "${SOURCE_DIR}/${source}"
  cp -- "${SOURCE_DIR}/${source}" "${CODE_DIR}/${source}"
done

if [[ -f ${RUN_DIR}/FROZEN_PROTOCOL.json ]]; then
  test "$(sha256sum "${RUN_DIR}/FROZEN_PROTOCOL.json" | cut -d' ' -f1)" \
    = "${PROTOCOL_SHA256}"
else
  cp -- "${PROTOCOL_SOURCE}" "${RUN_DIR}/FROZEN_PROTOCOL.json"
fi
cp -- "${PROTOCOL_SOURCE}" \
  "${CODE_DIR}/TIEBREAK_FINAL_FAILURE_PROTOCOL_20260814.json"
printf '%s  %s\n' "${PROTOCOL_SHA256}" FROZEN_PROTOCOL.json \
  >"${RUN_DIR}/PROTOCOL_SHA256SUMS"
sha256sum "${PRIOR_DIR}/base_selection.json" "${PRIOR_DIR}/FINAL_METHOD.json" \
  >"${RUN_DIR}/PRIOR_DECISION_SHA256SUMS"
test -f "${RUN_DIR}/STARTED" || date --iso-8601=seconds >"${RUN_DIR}/STARTED"

write_status() {
  printf '%s state=%s\n' "$(date --iso-8601=seconds)" "$*" >"${RUN_DIR}/STATUS"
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
  "${PYTHON_BIN}" -m unittest \
    test_design_tiebreak test_adaptive_extension \
    test_failure_driven_extension test_final_failure_extension -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

mapfile -t variants < <(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" - <<'PY'
from select_final_failure_tiebreak import CANDIDATES
print("\n".join(CANDIDATES))
PY
)
test "${#variants[@]}" -eq 9
test "${variants[0]}" = "${INCUMBENT}"
datasets=(cifar100 cub200 miniimagenet)
anchors=(clip_zeroshot cosine_ncm bimc_ens)

complete_fit() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
path=pathlib.Path(sys.argv[1])
if not path.is_file(): raise SystemExit(1)
record=json.loads(path.read_text())
valid=(
 record.get("schema")=="tiebreak_design-multiscore-derivation-v1"
 and record.get("dataset")==sys.argv[2]
 and record.get("anchor")==sys.argv[3]
 and record.get("variant")==sys.argv[4]
 and int(record.get("shots",-1))==5
 and int(record.get("episodes",-1))==6
 and int(record.get("episode_offset",-1))==0
 and record.get("isolation_audit",{}).get("source_episode_indices")==list(range(6))
 and set(record.get("public_config",{}))=={"K","eta"}
 and record.get("anchor_parameters_selected") is False
 and record.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True
 and record.get("isolation_audit",{}).get("target_rows_deleted_before_derivation",0)>0
)
raise SystemExit(0 if valid else 1)
PY
}

for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      output=${FIT_DIR}/${dataset}_${anchor}_${variant}.json
      if complete_fit "${output}" "${dataset}" "${anchor}" "${variant}"; then
        continue
      fi
      write_status base_fit "${dataset}" "${anchor}" "${variant}"
      if [[ ${variant} == "${INCUMBENT}" ]]; then
        source=${PRIOR_DIR}/derived/${dataset}_${anchor}_${variant}.json
        test -f "${source}"
        cp -- "${source}" "${output}"
      else
        "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
          "${dataset}" "${anchor}" "${variant}" \
          --episodes 6 --episode-offset 0 --shots 5 --out "${output}" \
          >"${RUN_DIR}/logs/fit_${dataset}_${anchor}_${variant}.log" 2>&1
      fi
      complete_fit "${output}" "${dataset}" "${anchor}" "${variant}"
    done
  done
done

complete_validation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
path=pathlib.Path(sys.argv[1])
if not path.is_file(): raise SystemExit(1)
record=json.loads(path.read_text())
valid=(
 record.get("schema")=="tiebreak_final-failure-base-validation-v1"
 and record.get("dataset")==sys.argv[2]
 and record.get("anchor")==sys.argv[3]
 and record.get("variant")==sys.argv[4]
 and record.get("fit_episode_indices")==list(range(6))
 and record.get("validation_episode_indices")==list(range(3601,3613))
 and record.get("episodes_disjoint") is True
 and record.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True
 and record.get("isolation_audit",{}).get("target_rows_deleted_before_derivation",0)>0
)
raise SystemExit(0 if valid else 1)
PY
}

for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      fit=${FIT_DIR}/${dataset}_${anchor}_${variant}.json
      output=${VALIDATION_DIR}/${dataset}_${anchor}_${variant}.json
      if complete_validation "${output}" "${dataset}" "${anchor}" "${variant}"; then
        continue
      fi
      write_status fresh_base_validation "${dataset}" "${anchor}" "${variant}"
      "${PYTHON_BIN}" "${CODE_DIR}/validate_failure_driven_base.py" \
        "${dataset}" "${anchor}" "${variant}" --fit "${fit}" \
        --episodes 12 --episode-offset 3601 \
        --output-schema tiebreak_final-failure-base-validation-v1 \
        --out "${output}" \
        >"${RUN_DIR}/logs/validate_${dataset}_${anchor}_${variant}.log" 2>&1
      complete_validation "${output}" "${dataset}" "${anchor}" "${variant}"
    done
  done
done

write_status base_selection
"${PYTHON_BIN}" "${CODE_DIR}/select_final_failure_tiebreak.py" \
  --fit-dir "${FIT_DIR}" --validation-dir "${VALIDATION_DIR}" \
  --out "${RUN_DIR}/base_selection.json" \
  >"${RUN_DIR}/logs/base_selection.log" 2>&1
selected=$("${PYTHON_BIN}" - "${RUN_DIR}/base_selection.json" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))["selected_variant"])
PY
)

write_final() {
  "${PYTHON_BIN}" - "${RUN_DIR}/FROZEN_PROTOCOL.json" \
    "${RUN_DIR}/base_selection.json" "${PRIOR_DIR}/FINAL_METHOD.json" \
    "$1" "${RUN_DIR}/FINAL_METHOD.json" <<'PY'
import hashlib,json,pathlib,sys
protocol,selection,prior,analysis_path,out=map(pathlib.Path,sys.argv[1:])
s=json.loads(selection.read_text()); old=json.loads(prior.read_text())
analysis=None if str(analysis_path)=="NONE" else json.loads(analysis_path.read_text())
promoted=bool(analysis and analysis["promoted"])
payload={
 "schema":"tiebreak_final-method-decision-v5",
 "decision_complete":True,
 "prior_final_variant":old["final_variant"],
 "base_selected_variant":s["selected_variant"],
 "base_replacement_eligible":s["replacement_eligible"],
 "final_failure_promoted":promoted,
 "final_variant":analysis["final_variant"] if analysis else old["final_variant"],
 "target_supports_materialized":analysis is not None,
 "protocol_sha256":hashlib.sha256(protocol.read_bytes()).hexdigest(),
 "selection_sha256":hashlib.sha256(selection.read_bytes()).hexdigest(),
 "prospective_analysis_sha256":None if analysis is None else hashlib.sha256(analysis_path.read_bytes()).hexdigest(),
 "decision_rule":"promote only the single fresh-base-selected challenger if every frozen target criterion passes; otherwise retain the incumbent and stop structural search",
}
out.write_text(json.dumps(payload,indent=1)+"\n")
PY
}

if [[ ${selected} == "${INCUMBENT}" ]]; then
  write_status complete_no_base_challenger
  "${PYTHON_BIN}" - "${RUN_DIR}/base_selection.json" \
    "${RUN_DIR}/analysis/RESULTS.md" <<'PY'
import json,pathlib,sys
x=json.loads(pathlib.Path(sys.argv[1]).read_text())
best=next(row for row in x["candidate_summary"] if row["variant"]==x["best_overall_candidate"])
pathlib.Path(sys.argv[2]).write_text(
 "# Final failure-driven TIEBREAK fresh-base screen\n\n"
 "No challenger passed the frozen fresh-base gate; target seeds 61--80 were not materialized.\n\n"
 f"Best candidate: `{best['variant']}`; mean gain {100*best['mean_gain_vs_incumbent']:+.3f} point; "
 f"wins beyond tolerance {best['context_wins_vs_incumbent']}/9.\n"
)
PY
  write_final NONE
else
  write_status support_generation
  mkdir -p "${SUPPORT_DIR}"
  if [[ ! -f ${SUPPORT_DIR}/summary.json ]]; then
    "${PYTHON_BIN}" "${CODE_DIR}/prepare_support_maps.py" \
      --datasets cifar100,cub200,miniimagenet --shots 5 --seeds 61-80 \
      --out-dir "${SUPPORT_DIR}" >"${RUN_DIR}/logs/support_maps.log" 2>&1
  fi
  test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k5_seed*.json' | wc -l)" -eq 60
  test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f | wc -l)" -eq 61
  "${PYTHON_BIN}" - "${SUPPORT_DIR}" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]); summary=json.loads((root/"summary.json").read_text())
valid=(summary.get("schema")=="ojcs-support-map-campaign-v2"
 and summary.get("datasets")==["cifar100","cub200","miniimagenet"]
 and summary.get("shots")==[5] and summary.get("seeds")==list(range(61,81))
 and summary.get("all_reconstruction_errors_within_1e-5") is True
 and len(summary.get("runs",[]))==60)
raise SystemExit(0 if valid else 1)
PY

  for dataset in "${datasets[@]}"; do
    for anchor in "${anchors[@]}"; do
      source=${UPGRADE_DIR}/derived/${dataset}_${anchor}_canonical.json
      target=${FIT_DIR}/${dataset}_${anchor}_canonical.json
      test -f "${source}"
      cp -- "${source}" "${target}"
    done
  done
  variant_csv="canonical,${INCUMBENT},${selected}"
  for dataset in "${datasets[@]}"; do
    write_status target_evaluation "${dataset}"
    "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
      --seeds 61-80 --shots 5 --anchors clip_zeroshot,cosine_ncm,bimc_ens \
      --variants "${variant_csv}" --operating-dir "${FIT_DIR}" \
      --support-map-dir "${SUPPORT_DIR}" \
      --out "${RUN_DIR}/results/${dataset}.json" \
      >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
  done
  write_status target_analysis
  "${PYTHON_BIN}" "${CODE_DIR}/analyze_final_failure_upgrade.py" \
    --protocol "${RUN_DIR}/FROZEN_PROTOCOL.json" \
    --selection "${RUN_DIR}/base_selection.json" \
    --input-dir "${RUN_DIR}/results" \
    --out "${RUN_DIR}/analysis/analysis.json" \
    --markdown "${RUN_DIR}/analysis/RESULTS.md" \
    >"${RUN_DIR}/logs/analysis.log" 2>&1
  write_final "${RUN_DIR}/analysis/analysis.json"
fi

write_status hashing
(
  cd "${RUN_DIR}"
  find code_v1 -type f -print0 | sort -z | xargs -0 sha256sum >CODE_SHA256SUMS
  find derived base_validation -type f -print0 | sort -z | xargs -0 sha256sum \
    >BASE_SHA256SUMS
  if [[ -d support_maps_seed61_80 ]]; then
    find support_maps_seed61_80 -type f -print0 | sort -z | xargs -0 sha256sum \
      >SUPPORT_SHA256SUMS
  fi
  find analysis results -type f -print0 | sort -z | xargs -0 sha256sum \
    >RESULT_SHA256SUMS
  sha256sum base_selection.json FINAL_METHOD.json >>RESULT_SHA256SUMS
)
date --iso-8601=seconds >"${RUN_DIR}/COMPLETE"
write_status complete
printf 'complete: %s\n' "${RUN_DIR}"
