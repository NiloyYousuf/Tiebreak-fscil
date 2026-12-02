#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
UPGRADE_DIR=${TIEBREAK_UPGRADE_DIR:-${ROOT_DIR}/experiments/tiebreak_upgrade_20260813}
PRIOR_DIR=${TIEBREAK_PRIOR_DIR:-${ROOT_DIR}/experiments/tiebreak_simplification_20260813}
RUN_DIR=${TIEBREAK_ADAPTIVE_DIR:-${ROOT_DIR}/experiments/tiebreak_adaptive_20260813}
SOURCE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE_DIR=${RUN_DIR}/code_v1
FIT_DIR=${RUN_DIR}/derived
VALIDATION_DIR=${RUN_DIR}/base_validation
SUPPORT_DIR=${RUN_DIR}/support_maps_seed61_80
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
PROTOCOL_SOURCE=${SOURCE_DIR}/TIEBREAK_ADAPTIVE_EXTENSION_PROTOCOL_20260813.json
PROTOCOL_SHA256=6c2b73b251728a2ab2e5c45cf782a8648e0ed6699fffca41485664e4f88b1d90
INCUMBENT=support_selected_semantic_predictive_t
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${UPGRADE_DIR}/code_v1"
test -d "${UPGRADE_DIR}/derived"
test -f "${PRIOR_DIR}/FINAL_METHOD.json"
test -f "${PROTOCOL_SOURCE}"
test "$(sha256sum "${PROTOCOL_SOURCE}" | cut -d' ' -f1)" = "${PROTOCOL_SHA256}"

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
cp -a -- "${UPGRADE_DIR}/code_v1/." "${CODE_DIR}/"
for source in \
  design_tiebreak.py derive_design_multiscore.py run_design_multiscore.py \
  test_design_tiebreak.py validate_adaptive_base.py select_adaptive_tiebreak.py \
  analyze_adaptive_upgrade.py test_adaptive_extension.py; do
  test -f "${SOURCE_DIR}/${source}"
  cp -- "${SOURCE_DIR}/${source}" "${CODE_DIR}/${source}"
done

if [[ -f ${RUN_DIR}/FROZEN_PROTOCOL.json ]]; then
  test "$(sha256sum "${RUN_DIR}/FROZEN_PROTOCOL.json" | cut -d' ' -f1)" \
    = "${PROTOCOL_SHA256}"
else
  cp -- "${PROTOCOL_SOURCE}" "${RUN_DIR}/FROZEN_PROTOCOL.json"
fi
# The protocol consistency test resolves the frozen specification beside the
# staged test module. Keep this byte-identical copy inside the code snapshot.
cp -- "${PROTOCOL_SOURCE}" \
  "${CODE_DIR}/TIEBREAK_ADAPTIVE_EXTENSION_PROTOCOL_20260813.json"
printf '%s  %s\n' "${PROTOCOL_SHA256}" FROZEN_PROTOCOL.json \
  >"${RUN_DIR}/PROTOCOL_SHA256SUMS"
test -f "${RUN_DIR}/STARTED" || date --iso-8601=seconds >"${RUN_DIR}/STARTED"

write_status() {
  printf '%s state=%s\n' "$(date --iso-8601=seconds)" "$1" \
    >"${RUN_DIR}/STATUS"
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
    test_design_tiebreak.py test_adaptive_extension.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

mapfile -t variants < <(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" - <<'PY'
from select_adaptive_tiebreak import CANDIDATES
print("\n".join(CANDIDATES))
PY
)
test "${#variants[@]}" -eq 15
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

write_status base_fit
for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      artifact="${FIT_DIR}/${dataset}_${anchor}_${variant}.json"
      if [[ ${variant} == "${INCUMBENT}" ]] && ! complete_fit \
        "${artifact}" "${dataset}" "${anchor}" "${variant}"; then
        source="${UPGRADE_DIR}/derived/${dataset}_${anchor}_${variant}.json"
        complete_fit "${source}" "${dataset}" "${anchor}" "${variant}"
        cp -- "${source}" "${artifact}"
      fi
      if ! complete_fit "${artifact}" "${dataset}" "${anchor}" "${variant}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
          "${dataset}" "${anchor}" "${variant}" --episodes 6 \
          --episode-offset 0 --shots 5 --out "${artifact}" \
          >"${RUN_DIR}/logs/fit_${dataset}_${anchor}_${variant}.log" 2>&1
        complete_fit "${artifact}" "${dataset}" "${anchor}" "${variant}"
      fi
    done
  done
done

complete_validation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" "$5" <<'PY'
import hashlib, json, pathlib, sys
path=pathlib.Path(sys.argv[1]); fit=pathlib.Path(sys.argv[5])
if not path.is_file() or not fit.is_file(): raise SystemExit(1)
record=json.loads(path.read_text())
valid=(
 record.get("schema")=="tiebreak_adaptive-base-holdout-validation-v1"
 and record.get("dataset")==sys.argv[2]
 and record.get("anchor")==sys.argv[3]
 and record.get("variant")==sys.argv[4]
 and record.get("fit_artifact_sha256")==hashlib.sha256(fit.read_bytes()).hexdigest()
 and record.get("fit_episode_indices")==list(range(6))
 and record.get("validation_episode_indices")==list(range(1201,1207))
 and record.get("episodes_disjoint") is True
 and record.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True
 and record.get("isolation_audit",{}).get("target_rows_deleted_before_derivation",0)>0
)
raise SystemExit(0 if valid else 1)
PY
}

write_status base_validation
for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      fit="${FIT_DIR}/${dataset}_${anchor}_${variant}.json"
      validation="${VALIDATION_DIR}/${dataset}_${anchor}_${variant}.json"
      if ! complete_validation \
        "${validation}" "${dataset}" "${anchor}" "${variant}" "${fit}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/validate_adaptive_base.py" \
          "${dataset}" "${anchor}" "${variant}" --fit "${fit}" \
          --episodes 6 --episode-offset 1201 --out "${validation}" \
          >"${RUN_DIR}/logs/validate_${dataset}_${anchor}_${variant}.log" 2>&1
        complete_validation \
          "${validation}" "${dataset}" "${anchor}" "${variant}" "${fit}"
      fi
    done
  done
done

write_status base_selection
"${PYTHON_BIN}" "${CODE_DIR}/select_adaptive_tiebreak.py" \
  --fit-dir "${FIT_DIR}" --validation-dir "${VALIDATION_DIR}" \
  --out "${RUN_DIR}/base_selection.json" \
  >"${RUN_DIR}/logs/base_selection.log" 2>&1
selected=$("${PYTHON_BIN}" - "${RUN_DIR}/base_selection.json" <<'PY'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text())["selected_variant"])
PY
)
if [[ ! " ${variants[*]} " =~ " ${selected} " ]]; then
  printf 'invalid selected variant: %s\n' "${selected}" >&2
  exit 4
fi

write_final() {
  "${PYTHON_BIN}" - "${PRIOR_DIR}/FINAL_METHOD.json" \
    "${RUN_DIR}/FROZEN_PROTOCOL.json" "${RUN_DIR}/base_selection.json" \
    "$1" "${RUN_DIR}/FINAL_METHOD.json" <<'PY'
import hashlib, json, pathlib, sys
prior_path, protocol_path, selection_path, analysis_name, output_path = map(pathlib.Path, sys.argv[1:])
prior=json.loads(prior_path.read_text())
selection=json.loads(selection_path.read_text())
if prior.get("final_variant") != "support_selected_semantic_predictive_t":
    raise SystemExit("unexpected prior final method")
analysis=None
if str(analysis_name) != "NONE":
    analysis=json.loads(analysis_name.read_text())
    final=analysis["final_variant"]
    promoted=analysis["promoted"]
else:
    final=prior["final_variant"]
    promoted=False
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
record={
 "schema":"tiebreak_final-method-decision-v3",
 "decision_complete":True,
 "prior_final_variant":prior["final_variant"],
 "base_selected_variant":selection["selected_variant"],
 "base_replacement_eligible":selection["replacement_eligible"],
 "adaptive_promoted":promoted,
 "target_supports_materialized":analysis is not None,
 "final_variant":final,
 "protocol_sha256":digest(protocol_path),
 "selection_sha256":digest(selection_path),
 "prospective_analysis_sha256":None if analysis is None else digest(analysis_name),
 "decision_rule":"promote only the single base-selected adaptive challenger if every frozen target criterion passes; otherwise retain the incumbent"
}
output_path.write_text(json.dumps(record,indent=1)+"\n")
PY
}

if [[ ${selected} == "${INCUMBENT}" ]]; then
  write_status complete_no_base_challenger
  "${PYTHON_BIN}" - "${RUN_DIR}/base_selection.json" \
    "${RUN_DIR}/analysis/RESULTS.md" <<'PY'
import json, pathlib, sys
x=json.loads(pathlib.Path(sys.argv[1]).read_text())
best=next(row for row in x["candidate_summary"] if row["variant"]==x["best_overall_candidate"])
pathlib.Path(sys.argv[2]).write_text(
 "# Adaptive TIEBREAK base-only screen\n\n"
 "No adaptive challenger passed the frozen base-only gate; target seeds 61--80 were not materialized.\n\n"
 f"Best candidate: `{best['variant']}`; mean gain {100*best['mean_gain_vs_incumbent']:+.3f} point; "
 f"wins {best['context_wins_vs_incumbent']}/9.\n"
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
import json, pathlib, sys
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
      canonical_source="${UPGRADE_DIR}/derived/${dataset}_${anchor}_canonical.json"
      canonical_target="${FIT_DIR}/${dataset}_${anchor}_canonical.json"
      test -f "${canonical_source}"
      cp -- "${canonical_source}" "${canonical_target}"
    done
  done
  variant_csv="canonical,${INCUMBENT},${selected}"
  write_status target_evaluation
  for dataset in "${datasets[@]}"; do
    "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
      --seeds 61-80 --shots 5 --anchors clip_zeroshot,cosine_ncm,bimc_ens \
      --variants "${variant_csv}" --operating-dir "${FIT_DIR}" \
      --support-map-dir "${SUPPORT_DIR}" \
      --out "${RUN_DIR}/results/${dataset}.json" \
      >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
  done
  write_status target_analysis
  "${PYTHON_BIN}" "${CODE_DIR}/analyze_adaptive_upgrade.py" \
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
