#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_UPGRADE_DIR:-${ROOT_DIR}/experiments/tiebreak_upgrade_20260813}
CODE_DIR=${RUN_DIR}/code_v1
SOURCE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LEGACY_SOURCE_DIR=${TIEBREAK_LEGACY_SOURCE_DIR:-${SOURCE_DIR}/../results/TIEBREAK_HYCAL-MULTISHOT-20260812/code_v1}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
SUPPORT_DIR=${RUN_DIR}/support_maps_seed21_40
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
test -d "${LEGACY_SOURCE_DIR}"
mkdir -p "${CODE_DIR}"
for source in core.py derive.py arms.py run_exact_bimc_eval.py prepare_support_maps.py; do
  test -f "${LEGACY_SOURCE_DIR}/${source}"
  cp -- "${LEGACY_SOURCE_DIR}/${source}" "${CODE_DIR}/${source}"
done
for source in compact_tiebreak.py design_tiebreak.py derive_compact_exact.py \
  derive_design_multiscore.py run_design_multiscore.py select_tiebreak_upgrade.py \
  validate_tiebreak_upgrade_base.py analyze_tiebreak_upgrade.py test_design_tiebreak.py \
  test_upgrade_statistics.py test_ula_anchor.py multiscore_anchors.py \
  run_exact_multiscore.py fdr_anchor.py hycal.py backbone_bundle.py ula_anchor.py \
  run_tiebreak_upgrade_queue.sh; do
  test -f "${SOURCE_DIR}/${source}"
  cp -- "${SOURCE_DIR}/${source}" "${CODE_DIR}/${source}"
done
for source in core.py compact_tiebreak.py design_tiebreak.py derive_design_multiscore.py \
  run_design_multiscore.py select_tiebreak_upgrade.py analyze_tiebreak_upgrade.py \
  validate_tiebreak_upgrade_base.py \
  prepare_support_maps.py test_design_tiebreak.py test_upgrade_statistics.py derive.py derive_compact_exact.py \
  test_ula_anchor.py \
  multiscore_anchors.py run_exact_multiscore.py run_exact_bimc_eval.py arms.py \
  fdr_anchor.py hycal.py backbone_bundle.py ula_anchor.py run_tiebreak_upgrade_queue.sh; do
  test -f "${CODE_DIR}/${source}"
done
mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/base_validation" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

on_error() {
  local status=$?
  printf '%s status=%d\n' "$(date --iso-8601=seconds)" "${status}" \
    >"${RUN_DIR}/FAILED"
  exit "${status}"
}
trap on_error ERR

(
  cd "${CODE_DIR}"
  "${PYTHON_BIN}" -m unittest \
    test_design_tiebreak.py test_ula_anchor.py test_upgrade_statistics.py -v
) >"${RUN_DIR}/logs/unit_tests.log" 2>&1

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_design-multiscore-derivation-v1"
    and d.get("dataset") == sys.argv[2]
    and d.get("anchor") == sys.argv[3]
    and d.get("variant") == sys.argv[4]
    and int(d.get("shots", -1)) == 5
    and int(d.get("episode_offset", -1)) == 0
    and d.get("isolation_audit", {}).get("source_episode_indices")
        == list(range(int(d.get("episodes", -1))))
    and set(d.get("public_config", {})) == {"K", "eta"}
    and d.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
    and d.get("isolation_audit", {}).get("target_rows_deleted_before_derivation", 0) > 0
)
raise SystemExit(0 if ok else 1)
PY
}

datasets=(cifar100 cub200 miniimagenet)
anchors=(clip_zeroshot cosine_ncm bimc_ens)
variants=(canonical pooled_predictive_t class_name_axis class_name_predictive_t dual_semantic dual_semantic_predictive_t support_selected_semantic support_selected_semantic_predictive_t)
for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      artifact="${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json"
      if ! complete_derivation "${artifact}" "${dataset}" "${anchor}" "${variant}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/derive_design_multiscore.py" \
          "${dataset}" "${anchor}" "${variant}" --shots 5 --out "${artifact}" \
          >"${RUN_DIR}/logs/derive_${dataset}_${anchor}_${variant}.log" 2>&1
      fi
    done
  done
done

complete_base_validation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" "$5" <<'PY'
import hashlib, json, pathlib, sys
p = pathlib.Path(sys.argv[1])
fit = pathlib.Path(sys.argv[5])
if not p.is_file() or not fit.is_file():
    raise SystemExit(1)
d = json.loads(p.read_text())
h = hashlib.sha256(fit.read_bytes()).hexdigest()
ok = (
    d.get("schema") == "tiebreak_base-holdout-validation-v1"
    and d.get("dataset") == sys.argv[2]
    and d.get("anchor") == sys.argv[3]
    and d.get("variant") == sys.argv[4]
    and int(d.get("shots", -1)) == 5
    and d.get("fit_artifact_sha256") == h
    and d.get("episodes_disjoint") is True
    and d.get("validation_episode_indices") == list(range(401, 407))
    and d.get("isolation_audit", {}).get("all_pseudo_sessions_included") is True
    and d.get("isolation_audit", {}).get("target_rows_deleted_before_derivation", 0) > 0
)
raise SystemExit(0 if ok else 1)
PY
}

for dataset in "${datasets[@]}"; do
  for anchor in "${anchors[@]}"; do
    for variant in "${variants[@]}"; do
      fit="${RUN_DIR}/derived/${dataset}_${anchor}_${variant}.json"
      validation="${RUN_DIR}/base_validation/${dataset}_${anchor}_${variant}.json"
      if ! complete_base_validation \
        "${validation}" "${dataset}" "${anchor}" "${variant}" "${fit}"; then
        "${PYTHON_BIN}" "${CODE_DIR}/validate_tiebreak_upgrade_base.py" \
          "${dataset}" "${anchor}" "${variant}" --fit "${fit}" \
          --episodes 6 --episode-offset 401 --out "${validation}" \
          >"${RUN_DIR}/logs/base_validate_${dataset}_${anchor}_${variant}.log" 2>&1
      fi
    done
  done
done

"${PYTHON_BIN}" "${CODE_DIR}/select_tiebreak_upgrade.py" \
  --fit-dir "${RUN_DIR}/derived" \
  --validation-dir "${RUN_DIR}/base_validation" \
  --out "${RUN_DIR}/base_selection.json" \
  >"${RUN_DIR}/logs/base_selection.log" 2>&1
sha256sum "${RUN_DIR}/base_selection.json" >"${RUN_DIR}/BASE_SELECTION_SHA256SUMS"

selected=$("${PYTHON_BIN}" - "${RUN_DIR}/base_selection.json" <<'PY'
import json, pathlib, sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
print(payload["selected_variant"])
PY
)
case "${selected}" in
  canonical|pooled_predictive_t|class_name_axis|class_name_predictive_t|dual_semantic|dual_semantic_predictive_t|support_selected_semantic|support_selected_semantic_predictive_t) ;;
  *) printf 'invalid selected variant: %s\n' "${selected}" >&2; exit 2 ;;
esac

promoted=false
if [[ "${selected}" != canonical ]]; then
  # Do not even materialize the prospective support resamplings until the
  # immutable base-only selector has named the single eligible challenger.
  # This makes the selector's information boundary physically auditable.
  mkdir -p "${SUPPORT_DIR}"
  "${PYTHON_BIN}" "${CODE_DIR}/prepare_support_maps.py" \
    --datasets cifar100,cub200,miniimagenet --shots 5 --seeds 21-40 \
    --out-dir "${SUPPORT_DIR}" >"${RUN_DIR}/logs/support_maps.log" 2>&1
  test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_*_k5_seed*.json' | wc -l)" -eq 60
  test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f | wc -l)" -eq 61
  "${PYTHON_BIN}" - "${SUPPORT_DIR}" <<'PY'
import json, pathlib, sys

root = pathlib.Path(sys.argv[1])
summary_path = root / "summary.json"
if not summary_path.is_file():
    raise SystemExit(f"missing prospective campaign summary: {summary_path}")
summary = json.loads(summary_path.read_text())
summary_valid = (
    summary.get("schema") == "ojcs-support-map-campaign-v2"
    and summary.get("datasets") == ["cifar100", "cub200", "miniimagenet"]
    and summary.get("shots") == [5]
    and summary.get("seeds") == list(range(21, 41))
    and summary.get("all_reconstruction_errors_within_1e-5") is True
    and len(summary.get("runs", [])) == 60
)
if not summary_valid:
    raise SystemExit(f"invalid prospective campaign summary: {summary_path}")
for dataset in ("cifar100", "cub200", "miniimagenet"):
    for seed in range(21, 41):
        path = root / f"support_{dataset}_k5_seed{seed}.json"
        if not path.is_file():
            raise SystemExit(f"missing prospective support manifest: {path}")
        record = json.loads(path.read_text())
        widths = {len(rows) for rows in record.get("support_by_class", {}).values()}
        valid = (
            record.get("schema") == "ojcs-support-map-v2"
            and record.get("dataset") == dataset
            and int(record.get("shots", -1)) == 5
            and int(record.get("seed", -1)) == seed
            and widths == {5}
            and float(record.get("reconstruction_error", 1.0)) <= 1e-5
        )
        if not valid:
            raise SystemExit(f"invalid prospective support manifest: {path}")
PY

  complete_result() {
    "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(1)
d = json.loads(p.read_text())
ok = (
    d.get("schema") == "tiebreak_design-multiscore-exact-eval-v1"
    and d.get("dataset") == sys.argv[3]
    and int(d.get("shots", -1)) == 5
    and d.get("completed_seeds") == list(range(21, 41))
    and d.get("selected_anchors") == ["clip_zeroshot", "cosine_ncm", "bimc_ens"]
    and d.get("selected_variants") == ["canonical", sys.argv[2]]
    and d.get("integrity", {}).get("all_pass") is True
    and len(d.get("integrity", {}).get("support_manifests", [])) == 20
)
raise SystemExit(0 if ok else 1)
PY
  }

  for dataset in "${datasets[@]}"; do
    result="${RUN_DIR}/results/${dataset}.json"
    if ! complete_result "${result}" "${selected}" "${dataset}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/run_design_multiscore.py" "${dataset}" \
        --seeds 21-40 --shots 5 --anchors clip_zeroshot,cosine_ncm,bimc_ens \
        --variants "canonical,${selected}" --operating-dir "${RUN_DIR}/derived" \
        --support-map-dir "${SUPPORT_DIR}" --out "${result}" \
        >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
      complete_result "${result}" "${selected}" "${dataset}"
    fi
  done

  "${PYTHON_BIN}" "${CODE_DIR}/analyze_tiebreak_upgrade.py" \
    --selection "${RUN_DIR}/base_selection.json" \
    --input-dir "${RUN_DIR}/results" \
    --out "${RUN_DIR}/analysis/analysis.json" \
    --markdown "${RUN_DIR}/analysis/RESULTS.md" \
    >"${RUN_DIR}/logs/analysis.log" 2>&1
  promoted=$("${PYTHON_BIN}" - \
    "${RUN_DIR}/analysis/analysis.json" "${selected}" <<'PY'
import json, pathlib, sys
record = json.loads(pathlib.Path(sys.argv[1]).read_text())
if (
    record.get("schema") != "tiebreak_prospective-upgrade-validation-v1"
    or record.get("selected_variant") != sys.argv[2]
):
    raise SystemExit("invalid prospective promotion artifact")
print("true" if record.get("promoted") is True else "false")
PY
  )
else
  printf '%s\n' \
    'Base-only gate retained canonical TIEBREAK; prospective target evaluation was not opened.' \
    >"${RUN_DIR}/analysis/RESULTS.md"
  rm -f -- "${RUN_DIR}/analysis/analysis.json"
fi

"${PYTHON_BIN}" - \
  "${RUN_DIR}/base_selection.json" \
  "${RUN_DIR}/analysis/analysis.json" \
  "${RUN_DIR}/FINAL_METHOD.json" \
  "${selected}" "${promoted}" <<'PY'
import hashlib, json, pathlib, sys

selection_path = pathlib.Path(sys.argv[1])
prospective_path = pathlib.Path(sys.argv[2])
output = pathlib.Path(sys.argv[3])
selected = sys.argv[4]
promoted = sys.argv[5] == "true"
selection = json.loads(selection_path.read_text())
if selection.get("selected_variant") != selected:
    raise SystemExit("selected variant drift")
if selected == "canonical" and promoted:
    raise SystemExit("canonical cannot be marked as a promoted replacement")
if selected != "canonical" and not prospective_path.is_file():
    raise SystemExit("candidate selection is missing prospective validation")
record = {
    "schema": "tiebreak_final-method-decision-v1",
    "decision_complete": True,
    "base_selected_variant": selected,
    "replacement_promoted": promoted,
    "final_variant": selected if promoted else "canonical",
    "selection_artifact": str(selection_path.resolve()),
    "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
    "prospective_artifact": (
        str(prospective_path.resolve()) if prospective_path.is_file() else None
    ),
    "prospective_sha256": (
        hashlib.sha256(prospective_path.read_bytes()).hexdigest()
        if prospective_path.is_file() else None
    ),
    "decision_rule": (
        "promote only the single base-selected replacement if every frozen "
        "prospective criterion passes; otherwise retain canonical"
    ),
}
temporary = output.with_suffix(output.suffix + ".tmp")
temporary.write_text(json.dumps(record, indent=1) + "\n")
temporary.replace(output)
PY

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
find "${RUN_DIR}/derived" "${RUN_DIR}/base_validation" -maxdepth 1 \
  -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum \
  >"${RUN_DIR}/DERIVATION_SHA256SUMS"
if compgen -G "${SUPPORT_DIR}/*.json" >/dev/null; then
  find "${SUPPORT_DIR}" -maxdepth 1 -type f -name '*.json' -print0 \
    | sort -z | xargs -0 sha256sum >"${RUN_DIR}/SUPPORT_SHA256SUMS"
else
  rm -f -- "${RUN_DIR}/SUPPORT_SHA256SUMS"
fi
if compgen -G "${RUN_DIR}/results/*.json" >/dev/null; then
  find "${RUN_DIR}/results" "${RUN_DIR}/analysis" -maxdepth 1 -type f \
    ! -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum \
    >"${RUN_DIR}/RESULT_SHA256SUMS"
fi
printf '%s base_selected=%s promoted=%s final=%s\n' \
  "$(date --iso-8601=seconds)" "${selected}" "${promoted}" \
  "$([[ "${promoted}" == true ]] && printf '%s' "${selected}" || printf canonical)" \
  >"${RUN_DIR}/COMPLETE"
trap - ERR
