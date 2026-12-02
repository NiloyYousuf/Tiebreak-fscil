#!/usr/bin/env bash
set -Eeuo pipefail
VARIANT=${TIEBREAK_VARIANT:-canonical}

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${TIEBREAK_BACKBONE_DIR:-${ROOT_DIR}/experiments/tiebreak_backbones_20260811}
CODE_DIR=${RUN_DIR}/code_v1
SUPPORT_DIR=${TIEBREAK_SUPPORT_DIR:-${ROOT_DIR}/experiments/ojcs_extensions_20260810/support_maps}
PYTHON_BIN=${TIEBREAK_PYTHON:-${CONDA_ENV}/bin/python}
export BIMC_ROOT=${ROOT_DIR}

[[ "$(findmnt -n -o TARGET -T "${ROOT_DIR}")" == ${WORK_ROOT}/data ]]
[[ "$(findmnt -n -o FSTYPE -T "${ROOT_DIR}")" == ext4 ]]
test -x "${PYTHON_BIN}"
for source in backbone_bundle.py extract_backbone_bundle.py compact_tiebreak.py \
  derive_compact_exact.py derive_multiscore_compact.py multiscore_anchors.py \
  run_exact_multiscore.py analyze_exact_multiscore.py \
  analyze_backbone_multiscore.py; do
  test -f "${CODE_DIR}/${source}"
done
test "$(find "${SUPPORT_DIR}" -maxdepth 1 -type f -name 'support_miniimagenet_k*_seed*.json' | wc -l)" -eq 120
mkdir -p "${RUN_DIR}/bundles" "${RUN_DIR}/derived" "${RUN_DIR}/results" \
  "${RUN_DIR}/analysis" "${RUN_DIR}/logs"

complete_bundle() {
  "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import pathlib, sys, torch
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=torch.load(p,map_location="cpu",weights_only=False)
ok=(d.get("schema")=="tiebreak_backbone-bundle-v1"
    and d.get("backbone_tag")==sys.argv[2]
    and d.get("dataset")=="miniimagenet"
    and d.get("integrity",{}).get("all_pass") is True)
raise SystemExit(0 if ok else 1)
PY
}

declare -A model=(
  [vitb16]='ViT-B/16'
  [vitb32]='ViT-B/32'
  [rn101]='RN101'
  [vitl14]='ViT-L/14'
)
for tag in vitb16 vitb32 rn101 vitl14; do
  bundle="${RUN_DIR}/bundles/${tag}.pt"
  if ! complete_bundle "${bundle}" "${tag}"; then
    image_batch=96
    text_batch=512
    if [[ "${tag}" == vitl14 ]]; then
      image_batch=48
      text_batch=256
    fi
    "${PYTHON_BIN}" "${CODE_DIR}/extract_backbone_bundle.py" \
      --backbone "${model[$tag]}" --out "${bundle}" \
      --image-batch "${image_batch}" --text-batch "${text_batch}" --workers 4 \
      >"${RUN_DIR}/logs/extract_${tag}.log" 2>&1
  fi
done

complete_derivation() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" "$4" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-derivation-v1"
    and d.get("dataset")=="miniimagenet" and d.get("anchor")==sys.argv[2]
    and pathlib.Path(d.get("backbone_bundle","")).resolve()==pathlib.Path(sys.argv[3]).resolve()
    and d.get("variant")==sys.argv[4]
    and set(d.get("public_config",{}))=={"K","eta"}
    and d.get("isolation_audit",{}).get("all_pseudo_sessions_included") is True)
raise SystemExit(0 if ok else 1)
PY
}

anchors=(clip_zeroshot cosine_ncm teen shared_lda bimc_sgl bimc_ens)
for tag in vitb16 vitb32 rn101 vitl14; do
  bundle="${RUN_DIR}/bundles/${tag}.pt"
  mkdir -p "${RUN_DIR}/derived/${tag}"
  for anchor in "${anchors[@]}"; do
    artifact="${RUN_DIR}/derived/${tag}/miniimagenet_${anchor}.json"
    if ! complete_derivation "${artifact}" "${anchor}" "${bundle}" "${VARIANT}"; then
      "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
        miniimagenet "${anchor}" --shots 5 --backbone-bundle "${bundle}" \
        --variant "${VARIANT}" --out "${artifact}" \
        >"${RUN_DIR}/logs/derive_${tag}_${anchor}.log" 2>&1
    fi
  done
done

complete_result() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
ok=(d.get("schema")=="tiebreak_compact-multiscore-exact-eval-v1"
    and d.get("completed_seeds")==list(range(1,21))
    and pathlib.Path(d.get("backbone_bundle","")).resolve()==pathlib.Path(sys.argv[2]).resolve()
    and d.get("variant")==sys.argv[3]
    and d.get("integrity",{}).get("all_pass") is True)
raise SystemExit(0 if ok else 1)
PY
}

for tag in vitb16 vitb32 rn101 vitl14; do
  bundle="${RUN_DIR}/bundles/${tag}.pt"
  result="${RUN_DIR}/results/${tag}.json"
  if ! complete_result "${result}" "${bundle}" "${VARIANT}"; then
    "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" miniimagenet \
      --variant "${VARIANT}" \
      --shots 5 --support-map-dir "${SUPPORT_DIR}" \
      --backbone-bundle "${bundle}" \
      --operating-dir "${RUN_DIR}/derived/${tag}" --out "${result}" \
      >"${RUN_DIR}/logs/eval_${tag}.log" 2>&1
  fi
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_backbone_multiscore.py" \
  --run-dir "${RUN_DIR}" --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh >"${RUN_DIR}/CODE_SHA256SUMS"
find -L "${RUN_DIR}/bundles" -type f -print0 | sort -z | \
  xargs -0 sha256sum >"${RUN_DIR}/BUNDLE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
