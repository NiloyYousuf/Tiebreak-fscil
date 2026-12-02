#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR=${BIMC_ROOT:-${BIMC_ROOT}}
RUN_DIR=${VENUE_HYCAL_DIR:-${ROOT_DIR}/experiments/tiebreak_hycal_20260811}
CODE_DIR=${RUN_DIR}/code_v1
PYTHON_BIN=${VENUE_HYCAL_PYTHON:-${CONDA_ENV}/bin/python}
SOURCE_MAP_DIR=${ROOT_DIR}/experiments/clef_ablations/support_maps
SUPPORT_MAP_DIR=${RUN_DIR}/support_maps_k5
export BIMC_ROOT=${ROOT_DIR}

[[ $(findmnt -n -o TARGET -T "${ROOT_DIR}") == ${WORK_ROOT}/newVolume ]]
test -x "${PYTHON_BIN}"
test -d "${SOURCE_MAP_DIR}"
for source in arms.py backbone_bundle.py compact_tiebreak.py core.py derive.py \
  derive_compact_exact.py derive_multiscore_compact.py hycal.py \
  multiscore_anchors.py run_exact_bimc_eval.py run_exact_multiscore.py \
  analyze_exact_multiscore.py test_hycal.py HYCAL_RECONSTRUCTION.md; do
  test -f "${CODE_DIR}/${source}"
done

mkdir -p "${RUN_DIR}/derived" "${RUN_DIR}/results" "${RUN_DIR}/analysis" \
  "${RUN_DIR}/logs" "${SUPPORT_MAP_DIR}"

"${PYTHON_BIN}" - "${SOURCE_MAP_DIR}" "${SUPPORT_MAP_DIR}" <<'PY'
import json
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
for dataset in ("cifar100", "cub200", "miniimagenet"):
    for seed in range(1, 21):
        path = source / ("support_%s_seed%d.json" % (dataset, seed))
        record = json.loads(path.read_text())
        if (
            record.get("dataset") != dataset
            or int(record.get("seed", -1)) != seed
            or float(record.get("reconstruction_error", -1.0)) > 1e-5
            or {len(rows) for rows in record["support_by_class"].values()} != {5}
        ):
            raise RuntimeError("invalid verified source support map %s" % path)
        record["shots"] = 5
        target = output / ("support_%s_k5_seed%d.json" % (dataset, seed))
        target.write_text(json.dumps(record, indent=1) + "\n")
print("prepared 60 verified five-shot support manifests", flush=True)
PY

"${PYTHON_BIN}" -m unittest discover -s "${CODE_DIR}" -p 'test_hycal.py' -v \
  >"${RUN_DIR}/logs/unit_hycal.log" 2>&1

for dataset in cifar100 cub200 miniimagenet; do
  "${PYTHON_BIN}" "${CODE_DIR}/derive_multiscore_compact.py" \
    "${dataset}" hycal \
    --out "${RUN_DIR}/derived/${dataset}_hycal.json" \
    >"${RUN_DIR}/logs/derive_${dataset}_hycal.log" 2>&1
done

for dataset in cifar100 cub200 miniimagenet; do
  "${PYTHON_BIN}" "${CODE_DIR}/run_exact_multiscore.py" "${dataset}" \
    --anchors hycal \
    --seeds 1-20 \
    --operating-dir "${RUN_DIR}/derived" \
    --support-map-dir "${SUPPORT_MAP_DIR}" \
    --out "${RUN_DIR}/results/${dataset}.json" \
    >"${RUN_DIR}/logs/eval_${dataset}.log" 2>&1
done

"${PYTHON_BIN}" "${CODE_DIR}/analyze_exact_multiscore.py" \
  --anchors hycal \
  --input-dir "${RUN_DIR}/results" \
  --out "${RUN_DIR}/analysis/analysis.json" \
  --markdown "${RUN_DIR}/analysis/RESULTS.md" \
  >"${RUN_DIR}/logs/analysis.log" 2>&1

sha256sum "${CODE_DIR}"/*.py "${CODE_DIR}"/*.sh "${CODE_DIR}"/*.md \
  >"${RUN_DIR}/CODE_SHA256SUMS"
sha256sum "${RUN_DIR}"/derived/*.json >"${RUN_DIR}/DERIVATION_SHA256SUMS"
sha256sum "${RUN_DIR}"/results/*.json "${RUN_DIR}"/analysis/* \
  >"${RUN_DIR}/RESULT_SHA256SUMS"
date --iso-8601=seconds >"${RUN_DIR}/COMPLETED"
