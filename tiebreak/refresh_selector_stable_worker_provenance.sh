#!/usr/bin/env bash
set -Eeuo pipefail

WORKERA_HOST=${TIEBREAK_WORKERA_HOST:-${WORKER_HOST}}
WORKERB_HOST=${TIEBREAK_WORKERB_HOST:-${WORKER_HOST}}
WORKERA_ROOT=${TIEBREAK_WORKERA_ROOT:-${WORK_ROOT}/tiebreak-final-proof}
WORKERB_ROOT=${TIEBREAK_WORKERB_ROOT:-${WORK_ROOT}/tiebreak-final-proof-worker}
WORKERA_SOURCE=${TIEBREAK_WORKERA_SOURCE_ROOT:-${BIMC_ROOT}}
WORKERB_SOURCE=${TIEBREAK_WORKERB_SOURCE_ROOT:-${WORKERB_ROOT}/canonical_bimc_source}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CAPTURE_HELPER=${SCRIPT_DIR}/capture_worker_provenance.py
RELAY=$(mktemp -d /tmp/tiebreak-selector-stable-provenance.XXXXXX)
trap 'rm -rf -- "${RELAY}"' EXIT

# The campaign roots can retain an older orchestration helper even when the
# stable selector code has already been restaged.  Publish the matching v2
# capture helper before requesting smoke-result signatures on either worker.
test -f "${CAPTURE_HELPER}"
ssh -o BatchMode=yes "${WORKERA_HOST}" "mkdir -p '${WORKERA_ROOT}/orchestration'"
ssh -o BatchMode=yes "${WORKERB_HOST}" "mkdir -p '${WORKERB_ROOT}/orchestration'"
rsync -a "${CAPTURE_HELPER}" \
  "${WORKERA_HOST}:${WORKERA_ROOT}/orchestration/capture_worker_provenance.py"
rsync -a "${CAPTURE_HELPER}" \
  "${WORKERB_HOST}:${WORKERB_ROOT}/orchestration/capture_worker_provenance.py"

if ssh -o BatchMode=yes "${WORKERA_HOST}" \
  "test -f '${WORKERA_ROOT}/FINAL_REPAIRED_TIEBREAK_STABLE_TIES_V2_FREEZE_20260825.json'"; then
  ssh -o BatchMode=yes "${WORKERA_HOST}" \
    "test -f '${WORKERA_ROOT}/PRIMARY_COMPLETE'"
else
  ssh -o BatchMode=yes "${WORKERA_HOST}" \
    "test -f '${WORKERA_ROOT}/SELECTOR_HARDENING_PRIMARY_AUDIT_COMPLETE'"
fi
ssh -o BatchMode=yes "${WORKERB_HOST}" \
  "test -f '${WORKERB_ROOT}/multishot/BASE_ONLY_PRECOMPUTE_COMPLETE'"

ssh -o BatchMode=yes "${WORKERB_HOST}" "set -Eeuo pipefail
  RUN='${WORKERB_ROOT}'
  SOURCE='${WORKERB_SOURCE}'
  PY=${CONDA_ENV}/bin/python
  OUT=\"\${RUN}/tmp/selector_stable_cross_worker_smoke\"
  mkdir -p \"\${OUT}\" \"\${RUN}/logs\"
  export BIMC_ROOT=\"\${SOURCE}\"
  export TMPDIR=\"\${RUN}/tmp\"
  export PYTHONPYCACHEPREFIX=\"\${RUN}/cache/pycache\"
  export TORCH_HOME=\"\${RUN}/cache/torch\"
  export XDG_CACHE_HOME=\"\${RUN}/cache/xdg\"
  export HF_HOME=\"\${RUN}/cache/huggingface\"
  for dataset in cifar100 cub200 miniimagenet; do
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
      \"\${PY}\" \"\${RUN}/code/run_exact_multiscore.py\" \"\${dataset}\" \
      --anchors clip_zeroshot,cosine_ncm,teen,shared_lda,bimc_sgl,bimc_ens \
      --seeds 1 --shots 5 --variant repaired \
      --operating-dir \"\${RUN}/derived/primary/k5\" \
      --support-map-dir \"\${SOURCE}/experiments/ojcs_extensions_20260810/support_maps\" \
      --out \"\${OUT}/\${dataset}.json\" \
      >\"\${RUN}/logs/selector_stable_smoke_\${dataset}.log\" 2>&1
  done
  \"\${PY}\" \"\${RUN}/orchestration/capture_worker_provenance.py\" \
    --role workerb --campaign-root \"\${RUN}\" --source-root \"\${SOURCE}\" \
    --code-dir \"\${RUN}/code\" --smoke-results \"\${OUT}\" \
    --out \"\${RUN}/WORKERB_WORKER_PROVENANCE.json\""

ssh -o BatchMode=yes "${WORKERA_HOST}" "set -Eeuo pipefail
  RUN='${WORKERA_ROOT}'
  SOURCE='${WORKERA_SOURCE}'
  PY=${CONDA_ENV}/bin/python
  OUT=\"\${RUN}/tmp/selector_stable_cross_worker_smoke\"
  mkdir -p \"\${OUT}\" \"\${RUN}/logs\"
  export BIMC_ROOT=\"\${SOURCE}\"
  export TMPDIR=\"\${RUN}/tmp\"
  export PYTHONPYCACHEPREFIX=\"\${RUN}/cache/pycache\"
  export TORCH_HOME=\"\${RUN}/cache/torch\"
  export XDG_CACHE_HOME=\"\${RUN}/cache/xdg\"
  export HF_HOME=\"\${RUN}/cache/huggingface\"
  for dataset in cifar100 cub200 miniimagenet; do
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' \
      \"\${PY}\" \"\${RUN}/code/run_exact_multiscore.py\" \"\${dataset}\" \
      --anchors clip_zeroshot,cosine_ncm,teen,shared_lda,bimc_sgl,bimc_ens \
      --seeds 1 --shots 5 --variant repaired \
      --operating-dir \"\${RUN}/derived/primary/k5\" \
      --support-map-dir \"\${SOURCE}/experiments/ojcs_extensions_20260810/support_maps\" \
      --out \"\${OUT}/\${dataset}.json\" \
      >\"\${RUN}/logs/selector_stable_smoke_\${dataset}.log\" 2>&1
  done
  \"\${PY}\" \
    \"\${RUN}/orchestration/capture_worker_provenance.py\" \
    --role workera --campaign-root \"\${RUN}\" --source-root \"\${SOURCE}\" \
    --code-dir \"\${RUN}/code\" --smoke-results \"\${OUT}\" \
    --out \"\${RUN}/WORKERA_WORKER_PROVENANCE.json\""

rsync -a "${WORKERA_HOST}:${WORKERA_ROOT}/WORKERA_WORKER_PROVENANCE.json" "${RELAY}/"
rsync -a "${WORKERB_HOST}:${WORKERB_ROOT}/WORKERB_WORKER_PROVENANCE.json" "${RELAY}/"
python3 - "${RELAY}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
workera = json.loads((root / "WORKERA_WORKER_PROVENANCE.json").read_text())
workerb = json.loads((root / "WORKERB_WORKER_PROVENANCE.json").read_text())
fields = (
    "frozen_key_source_sha256",
    "canonical_input_sha256",
    "canonical_input_manifest_sha256",
    "cross_worker_seed1_metric_sha256",
)
for field in fields:
    if workera.get(field) != workerb.get(field):
        raise SystemExit("cross-worker stable-provenance mismatch: " + field)
marker = {
    "schema": "tiebreak_selector-stable-cross-worker-match-v1",
    "method_revision": workera["method_revision"],
    "frozen_key_source_sha256": workera["frozen_key_source_sha256"],
    "canonical_input_manifest_sha256": workera["canonical_input_manifest_sha256"],
    "cross_worker_seed1_metric_sha256": workera["cross_worker_seed1_metric_sha256"],
}
(root / "SELECTOR_STABLE_CROSS_WORKER_MATCH").write_text(
    json.dumps(marker, indent=2) + "\n"
)
PY

rsync -a "${RELAY}/WORKERB_WORKER_PROVENANCE.json" "${WORKERA_HOST}:${WORKERA_ROOT}/"
rsync -a "${RELAY}/WORKERA_WORKER_PROVENANCE.json" "${WORKERB_HOST}:${WORKERB_ROOT}/"
for host_root in "${WORKERA_HOST}:${WORKERA_ROOT}" "${WORKERB_HOST}:${WORKERB_ROOT}"; do
  rsync -a "${RELAY}/SELECTOR_STABLE_CROSS_WORKER_MATCH" "${host_root}/"
done
ssh -o BatchMode=yes "${WORKERA_HOST}" "set -eu; cd '${WORKERA_ROOT}'; \
  cp -p SELECTOR_STABLE_CROSS_WORKER_MATCH CANONICAL_INPUTS_MATCH; \
  sha256sum WORKERA_WORKER_PROVENANCE.json WORKERB_WORKER_PROVENANCE.json \
    SELECTOR_STABLE_CROSS_WORKER_MATCH > WORKER_PROVENANCE_SHA256SUMS"
ssh -o BatchMode=yes "${WORKERB_HOST}" "set -eu; cd '${WORKERB_ROOT}'; \
  cp -p SELECTOR_STABLE_CROSS_WORKER_MATCH CANONICAL_INPUTS_MATCH"

printf 'selector-stable worker provenance and seed-1 signatures match\n'
