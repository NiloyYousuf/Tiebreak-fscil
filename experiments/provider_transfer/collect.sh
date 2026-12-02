#!/usr/bin/env bash
# Copy the compact outputs of the WORKERA provider-transfer campaign into ../collected.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
R=${WORK_ROOT}/tiebreak-provider-transfer-20261121
DST=${HERE}/collected
ssh -o BatchMode=yes workera "test -f ${R}/COMPLETE"
mkdir -p "${DST}"/{analysis,derived,banks,logs}
rsync -a "workera:${R}/analysis/" "${DST}/analysis/"
rsync -a "workera:${R}/derived/" "${DST}/derived/"
rsync -a --include='*.log' --exclude='*' "workera:${R}/logs/" "${DST}/logs/"
rsync -a "workera:${R}/RUN_SHA256SUMS" "workera:${R}/STARTED" "workera:${R}/COMPLETE" "${DST}/"
rsync -a "workera:${R}/code_v2/SNAPSHOT_SHA256SUMS" "${DST}/code_v2_SNAPSHOT_SHA256SUMS"
# further training-free scorers (code_v3): analysis, selections, diagnostics, provenance
mkdir -p "${DST}/scorers"
rsync -a "workera:${R}/scorers/analysis" "workera:${R}/scorers/derived" "workera:${R}/scorers/diagnostics" "${DST}/scorers/"
rsync -a "workera:${R}/scorers/regression/PASS" "${DST}/scorers/REGRESSION_PASS"
rsync -a "workera:${R}/code_v3/CODE_V3_PROVENANCE.json" "${DST}/scorers/"
rsync -a "workera:${R}/RESTARTS.txt" "${DST}/"
# bank metadata only (the banks themselves are large and stay on WORKERA)
ssh -o BatchMode=yes workera "cd ${R} && python3 - <<'PY'
import json, pathlib
for p in sorted(q for q in pathlib.Path('banks').glob('*/*.json') if not q.name.endswith('.metadata.json')):
    meta = json.loads(p.read_text())['metadata']
    meta.pop('class_list', None)
    out = p.with_name(p.stem + '.metadata.json')
    out.write_text(json.dumps(meta, indent=1))
PY"
for prov in qwen3-8b ministral-8b qwen3-30b-a3b mistral-small-24b; do
  mkdir -p "${DST}/banks/${prov}"
  rsync -a "workera:${R}/banks/${prov}/*.metadata.json" "${DST}/banks/${prov}/"
done
echo "collected into ${DST}"
