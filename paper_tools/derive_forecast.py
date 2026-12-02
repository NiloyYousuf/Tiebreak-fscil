#!/usr/bin/env python3
"""Freeze the complete training-only pair-bank forecast and check its provenance."""
import csv,hashlib,json,math,statistics as st
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
SOURCE=HERE.parent/'experiments/pair-bank-forecast-20261126'
E=json.loads((HERE/'data/eight.json').read_text());REV='arbiter-predictive-pairwise-v1'
operating={ds:{sc:r['operating'] for sc,r in cells.items()} for ds,cells in E['primary'].items()}
paths=[SOURCE/'analysis/summary.json',SOURCE/'PROTOCOL.json',SOURCE/'collected/COMPLETE.json',SOURCE/'collected/ENVIRONMENT.json',SOURCE/'analysis/per_seed_forecasts.csv',SOURCE/'analysis/monte_carlo_stability.csv']
if not all(p.exists() for p in paths) and not (HERE/'data/forecast.json').exists():
 print('Forecast archive and snapshot absent; keeping the generated forecast tables.');raise SystemExit(0)
if not all(p.exists() for p in paths):
 old=json.loads((HERE/'data/forecast.json').read_text());assert old['method_revision']==REV and old['operating']==operating
 print('Forecast archive absent; retaining current-rule data/forecast.json with recorded input hashes.')
 raise SystemExit(0)
U,P,C,ENV=[json.loads(p.read_text()) for p in paths[:4]]
assert E['method_revision']==P['method_revision']==REV
assert U['complete'] and U['completed_scorer_seed_cases']==480 and not U['missing']
assert C['state']=='complete' and C['scorer_seed_cases']==480 and C['forecasts']==960
assert C['synthetic_scorer_check_cases']==480 and C['synthetic_shortlist_disagreements']==0
assert P['support_seeds']==list(range(1,21)) and P['mc_per_class']==1024
assert U['protocol_sha256']==hashlib.sha256(paths[1].read_bytes()).hexdigest()
assert C['source_sha256']['analysis/summary.json']==hashlib.sha256(paths[0].read_bytes()).hexdigest()
seen=set();class_counts={};meta_paths=sorted((SOURCE/'collected').glob('*_seed*.json'))
for p in meta_paths:
 x=json.loads(p.read_text());assert x['method_revision']==REV and x['mc_per_class']==1024
 dims=dict(classes=x['classes'],base_classes=x['base_classes']);assert class_counts.setdefault(x['dataset'],dims)==dims
 assert x['code_sha256']==C['source_sha256']['code/forecast_worker.py']
 assert x['integrity']['support_manifest_checked']
 assert all(not x['integrity'][k] for k in ['query_features_used','query_labels_used','comparative_pair_cache_loaded'])
 for sc in x['scorers']:
  key=(x['dataset'],sc,x['seed']);assert key not in seen;seen.add(key)
  assert x['operating'][sc]==operating[x['dataset']][sc]
  assert x['scorer_implementation_checks'][sc]['shortlist_disagreements']==0
assert seen=={(ds,sc,s) for ds in P['datasets'] for sc in P['scorers'] for s in range(1,21)}
for ds in P['datasets']:
 assert len({json.dumps(x['training_assets'][ds],sort_keys=True) for x in ENV.values()})==1
 for sc in P['scorers']:
  for model in P['models']:
   cell=U['by_dataset'][ds][sc][model]
   assert cell['observed_distinct_pairs']['draws']==20
   for policy in ['reference_mass','expected_unique_mass']:
    for point in cell['policies'][policy].values():
     assert point['selected_pairs']['draws']==20
     assert 0<=point['bank_percent_of_full']['mean']<=100
     for k in ['observed_reference_coverage','observed_unique_pair_recall']:assert 0<=point[k]['mean']<=1
rows=list(csv.DictReader(paths[4].open()));pooled=[r for r in rows if r['model']=='pooled_covariance'];assert len(pooled)==480
mape=st.mean(abs(float(r['distinct_pairs_relative_error'])) for r in pooled)
assert math.isclose(mape,st.mean(U['by_dataset'][ds][sc]['pooled_covariance']['absolute_relative_error_distinct_pairs']['mean'] for ds in P['datasets'] for sc in P['scorers']),abs_tol=1e-14)
stability={ds:{sc:{} for sc in P['scorers']} for ds in P['datasets']}
for ds in P['datasets']:
 for sc in P['scorers']:
  for model in P['models']:
   rr=[r for r in rows if (r['dataset'],r['scorer'],r['model'])==(ds,sc,model)];assert len(rr)==20
   for key in ['observed_distinct_pairs','predicted_distinct_pairs']:
    values=[float(r[key]) for r in rr];s=U['by_dataset'][ds][sc][model][key]
    assert math.isclose(st.mean(values),s['mean'],abs_tol=1e-10) and math.isclose(st.stdev(values),s['sd'],abs_tol=1e-10)
stab_rows=list(csv.DictReader(paths[5].open()))
for ds in P['datasets']:
 for sc in P['scorers']:
  for model in P['models']:
   vals=[float(r['ref99_split_half_jaccard']) for r in stab_rows if (r['dataset'],r['scorer'],r['model'])==(ds,sc,model)];assert len(vals)==20
   stability[ds][sc][model]=dict(mean=st.mean(vals),sd=st.stdev(vals))
result=dict(schema='plos-arbiter-prequery-bank-forecast-v1',method_revision=REV,operating=operating,class_counts=class_counts,protocol=P,completion=C,environment=ENV,summary=U,stability=stability,distinct_count_mare=mape,inputs={str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+meta_paths})
(HERE/'data/forecast.json').write_text(json.dumps(result,indent=1))
print('Wrote data/forecast.json: 480 training-only cases, 960 forecasts; checked settings, scorer rules and seed SDs.')
