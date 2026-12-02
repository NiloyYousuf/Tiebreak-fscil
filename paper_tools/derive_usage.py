#!/usr/bin/env python3
"""Freeze the measured pair/prompt accounting and scoped sparse benchmarks."""
import hashlib,json,math,statistics as st
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
SOURCE=HERE.parent/'experiments/pair-usage-20261126'
DS=['cifar100','cub200','miniimagenet']
E=json.loads((HERE/'data/eight.json').read_text());REV='arbiter-predictive-pairwise-v1'
assert E['method_revision']==REV
paths=[SOURCE/'analysis/summary.json',SOURCE/'analysis/geometry_model_comparison.json',SOURCE/'PROTOCOL.json']
paths += [SOURCE/'collected'/(ds+suffix) for ds in DS for suffix in ['_bank_coverage.json','_sparse_benchmark.json']]
operating={ds:{sc:r['operating'] for sc,r in cells.items()} for ds,cells in E['primary'].items()}
if not all(p.exists() for p in paths):
 p=HERE/'data/usage.json';old=json.loads(p.read_text());assert old['method_revision']==REV and old['operating']==operating
 print('Usage archive absent; retaining tracked current-rule data/usage.json with recorded input hashes.')
 raise SystemExit(0)
summary=json.loads(paths[0].read_text());geometry=json.loads(paths[1].read_text());protocol=json.loads(paths[2].read_text())
assert protocol['method_revision']==REV and protocol['operating_settings']==operating
coverage={ds:json.loads((SOURCE/'collected'/(ds+'_bank_coverage.json')).read_text()) for ds in DS}
sparse={ds:json.loads((SOURCE/'collected'/(ds+'_sparse_benchmark.json')).read_text()) for ds in DS}
for ds in DS:
 s=summary['datasets'][ds];c=coverage[ds];b=sparse[ds];C=s['classes']
 assert c['full_bank_comparative_prompts']==3*C*(C-1)
 assert c['full_bank_pairs']==C*(C-1)//2
 assert c['all_scorers_all_20_seeds']['comparative_prompts']==s['campaign_union_comparative_prompts']
 assert c['all_scorers_all_20_seeds']['pairs']==s['campaign_union_pairs']
 assert set(c['by_scorer'])==set(E['scorers'])
 for sc in E['scorers']:assert s['scorers'][sc]['K']==operating[ds][sc]['K']
 for key in ['one_scorer_expected_k_seed_subset','all_scorers_expected_k_seed_subset']:
  vals=[c[key][str(k)]['comparative_prompts'] for k in range(1,21)]
  assert all(x<=y+1e-7 for x,y in zip(vals,vals[1:]))
 assert abs(c['all_scorers_expected_k_seed_subset']['1']['comparative_prompts']-c['all_scorers_expected_one_seed']['comparative_prompts']['mean'])<1e-7
 assert abs(c['all_scorers_expected_k_seed_subset']['20']['comparative_prompts']-c['all_scorers_all_20_seeds']['comparative_prompts'])<1e-7
 assert b['support_seed']==1 and len(b['rows'])==8 and '3090' in b['gpu']
 assert all(r['prediction_mismatches']==0 and r['dense']['repetitions']==3 and r['sparse']['repetitions']==3 for r in b['rows'])
 # The benchmark preserves the active-edge graph; it is not prompt pruning.
 assert b['pruning'].startswith('None:')
errs=[abs(summary['datasets'][ds]['geometry_models'][sc]['pooled_covariance']['relative_bias']) for ds in DS for sc in ['clip_zeroshot','simpleshot','teen']]
assert math.isclose(st.mean(errs),geometry['mean_absolute_relative_error_geometry'],abs_tol=1e-14)
result=dict(schema='plos-arbiter-resource-usage-v1',method_revision=REV,operating=operating,summary=summary,coverage=coverage,geometry_evaluation=geometry,sparse=sparse,settings=dict(support_draws=20,mc_per_class=256,sparse_support_seed=1,sparse_timed_repetitions=3),inputs={str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(HERE/'data/usage.json').write_text(json.dumps(result,indent=1))
print('Wrote data/usage.json: 20-draw bank coverage, 9 geometry settings, 24 one-draw sparse benchmark cases.')
