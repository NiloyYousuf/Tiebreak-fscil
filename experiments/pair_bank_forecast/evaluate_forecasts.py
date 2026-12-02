#!/usr/bin/env python3
"""Evaluate frozen training-only forecasts against previously recorded query usage.

No model or threshold is fitted here. All budgets and target masses are fixed
in PROTOCOL.json. Scorer/seed units remain separate; no test-derived bank is
exported as a prospective forecast.
"""
import argparse,csv,hashlib,json,math,statistics as st
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1];USAGE=HERE.parent/'pair-usage-20261126';PAPER=HERE.parents[1]/'paper'
DS=['cifar100','cub200','miniimagenet'];SC=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens']

def stats(values):
 values=list(values);n=len(values);m=st.mean(values);sd=st.stdev(values) if n>1 else 0;h=2.093*sd/math.sqrt(n) if n==20 else None
 return dict(mean=m,sd=sd,draws=n,lo=m-h if h is not None else None,hi=m+h if h is not None else None)

def occupancy(q,n):
 with np.errstate(divide='ignore',invalid='raise'):return -np.expm1(n*np.log1p(-np.minimum(q,1)))

def select(weights,eligible,target):
 ids=np.flatnonzero(eligible);order=ids[np.argsort(-weights[ids],kind='stable')];total=weights[order].sum();mask=np.zeros(len(weights),bool)
 if total>0:
  k=min(len(order),int(np.searchsorted(np.cumsum(weights[order]),target*total,side='left'))+1)
  if target==1:k=int(np.count_nonzero(weights[order]>0))
  mask[order[:k]]=True
 return mask

def csvwrite(path,rows):
 if not rows:return
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--require-complete',action='store_true');args=ap.parse_args();protocol=json.loads((HERE/'PROTOCOL.json').read_text());out=HERE/'analysis';out.mkdir(exist_ok=True)
 primary=json.loads((PAPER/'data/eight.json').read_text());sources={};rows=[];forecasts=[];stability=[];seen=set();costs=np.load(HERE/'collected/evaluation_prompt_costs.npz')
 for ds in DS:
  actuals=np.load(USAGE/'collected'/(ds+'_pair_counts.npz'));sources[ds]=hashlib.sha256((USAGE/'collected'/(ds+'_pair_counts.npz')).read_bytes()).hexdigest()
  for meta_path in sorted((HERE/'collected').glob(ds+'_*_seed*.json')):
   meta=json.loads(meta_path.read_text());arrays=np.load(meta_path.with_suffix('.npz'));assert all(not meta['integrity'][k] for k in ['query_features_used','query_labels_used','comparative_pair_cache_loaded']);assert meta['integrity']['support_manifest_checked'];seed=meta['seed'];D=meta['classes'];B=meta['base_classes'];i=arrays['edge_i'].astype(int);j=arrays['edge_j'].astype(int);elig=arrays['eligible'];E=len(i);n=protocol['nominal_query_horizon'][ds];m=meta['mc_samples_per_model'];description_cost=costs[ds][i,j];full_prompts=3*D*(D-1);eligible_n=int(elig.sum())
   for sc in meta['scorers']:
    assert primary['primary'][ds][sc]['operating']==meta['operating'][sc];assert meta['scorer_implementation_checks'][sc]['shortlist_disagreements']==0
    truth=actuals['final_%s_seed%02d'%(sc,seed)][i,j].astype(np.int64);used=truth>0;total=truth.sum();unique=used.sum();distinct_prompts=int(description_cost[used].sum());seen.add((ds,sc,seed))
    for model in meta['models']:
     halves=arrays[model+'__'+sc];hits=halves.sum(0);q=hits/m;assert not hits[~elig].any();assert np.all((halves>=0)&(halves<=m//2));assert hits.sum()<=m*meta['operating'][sc]['K']*(meta['operating'][sc]['K']-1)//2;expected=occupancy(q,n);smooth_q=(hits+.5)/(m+1);smooth_unique=occupancy(smooth_q[elig],n).sum();pred_unique=expected[elig].sum();pred_mean=q.sum();zero_missed=int((used&(hits==0)).sum());zero_missed_refs=int(truth[hits==0].sum())
     forecast=dict(dataset=ds,scorer=sc,seed=seed,model=model,K=meta['operating'][sc]['K'],queries=n,mc_queries=m,observed_mean_pairs=float(total/n),predicted_mean_pairs=float(pred_mean),mean_pairs_relative_error=float((pred_mean-total/n)/(total/n)),observed_distinct_pairs=int(unique),predicted_distinct_pairs=float(pred_unique),distinct_pairs_relative_error=float((pred_unique-unique)/unique),predicted_distinct_pairs_jeffreys=float(smooth_unique),observed_comparative_entries=distinct_prompts,predicted_nominal_comparative_entries=float(6*pred_unique),predicted_available_comparative_entries=float((expected*description_cost).sum()),observed_bank_percent=100*distinct_prompts/full_prompts,forecast_unseen_but_observed_pairs=zero_missed,forecast_unseen_pair_fraction=float(zero_missed/unique),forecast_unseen_reference_fraction=float(zero_missed_refs/total))
     forecasts.append(forecast)
     def record(mask,policy,value,weights):
      k=int(mask.sum());both=used&mask;rec=dict(dataset=ds,scorer=sc,seed=seed,model=model,policy=policy,target=value,selected_pairs=k,selected_nominal_prompts=6*k,selected_available_prompts=int(description_cost[mask].sum()),bank_percent_of_full=100*k/E,bank_percent_of_eligible=100*k/eligible_n,prompt_percent_of_full=100*description_cost[mask].sum()/full_prompts,predicted_reference_coverage=float(q[mask].sum()/q.sum()),predicted_unique_coverage=float(expected[mask].sum()/expected.sum()),observed_reference_coverage=float(truth[mask].sum()/total),observed_unique_pair_recall=float(both.sum()/unique),observed_unique_prompt_recall=float(description_cost[both].sum()/distinct_prompts),selected_pair_precision=float(both.sum()/k) if k else 0,uniform_expected_reference_coverage=k/eligible_n,uniform_expected_unique_pair_recall=k/eligible_n)
      rows.append(rec)
     for target in protocol['predicted_pair_reference_mass_targets']:
      record(select(q,elig,target),'reference_mass',target,q);record(select(expected,elig,target),'expected_unique_mass',target,expected)
     ids=np.flatnonzero(elig);order=ids[np.argsort(-q[ids],kind='stable')]
     for frac in protocol['bank_budget_fractions_of_eligible_pairs']:
      mask=np.zeros(E,bool);mask[order[:math.ceil(frac*eligible_n)]]=True;record(mask,'eligible_bank_budget',frac,q)
     h1=select(halves[0]/(m/2),elig,.99);h2=select(halves[1]/(m/2),elig,.99);union=(h1|h2).sum();stability.append(dict(dataset=ds,scorer=sc,seed=seed,model=model,ref99_split_half_jaccard=float((h1&h2).sum()/union) if union else 1,first_half_pairs=int(h1.sum()),second_half_pairs=int(h2.sum())))
 expected_cases={(ds,sc,seed) for ds in DS for sc in SC for seed in range(1,21)};missing=sorted(expected_cases-seen)
 csvwrite(out/'per_seed_forecasts.csv',forecasts);csvwrite(out/'per_seed_bank_coverage.csv',rows);csvwrite(out/'monte_carlo_stability.csv',stability)
 groups={}
 for ds in DS:
  groups[ds]={}
  for sc in SC:
   groups[ds][sc]={}
   for model in protocol['models']:
    f=[r for r in forecasts if (r['dataset'],r['scorer'],r['model'])==(ds,sc,model)];r=[r for r in rows if (r['dataset'],r['scorer'],r['model'])==(ds,sc,model)]
    if not f:continue
    keys=[k for k in f[0] if isinstance(f[0][k],(int,float)) and k not in ['seed','K','queries','mc_queries']];summary={k:stats(x[k] for x in f) for k in keys};summary['absolute_relative_error_mean_pairs']=stats(abs(x['mean_pairs_relative_error']) for x in f);summary['absolute_relative_error_distinct_pairs']=stats(abs(x['distinct_pairs_relative_error']) for x in f);summary['policies']={}
    for policy in ['reference_mass','expected_unique_mass','eligible_bank_budget']:
     summary['policies'][policy]={}
     for target in sorted({x['target'] for x in r if x['policy']==policy}):
      rr=[x for x in r if x['policy']==policy and x['target']==target];kk=[k for k in rr[0] if isinstance(rr[0][k],(float,int)) and k not in ['seed','target']];summary['policies'][policy][str(target)]={k:stats(x[k] for x in rr) for k in kk}
    groups[ds][sc][model]=summary
 result=dict(schema='arbiter-prequery-pair-bank-evaluation-v1',scope=protocol['scope'],complete=not missing,completed_scorer_seed_cases=len(seen),expected_scorer_seed_cases=len(expected_cases),missing=missing,definitions=dict(bank_fraction='Selected unordered pairs / full C(C-1)/2 bank; nominal comparative prompt fraction is identical.',reference_coverage='Fraction of actual active pair comparisons whose pair is in the preselected bank.',unique_recall='Fraction of distinct actually used pairs included in the bank.',forecast='Conditional iid mixture occupancy approximation; real fixed-query evaluation need not satisfy its distributional assumptions.',selection='Forecast probabilities only, no observed counts used to rank or choose bank size.',uniform_baseline='Expected coverage for a uniformly chosen eligible-pair subset of the same size; not a test-fitted ranking.'),source_actual_sha256=sources,protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.json').read_bytes()).hexdigest(),by_dataset=groups)
 (out/'summary.json').write_text(json.dumps(result,indent=1));print('EVALUATED',len(seen),'/',len(expected_cases),'scorer-seed cases;',len(forecasts),'forecasts;',len(rows),'policy rows',flush=True)
 if args.require_complete:assert not missing,missing

if __name__=='__main__':main()
