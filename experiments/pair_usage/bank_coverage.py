#!/usr/bin/env python3
"""Distinct bank entries per support seed, scorer and 20-seed union."""
import argparse,hashlib,json,statistics as st,sys,math
from pathlib import Path
import numpy as np
import torch

def interval(v):
 m=st.mean(v);h=2.093*st.stdev(v)/len(v)**.5 if len(v)>1 else 0
 return dict(mean=m,lo=m-h,hi=m+h)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('--code-dir',required=True);ap.add_argument('--input-dir',required=True);args=ap.parse_args();inp=Path(args.input_dir).resolve();sys.path.insert(0,args.code_dir)
 from core import ROOT,SPECS
 d=json.loads((inp/(args.dataset+'.json')).read_text());D=d['classes'];B=d['base_classes'];den_pairs=d['unordered_bank_pairs'];den_prompts=d['generated_comparative_descriptions'];raw=torch.load(ROOT/SPECS[args.dataset]['pair_cache'],map_location='cpu',weights_only=False)['pair_proto'];valid=(raw.norm(dim=-1)>0).numpy();cost=3*(valid.astype(np.int64)+valid.T.astype(np.int64));np.fill_diagonal(cost,0)
 def stat(mask):
  pairs=int(mask.sum());prompts=int(cost[mask].sum());return dict(pairs=pairs,comparative_prompts=prompts,pair_percent_of_full_bank=100*pairs/den_pairs,prompt_percent_of_full_bank=100*prompts/den_prompts)
 def curve(membership):
  values={};S=len(d['seeds'])
  for k in range(1,S+1):
   probability=np.asarray([1-(math.comb(S-m,k)/math.comb(S,k) if S-m>=k else 0) for m in range(S+1)])[membership]
   pairs=float(probability.sum());prompts=float((probability*cost).sum());values[str(k)]=dict(pairs=pairs,comparative_prompts=prompts,pair_percent_of_full_bank=100*pairs/den_pairs,prompt_percent_of_full_bank=100*prompts/den_prompts)
  return values
 counts=np.load(inp/(args.dataset+'_pair_counts.npz'));by_scorer={};by_seed={seed:np.zeros((D,D),dtype=bool) for seed in d['seeds']};all_union=np.zeros((D,D),dtype=bool)
 for sc in d['scorers']:
  rows=[];union=np.zeros((D,D),dtype=bool);membership=np.zeros((D,D),dtype=np.int16)
  for seed in d['seeds']:
   mask=counts['stream_%s_seed%02d'%(sc,seed)]>0;union|=mask;membership+=mask;by_seed[seed]|=mask;record=stat(mask);record['seed']=seed;rows.append(record)
   observed=next(x for x in d['by_seed'] if x['seed']==seed and x['scorer']==sc);assert record['pairs']==observed['unique_active_pairs'] and record['comparative_prompts']==observed['unique_comparative_descriptions']
  by_scorer[sc]=dict(per_seed=rows,expected_single_seed={k:interval([r[k] for r in rows]) for k in ['pairs','comparative_prompts','pair_percent_of_full_bank','prompt_percent_of_full_bank']},all_20_seeds=stat(union),expected_k_seed_subset=curve(membership));all_union|=union
 seed_rows=[dict(seed=seed,**stat(mask)) for seed,mask in by_seed.items()]
 result=dict(schema='arbiter-prompt-bank-coverage-v1',dataset=args.dataset,full_bank_pairs=den_pairs,full_bank_comparative_prompts=den_prompts,eligible_pairs=d['eligible_unordered_pairs'],expected_one_scorer_one_seed={k:interval([st.mean(by_scorer[sc]['per_seed'][seed-1][k] for sc in d['scorers']) for seed in d['seeds']]) for k in ['pairs','comparative_prompts','pair_percent_of_full_bank','prompt_percent_of_full_bank']},all_scorers_expected_one_seed={k:interval([r[k] for r in seed_rows]) for k in ['pairs','comparative_prompts','pair_percent_of_full_bank','prompt_percent_of_full_bank']},all_scorers_by_seed=seed_rows,all_scorers_all_20_seeds=stat(all_union),by_scorer=by_scorer)
 membership=np.zeros((D,D),dtype=np.int16)
 for mask in by_seed.values():membership+=mask
 result['all_scorers_expected_k_seed_subset']=curve(membership)
 result['one_scorer_expected_k_seed_subset']={str(k):{key:st.mean(by_scorer[sc]['expected_k_seed_subset'][str(k)][key] for sc in d['scorers']) for key in ['pairs','comparative_prompts','pair_percent_of_full_bank','prompt_percent_of_full_bank']} for k in range(1,21)}
 result['expected_subset_definition']='Uniform k-element subset of the measured 20 support seeds, without replacement; exact finite-pool expectation, not a forecast for unseen seeds.'
 assert abs(result['all_scorers_expected_k_seed_subset']['1']['comparative_prompts']-result['all_scorers_expected_one_seed']['comparative_prompts']['mean'])<1e-7
 assert result['all_scorers_all_20_seeds']['pairs']==d['campaign_union_pairs'];assert result['all_scorers_all_20_seeds']['comparative_prompts']==d['campaign_union_comparative_descriptions']
 (inp/(args.dataset+'_bank_coverage.json')).write_text(json.dumps(result,indent=1));print(args.dataset,json.dumps(result['all_scorers_all_20_seeds']))
if __name__=='__main__':main()
