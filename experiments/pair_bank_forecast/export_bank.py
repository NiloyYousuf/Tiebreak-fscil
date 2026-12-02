#!/usr/bin/env python3
"""Export a prospective bank using only saved forecast probabilities."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from evaluate_forecasts import HERE,occupancy,select

def export(ds,sc,seed,model,policy,target,dest):
 group='fecam' if sc=='fecam' else 'ranpac' if sc=='ranpac' else 'fast';stem=f'{ds}_{group}_seed{seed:02d}';meta=json.loads((HERE/'collected'/(stem+'.json')).read_text());a=np.load(HERE/'collected'/(stem+'.npz'));q=a[model+'__'+sc].sum(0)/meta['mc_samples_per_model'];n=json.loads((HERE/'PROTOCOL.json').read_text())['nominal_query_horizon'][ds];r=occupancy(q,n);mask=select(q if policy=='reference_mass' else r,a['eligible'],target);ids=np.flatnonzero(mask);ids=ids[np.argsort(-q[ids],kind='stable')];dest.parent.mkdir(parents=True,exist_ok=True)
 names_path=HERE/'collected/class_names.json';names=json.loads(names_path.read_text())[ds] if names_path.exists() else None
 with dest.open('w') as f:
  w=csv.writer(f);w.writerow(['class_i','class_j','class_i_name','class_j_name','predicted_pair_probability_per_query','predicted_probability_used_in_horizon','horizon_queries','nominal_comparative_entries'])
  for e in ids:w.writerow([int(a['edge_i'][e]),int(a['edge_j'][e]),names[int(a['edge_i'][e])] if names else '',names[int(a['edge_j'][e])] if names else '',q[e],r[e],n,6])
 return len(ids)

def main():
 p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('scorer');p.add_argument('--seed',type=int,default=1);p.add_argument('--model',default='pooled_covariance');p.add_argument('--policy',choices=['reference_mass','expected_unique_mass'],default='reference_mass');p.add_argument('--target',type=float,default=.99);p.add_argument('--out',type=Path,required=True);a=p.parse_args();print('EXPORTED',export(a.dataset,a.scorer,a.seed,a.model,a.policy,a.target,a.out),'pairs to',a.out)
if __name__=='__main__':main()
