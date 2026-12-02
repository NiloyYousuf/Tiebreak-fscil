#!/usr/bin/env python3
"""Build every manuscript study for the current predictive-vote rule.

The primary study reuses the identical existing equal-vote predictions and
base-only selections. Secondary results must come from the v6 refresh; the
previous formula's results are never substituted for missing current cells.
"""
from __future__ import annotations
import hashlib,json,statistics as st
from math import comb
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
COL=HERE.parent/'experiments/provider-transfer-20261121/collected'
REVISION='arbiter-predictive-pairwise-v1'
DS=['cifar100','cub200','miniimagenet']
SC8=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens']
ARMS=['gemini-reencode','qwen3-8b','ministral-8b','qwen3-30b-a3b','mistral-small-24b']
CONTROLS=['final_comparative_only','class_name_only','final_mismatched_comparative','scalar_offset']
MODES=['drop_one','duplicate_one','cross_class_one','base_mismatch_one','antipodal_outlier_one']
SETTINGS=['k002','k005','k010','k015','k020','k030','k040','kall','e000','e025','e050','e075','e100','e125','e150','e200']
inputs={}
def load(p):
 inputs[str(p.relative_to(HERE.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return json.loads(p.read_text())
def interval(xs):
 m=st.mean(xs);h=2.093*st.stdev(xs)/len(xs)**.5
 return dict(mean=m,lo=m-h,hi=m+h,wins=sum(x>1e-12 for x in xs),losses=sum(x< -1e-12 for x in xs))
def sign_p(xs):
 w=sum(x>0 for x in xs);l=sum(x<0 for x in xs);n=w+l
 return min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n) if n else 1.
def cell(r):return {k:r['paired']['avg'][k] for k in ['mean','lo','hi','wins','losses']}
records={};rejected=[]
for p in sorted((COL/'v6').glob('summary_*.json')):
 summary=load(p);rejected+=summary.get('selector_rejected',[])
 for rel,r in summary['files'].items():
  if r.get('completed_seeds')!=list(range(1,21)) or r.get('all_pass') is not True:continue
  assert all(x['n_seeds']==20 and len(x['avg_values'])==20 for x in r['scorers'].values())
  if rel in records:
   for sc,x in r['scorers'].items():
    if sc in records[rel]['scorers']:assert x['avg_values']==records[rel]['scorers'][sc]['avg_values'],(rel,sc)
    records[rel]['scorers'][sc]=x
  else:records[rel]=r
source=load(COL/'v6/primary_summary.json')['files'];primary={ds:{} for ds in DS}
for ds in DS:
 r=source[ds];assert r['completed_seeds']==list(range(1,21)) and r['all_pass'] is True
 for sc in SC8:
  x=r['scorers'][sc]
  def metrics(key,sessions):
   out=dict(x[key]);out['acc']=x[sessions];out['hm_inc']=out['harm_avg'];return out
  primary[ds][sc]=dict(scorer=metrics('scorer','scorer_sessions'),ours=metrics('method','method_sessions'),paired=x['paired'],avg_values=x['avg_values'],operating=dict(K=x['K'],eta=x['eta']),behavior=x['behavior'])
cells=[(ds,sc) for ds in DS for sc in SC8];pvals={c:sign_p(primary[c[0]][c[1]]['avg_values']) for c in cells};run=0.
for rank,c in enumerate(sorted(cells,key=pvals.get)):
 run=max(run,min(1.,(len(cells)-rank)*pvals[c]));primary[c[0]][c[1]].update(sign_p=pvals[c],holm_p=run)
shots={ds:{sc:{'5':{k:primary[ds][sc]['paired']['avg'][k] for k in ['mean','lo','hi','wins','losses']}} for sc in SC8} for ds in DS}
backbones={b:{} for b in ['ResNet-101','ViT-B/32','ViT-B/16','ViT-L/14']}
orders={ds:{sc:{} for sc in SC8} for ds in DS}
corruption={mode:{ds:{} for ds in DS} for mode in MODES}
sensitivity={ds:{sc:{} for sc in SC8} for ds in DS}
providers={arm:{ds:{} for ds in DS} for arm in ARMS}
ablations={v:{ds:{} for ds in DS} for v in CONTROLS}
for ds in DS:
 for sc in SC8:
  p=primary[ds][sc];sensitivity[ds][sc]['e000']=dict(mean=0.,lo=0.,hi=0.,wins=0,losses=0)
  sensitivity[ds][sc]['e100']=p['paired']['avg'];sensitivity[ds][sc]['k%03d'%p['operating']['K']]=p['paired']['avg']
  for k in [1,3,10,15,20]:
   r=records.get(f'v6/shots/k{k}/results/{ds}.json')
   if r and sc in r['scorers']:shots[ds][sc][str(k)]=cell(r['scorers'][sc])
  for setting in SETTINGS:
   r=records.get(f'v6/sensitivity/results/{setting}/{ds}.json')
   if r and sc in r['scorers']:sensitivity[ds][sc][setting]=cell(r['scorers'][sc])
  for o in range(11):
   r=records.get(f'v6/orders/results/{ds}_order{o:02d}.json')
   if r and sc in r['scorers']:orders[ds][sc][str(o)]=cell(r['scorers'][sc])
  for mode in MODES:
   r=records.get(f'v6/corruption/{mode}/{ds}.json')
   if r and sc in r['scorers']:
    x=r['scorers'][sc];corruption[mode][ds][sc]=dict(gain=cell(x),scorer_drop=p['scorer']['avg']-x['scorer']['avg'],ours_drop=p['ours']['avg']-x['method']['avg'])
  for arm in ARMS:
   r=records.get(f'v6/providers/{arm}/results/{ds}.json')
   if r and sc in r['scorers']:providers[arm][ds][sc]=cell(r['scorers'][sc])
  for v in CONTROLS:
   rel=f'v6/bias/results/{ds}.json' if v=='scalar_offset' else f'v6/ablations/{v}/results/{ds}.json'
   r=records.get(rel)
   if r and sc in r['scorers']:
    x=r['scorers'][sc];ablations[v][ds][sc]=dict(control_gain=cell(x),full_minus_control=interval([f-c for f,c in zip(p['avg_values'],x['avg_values'])]))
for b,tag in [('ResNet-101','rn101'),('ViT-B/32','vitb32'),('ViT-B/16','vitb16'),('ViT-L/14','vitl14')]:
 for sc in SC8:
  if tag=='vitb16':backbones[b][sc]=primary['miniimagenet'][sc]['paired']['avg'];continue
  r=records.get(f'v6/backbones/{tag}/results/miniimagenet.json')
  if r and sc in r['scorers']:backbones[b][sc]=cell(r['scorers'][sc])
companions={ds:{} for ds in DS}
for ds in DS:
 for sc in ['ula_ncm','hycal','fdr']:
  r=records.get(f'v6/companions/{sc}/results/{ds}.json')
  if r and sc in r['scorers']:companions[ds][sc]=r['scorers'][sc]
tasks=load(COL/'v6/TASKS.json')
refresh_status=dict(complete_files=len(records),planned_files=len(tasks),complete=all('v6/'+t['result'] in records for t in tasks))
out=dict(schema='plos-eight-scorers-v2',method_revision=REVISION,scorers=SC8,inputs=inputs,primary=primary,shots=shots,backbones=backbones,orders=orders,corruption=corruption,sensitivity=sensitivity,providers=providers,ablations=ablations,companions=companions,refresh_status=refresh_status,selector_rejected=sorted(set(rejected)),holm_family='24 scorer--dataset Avg sign tests')
(HERE/'data/eight.json').write_text(json.dumps(out,indent=1))
print('Current predictive-vote rule: 24 primary cells;',len(records),'completed secondary result files.')
