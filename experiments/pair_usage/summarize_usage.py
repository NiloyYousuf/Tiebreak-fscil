#!/usr/bin/env python3
"""Summaries and CSV evidence for the frozen primary pair-usage probe."""
import argparse,csv,hashlib,json,math,statistics as st
from pathlib import Path
DS=['cifar100','cub200','miniimagenet'];SC=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens'];T975=2.093

def interval(v):
 m=st.mean(v);h=T975*st.stdev(v)/math.sqrt(len(v)) if len(v)>1 else 0
 return dict(mean=m,lo=m-h,hi=m+h,draws=len(v))
def csvwrite(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--allow-partial',action='store_true');args=ap.parse_args();base=Path(__file__).resolve().parents[1];col=base/'collected';dst=base/'analysis';dst.mkdir(exist_ok=True);result=dict(schema='arbiter-pair-usage-summary-v1',scope='20 frozen five-shot support draws, eight scorers, unchanged selected K; incremental sessions; empirical query-weighted expectation within each scorer; equal scorer weight in dataset summaries',datasets={},inputs={});scorer_rows=[];session_rows=[];geometry_rows=[];model_rows=[]
 for ds in DS:
  path=col/(ds+'.json')
  if not path.exists():
   if args.allow_partial:continue
   raise RuntimeError('Missing result: '+str(path))
  d=json.loads(path.read_text());assert d['seeds']==list(range(1,21)) and d['integrity']['all_20_seeds'] and d['integrity']['manifest_checked'];result['inputs'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest();result['inputs'][ds+'_pair_counts.npz']=hashlib.sha256((col/(ds+'_pair_counts.npz')).read_bytes()).hexdigest()
  # Verify unchanged scorer predictions against the already collected primary campaign.
  ref=base.parent/'provider-transfer-20261121/collected/v6/primary_raw'/(ds+'.json');raw=json.loads(ref.read_text());max_anchor_difference=0.
  for row in d['session_rows']:
   expected=raw['arms']['anchor_'+row['scorer']]['per_seed'][row['seed']-1]['sessions'][row['session']];diff=abs(row['anchor_accuracy']-expected);max_anchor_difference=max(max_anchor_difference,diff);assert diff<5e-5,(ds,row['scorer'],row['seed'],row['session'],diff)
  sc_out={}
  for sc in SC:
   rows=sorted([r for r in d['by_seed'] if r['scorer']==sc],key=lambda r:r['seed']);assert len(rows)==20;K=rows[0]['K'];assert all(r['K']==K for r in rows)
   cell=dict(K=K,eta=rows[0]['eta'],pairs=interval([r['mean_active_pairs'] for r in rows]),comparative_prompts=interval([r['mean_comparative_descriptions'] for r in rows]),class_name_embeddings=interval([r['class_name_embedding_references']/r['queries'] for r in rows]),unique_pairs_per_draw=interval([r['unique_active_pairs'] for r in rows]),unique_comparative_prompts_per_draw=interval([r['unique_comparative_descriptions'] for r in rows]),zero_active_fraction=interval([r['zero_active_fraction'] for r in rows]),final_pairs=interval([r['final']['mean_active_pairs'] for r in rows]),mean_pairs_session_balanced=st.mean(r['mean_pairs_session_balanced'] for r in rows),mean_pairs_including_session_zero=st.mean(r['mean_pairs_all_evaluation_queries'] for r in rows),queries_per_support_draw=rows[0]['queries'])
   per_sessions=[r for r in d['session_rows'] if r['scorer']==sc];null=sum(r['queries']*r['uniform_shortlist_null'] for r in per_sessions)/sum(r['queries'] for r in per_sessions);cell['uniform_shortlist_null_pairs']=null;sc_out[sc]=cell
   geom=[r for r in d['geometry'] if r['scorer']==sc];cell['geometry_spearman']=interval([r['spearman_all'] for r in geom]);cell['knn5_usage_mass']=interval([r['knn_coverage']['5']['reference_mass_fraction'] for r in geom]);cell['geometry_spearman_base_new']=interval([r['spearman_base_new'] for r in geom]);cell['geometry_spearman_new_new']=interval([r['spearman_new_new'] for r in geom])
   scorer_rows.append(dict(dataset=ds,scorer=sc,K=K,mean_pairs=cell['pairs']['mean'],pair_ci95_lo=cell['pairs']['lo'],pair_ci95_hi=cell['pairs']['hi'],mean_comparative_prompt_references=cell['comparative_prompts']['mean'],mean_class_name_embedding_references=cell['class_name_embeddings']['mean'],mean_total_prompt_source_references=cell['comparative_prompts']['mean']+cell['class_name_embeddings']['mean'],mean_distinct_pairs_per_support_draw=cell['unique_pairs_per_draw']['mean'],mean_distinct_prompts_per_support_draw=cell['unique_comparative_prompts_per_draw']['mean'],eligible_pairs=d['eligible_unordered_pairs'],zero_pair_query_fraction=cell['zero_active_fraction']['mean'],final_session_mean_pairs=cell['final_pairs']['mean'],uniform_shortlist_null_pairs=null,visual_geometry_spearman=cell['geometry_spearman']['mean']))
  # Same support draw is shared by all scorers. Average within seed first;
  # uncertainty has 20 units, not 160 supposedly independent experiments.
  macro={}
  for name,key,fn in [('pairs','mean_active_pairs',None),('comparative_prompts','mean_comparative_descriptions',None),('unique_pairs','unique_active_pairs',None),('unique_comparative_prompts','unique_comparative_descriptions',None),('final_pairs',None,lambda r:r['final']['mean_active_pairs']),('class_name_embeddings',None,lambda r:r['class_name_embedding_references']/r['queries'])]:
   vals=[st.mean(fn(r) if fn else r[key] for r in d['by_seed'] if r['seed']==seed) for seed in d['seeds']];macro[name]=interval(vals)
  out=dict(classes=d['classes'],base_classes=d['base_classes'],novel_classes=d['novel_classes'],full_bank_pairs=d['unordered_bank_pairs'],full_bank_comparative_prompts=d['generated_comparative_descriptions'],eligible_pairs=d['eligible_unordered_pairs'],eligible_comparative_prompts_nominal=d['eligible_comparative_descriptions_nominal'],base_base_prompts_excluded_from_incremental_inference=d['generated_comparative_descriptions']-d['eligible_comparative_descriptions_nominal'],missing_encoded_directed_pairs=d['missing_encoded_directed_pairs'],campaign_union_pairs=d['campaign_union_pairs'],campaign_union_comparative_prompts=d['campaign_union_comparative_descriptions'],campaign_union_fraction_of_eligible_pairs=d['campaign_union_pairs']/d['eligible_unordered_pairs'],scorers=sc_out,macro=macro,max_primary_anchor_accuracy_difference_pp=max_anchor_difference,runtime_seconds=d['runtime_seconds'])
  dense_rows=[r for r in d['session_rows'] if r['scorer']=='clip_zeroshot']
  out['current_dense_projection_dot_products_per_query']=sum(2*r['classes']**2*r['queries'] for r in dense_rows)/sum(r['queries'] for r in dense_rows)
  out['current_dense_projection_dot_products_final_session']=2*d['classes']**2
  out['geometry_models']={}
  for sc in ['clip_zeroshot','simpleshot','teen']:
   out['geometry_models'][sc]={}
   for model in ['pooled_covariance','isotropic_covariance']:
    rows=[r for r in d['geometry_models'] if r['scorer']==sc and r['model']==model];observed=st.mean(r['observed_class_balanced_pairs'] for r in rows);predicted=st.mean(r['predicted_class_balanced_pairs'] for r in rows);record=dict(observed=observed,predicted=predicted,bias=predicted-observed,relative_bias=(predicted-observed)/observed,classwise_mae=st.mean(r['classwise_mean_absolute_error'] for r in rows),mc_standard_error=math.sqrt(sum(r['monte_carlo_standard_error']**2 for r in rows))/len(rows));out['geometry_models'][sc][model]=record;model_rows.append(dict(dataset=ds,scorer=sc,model=model,**record))
  for sc,models in out['geometry_models'].items():
   K=out['scorers'][sc]['K'];C=out['classes'];B=out['base_classes'];null=K*(K-1)/2*(1-B*(B-1)/(C*(C-1)))
   for rec in models.values():rec['uniform_shortlist_null']=null;rec['uniform_relative_bias']=(null-rec['observed'])/rec['observed']
  result['datasets'][ds]=out
  for r in d['session_rows']:
   session_rows.append({k:v for k,v in r.items() if isinstance(v,(str,int,float))})
  for g in d['geometry']:
   for k,rec in g['knn_coverage'].items():geometry_rows.append(dict(dataset=ds,scorer=g['scorer'],seed=g['seed'],knn=int(k),eligible_bank_pairs=d['eligible_unordered_pairs'],**rec))
 (dst/'summary.json').write_text(json.dumps(result,indent=1));csvwrite(dst/'pairs_and_prompts_by_scorer.csv',scorer_rows);csvwrite(dst/'pairs_and_prompts_by_session.csv',session_rows);csvwrite(dst/'geometry_models.csv',model_rows);csvwrite(dst/'geometry_neighbourhood_coverage.csv',geometry_rows)
 comparisons=[]
 for ds,d in result['datasets'].items():
  for sc,models in d['geometry_models'].items():
   r=models['pooled_covariance'];comparisons.append(dict(dataset=ds,scorer=sc,observed=r['observed'],geometry=r['predicted'],uniform=r['uniform_shortlist_null'],geometry_abs_relative_error=abs(r['relative_bias']),uniform_abs_relative_error=abs(r['uniform_relative_bias'])))
 evaluation=dict(scope='Scorer-dataset mean counts, class-balanced final session; 20 support draws each. These errors concern expected counts, not per-query predictions.',rows=comparisons,mean_absolute_relative_error_geometry=st.mean(r['geometry_abs_relative_error'] for r in comparisons),mean_absolute_relative_error_uniform=st.mean(r['uniform_abs_relative_error'] for r in comparisons),maximum_absolute_relative_error_geometry=max(r['geometry_abs_relative_error'] for r in comparisons),contexts_better_than_uniform=sum(r['geometry_abs_relative_error']<r['uniform_abs_relative_error'] for r in comparisons))
 (dst/'geometry_model_comparison.json').write_text(json.dumps(evaluation,indent=1))
 for ds,d in result['datasets'].items():print(ds,'mean pairs',round(d['macro']['pairs']['mean'],4),'mean comparative prompts',round(d['macro']['comparative_prompts']['mean'],4),'union',d['campaign_union_pairs'],'/',d['eligible_pairs'])
 print('Wrote',dst)
if __name__=='__main__':main()
