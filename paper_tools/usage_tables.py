"""Resource-usage tables and numeric macros, sourced only from data/usage.json."""
import math,statistics as st
DS=['cifar100','cub200','miniimagenet']
DN={'cifar100':'CIFAR-100','cub200':'CUB-200','miniimagenet':'miniImageNet'}
DK={'cifar100':'Cifar','cub200':'Cub','miniimagenet':'Mini'}
SC=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens']
SN={'clip_zeroshot':'CLIP zero-shot','simpleshot':'SimpleShot','teen':'TEEN','fecam':'FeCAM','ranpac':'RanPAC','tip_adapter':'Tip-Adapter','bimc_sgl':'BiMC','bimc_ens':'BiMC-Ens'}
END=r' \\'
def generate(U,gen,m):
 S=U['summary']['datasets'];C=U['coverage'];B=U['sparse'];G=U['geometry_evaluation']
 def write(name,lines):
  lines=[line+END if '\\multicolumn' in line and not line.endswith(END) else line for line in lines]
  (gen/name).write_text('\n'.join(lines)+'\n')
 def count(x):return format(int(x),',')
 def scorer_mean_sd(values):
  values=list(values);assert len(values)==len(SC)
  return f"{st.mean(values):.2f}\\,$\\pm$\\,{st.stdev(values):.2f}"
 for ds in DS:
  tag=DK[ds];s=S[ds];c=C[ds];b=B[ds]['rows'];union=c['all_scorers_all_20_seeds']
  for key,value in {'MeanPairs':s['macro']['pairs']['mean'],'MeanDescriptions':s['macro']['comparative_prompts']['mean'],'MeanNameEntries':s['macro']['class_name_embeddings']['mean'],'SinglePct':c['expected_one_scorer_one_seed']['prompt_percent_of_full_bank']['mean'],'SingleTwentyPct':c['one_scorer_expected_k_seed_subset']['20']['prompt_percent_of_full_bank'],'PortfolioSeedPct':c['all_scorers_expected_one_seed']['prompt_percent_of_full_bank']['mean'],'PoolPct':union['prompt_percent_of_full_bank'],'PoolPairPct':union['pair_percent_of_full_bank'],'SparseSpeed':st.median(x['stage_speedup'] for x in b),'SparseMemory':100*st.median(x['additional_peak_memory_reduction_fraction'] for x in b)}.items():m('Usage'+key+tag,value)
  for key,value in {'Bank':c['full_bank_comparative_prompts'],'BankPairs':c['full_bank_pairs'],'PoolPairs':union['pairs'],'PoolDescriptions':union['comparative_prompts'],'EligiblePairs':c['eligible_pairs']}.items():m('Usage'+key+tag,count(value))
  seed_maps={sc:{r['seed']:r['prompt_percent_of_full_bank'] for r in c['by_scorer'][sc]['per_seed']} for sc in SC}
  assert all(set(v)==set(range(1,21)) for v in seed_maps.values())
  seed_averages=[st.mean(seed_maps[sc][seed] for sc in SC) for seed in range(1,21)]
  scorer_averages=[st.mean(seed_maps[sc].values()) for sc in SC]
  assert math.isclose(st.mean(seed_averages),c['expected_one_scorer_one_seed']['prompt_percent_of_full_bank']['mean'],abs_tol=1e-10)
  assert math.isclose(st.mean(seed_averages),st.mean(scorer_averages),abs_tol=1e-10)
  m('UsageBankSeedSD'+tag,st.stdev(seed_averages));m('UsageBankScorerSD'+tag,st.stdev(scorer_averages))
 m('UsageGeometryError',100*G['mean_absolute_relative_error_geometry']);m('UsageUniformError',100*G['mean_absolute_relative_error_uniform']);m('UsageGeometryMaxError',100*G['maximum_absolute_relative_error_geometry']);m('UsageGeometryImproved',str(G['contexts_better_than_uniform']));m('UsageGeometrySettings',str(len(G['rows'])))
 m('UsageForecastErrorReduction',100*(1-G['mean_absolute_relative_error_geometry']/G['mean_absolute_relative_error_uniform']))
 all_b=[r for ds in DS for r in B[ds]['rows']];m('UsageSparseComparisons',count(sum(r['queries'] for r in all_b)));m('UsageSparseMismatches',str(sum(r['prediction_mismatches'] for r in all_b)))
 value=max(r['max_absolute_corrected_score_difference'] for r in all_b);exp=math.floor(math.log10(value));m('UsageSparseMaxDifference',r'%.2f\times10^{%d}'%(value/10**exp,exp))
 # Main table: full generated bank denominator and unambiguous scorer aggregation.
 lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',r' & Full bank & \multicolumn{2}{c}{One scorer (mean $\pm$ SD, \%)} & \multicolumn{2}{c}{All eight, 20 seeds}',r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',r'Dataset & entries & 1 seed & 20 seeds & Entries used & \% used'+END,r'\midrule']
 for ds in DS:
  c=C[ds];u=c['all_scorers_all_20_seeds'];one=[c['by_scorer'][sc]['expected_single_seed']['prompt_percent_of_full_bank']['mean'] for sc in SC];twenty=[c['by_scorer'][sc]['all_20_seeds']['prompt_percent_of_full_bank'] for sc in SC]
  assert math.isclose(st.mean(twenty),c['one_scorer_expected_k_seed_subset']['20']['prompt_percent_of_full_bank'],abs_tol=1e-10)
  lines.append(' & '.join([DN[ds],count(c['full_bank_comparative_prompts']),scorer_mean_sd(one),scorer_mean_sd(twenty),count(u['comparative_prompts']),f"{u['prompt_percent_of_full_bank']:.2f}"])+END)
 write('tab_prompt_usage.tex',lines+[r'\bottomrule',r'\end{tabular}'])
 lines=[r'\begin{tabular}{lrrr}',r'\toprule',r'Dataset & Additional memory saved (\%) & Stage speedup & Scorer range'+END,r'\midrule']
 for ds in DS:
  rows=B[ds]['rows'];lines.append(' & '.join([DN[ds],f"{100*st.median(x['additional_peak_memory_reduction_fraction'] for x in rows):.2f}",f"{st.median(x['stage_speedup'] for x in rows):.2f}$\\times$",f"{min(x['stage_speedup'] for x in rows):.2f}--{max(x['stage_speedup'] for x in rows):.2f}$\\times$"])+END)
 write('tab_sparse_usage.tex',lines+[r'\bottomrule',r'\end{tabular}'])
 # Supplemental bank identities and per-query accounting, separately labelled.
 lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',r'Dataset & Full pairs & Eligible pairs & Union pairs & Union entries & Pairs/query (mean $\pm$ SD)'+END,r'\midrule']
 for ds in DS:
  c=C[ds];u=c['all_scorers_all_20_seeds'];values=[S[ds]['scorers'][sc]['pairs']['mean'] for sc in SC]
  assert math.isclose(st.mean(values),S[ds]['macro']['pairs']['mean'],abs_tol=1e-10)
  lines.append(' & '.join([DN[ds],count(c['full_bank_pairs']),count(c['eligible_pairs']),count(u['pairs']),count(u['comparative_prompts']),scorer_mean_sd(values)])+END)
 write('tab_usage_pairs.tex',lines+[r'\bottomrule',r'\end{tabular}'])
 lines=[r'\begin{tabular}{llrrrrr}',r'\toprule',r' & & & \multicolumn{2}{c}{One seed: mean [95\% CI]} & \multicolumn{2}{c}{20-seed union}',r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',r'Dataset & Scorer & $K$ & Distinct pairs & Bank used (\%) & Pairs & Bank used (\%)'+END,r'\midrule']
 for ds in DS:
  for index,sc in enumerate(SC):
   x=C[ds]['by_scorer'][sc];one=x['expected_single_seed'];all_=x['all_20_seeds'];pair=one['pairs'];pct=one['prompt_percent_of_full_bank'];lines.append(' & '.join([DN[ds] if index==0 else '',SN[sc],str(S[ds]['scorers'][sc]['K']),f"{pair['mean']:.1f} [{pair['lo']:.1f}, {pair['hi']:.1f}]",f"{pct['mean']:.2f} [{pct['lo']:.2f}, {pct['hi']:.2f}]",count(all_['pairs']),f"{all_['prompt_percent_of_full_bank']:.2f}"])+END)
  if ds!=DS[-1]:lines.append(r'\addlinespace[3pt]')
 write('tab_usage_scorers.tex',lines+[r'\bottomrule',r'\end{tabular}'])
 lines=[r'\begin{tabular}{llrrrrr}',r'\toprule',r'Dataset & Scorer & Observed & Pooled & Isotropic & Uniform & Pooled error (\%)'+END,r'\midrule']
 for ds in DS:
  for index,sc in enumerate(['clip_zeroshot','simpleshot','teen']):
   p=S[ds]['geometry_models'][sc]['pooled_covariance'];iso=S[ds]['geometry_models'][sc]['isotropic_covariance'];lines.append(' & '.join([DN[ds] if index==0 else '',SN[sc],f"{p['observed']:.3f}",f"{p['predicted']:.3f}",f"{iso['predicted']:.3f}",f"{p['uniform_shortlist_null']:.3f}",f"{100*p['relative_bias']:+.2f}"])+END)
  if ds!=DS[-1]:lines.append(r'\addlinespace[3pt]')
 write('tab_geometry_usage.tex',lines+[r'\bottomrule',r'\end{tabular}'])
 lines=[r'\begin{tabular}{llrrrrrrr}',r'\toprule',r' & & & \multicolumn{2}{c}{Stage time (ms)} & & \multicolumn{2}{c}{Additional peak (MiB)} &',r'\cmidrule(lr){4-5}\cmidrule(lr){7-8}',r'Dataset & Scorer & $K$ & Dense & Sparse & Speedup & Dense & Sparse & Disagree'+END,r'\midrule']
 for ds in DS:
  lookup={r['scorer']:r for r in B[ds]['rows']}
  for index,sc in enumerate(SC):
   r=lookup[sc];lines.append(' & '.join([DN[ds] if index==0 else '',SN[sc],str(r['K']),f"{r['dense']['median_ms']:.2f}",f"{r['sparse']['median_ms']:.2f}",f"{r['stage_speedup']:.2f}$\\times$",f"{r['dense']['peak_additional_allocated_MiB']:.1f}",f"{r['sparse']['peak_additional_allocated_MiB']:.1f}",str(r['prediction_mismatches'])])+END)
  if ds!=DS[-1]:lines.append(r'\addlinespace[3pt]')
 write('tab_sparse_usage_full.tex',lines+[r'\bottomrule',r'\end{tabular}'])
