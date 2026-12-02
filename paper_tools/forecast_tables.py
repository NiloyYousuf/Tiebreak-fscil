"""Paper tables and macros for the training-only pair-bank forecasting experiment."""
import math
from usage_tables import DS,DN,DK,SC,SN,END

def generate(F,gen,m):
 U=F['summary']['by_dataset'];P=F['protocol'];pooled=[U[ds][sc]['pooled_covariance'] for ds in DS for sc in SC]
 def write(name,lines):(gen/name).write_text('\n'.join(lines)+'\n')
 def pm(v,scale=1,digits=2):return f"{scale*v['mean']:.{digits}f}\\,$\\pm$\\,{scale*v['sd']:.{digits}f}"
 m('ForecastCountError',100*F['distinct_count_mare']);m('ForecastCases',str(F['completion']['scorer_seed_cases']));m('ForecastSettings',str(len(pooled)));m('ForecastMC',format(P['mc_per_class'],','));value=F['completion']['maximum_synthetic_probe_score_difference'];exp=math.floor(math.log10(value));m('ForecastScoreDiff',r'%.2f\times10^{%d}'%(value/10**exp,exp))
 for policy,tag in [('reference_mass','Reference'),('expected_unique_mass','Unique')]:
  points=[x['policies'][policy]['0.99'] for x in pooled]
  for key,short,scale in [('bank_percent_of_full','Bank',1),('observed_reference_coverage','References',100),('observed_unique_pair_recall','Recall',100)]:
   m('Forecast'+tag+short+'Min',scale*min(x[key]['mean'] for x in points));m('Forecast'+tag+short+'Max',scale*max(x[key]['mean'] for x in points))
 for ds in DS:
  for key,short in [('bank_percent_of_full','Bank'),('observed_unique_pair_recall','Recall')]:
   x=U[ds]['simpleshot']['pooled_covariance']['policies']['expected_unique_mass']['0.99'][key];scale=1 if key=='bank_percent_of_full' else 100
   m('ForecastSimple'+short+DK[ds],scale*x['mean']);m('ForecastSimple'+short+'SD'+DK[ds],scale*x['sd'])
 lines=[r'\begin{tabular}{lrr}',r'\toprule',r'Dataset & Full pair bank selected (\%) & Required pairs covered (\%)'+END,r'\midrule']
 for ds in DS:
  x=U[ds]['simpleshot']['pooled_covariance']['policies']['expected_unique_mass']['0.99'];lines.append(' & '.join([DN[ds],pm(x['bank_percent_of_full']),pm(x['observed_unique_pair_recall'],100)])+END)
 write('tab_forecast_example.tex',lines+[r'\bottomrule',r'\end{tabular}'])
 for policy,name in [('reference_mass','tab_forecast_references.tex'),('expected_unique_mass','tab_forecast_unique.tex')]:
  lines=[r'\begin{tabular}{llrrr}',r'\toprule',r'Dataset & Scorer & Full bank selected (\%) & References covered (\%) & Distinct pairs covered (\%)'+END,r'\midrule']
  for ds in DS:
   for idx,sc in enumerate(SC):
    x=U[ds][sc]['pooled_covariance']['policies'][policy]['0.99'];lines.append(' & '.join([DN[ds] if idx==0 else '',SN[sc],pm(x['bank_percent_of_full']),pm(x['observed_reference_coverage'],100),pm(x['observed_unique_pair_recall'],100)])+END)
   if ds!=DS[-1]:lines.append(r'\addlinespace[3pt]')
  write(name,lines+[r'\bottomrule',r'\end{tabular}'])
 lines=[r'\begin{tabular}{llrrrr}',r'\toprule',r' & & \multicolumn{2}{c}{Distinct-pair count} & \multicolumn{2}{c}{Absolute relative error (\%)}'+END,r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',r'Dataset & Scorer & Observed & Pooled forecast & Pooled & Isotropic'+END,r'\midrule']
 for ds in DS:
  for idx,sc in enumerate(SC):
   x=U[ds][sc]['pooled_covariance'];y=U[ds][sc]['isotropic_covariance'];lines.append(' & '.join([DN[ds] if idx==0 else '',SN[sc],pm(x['observed_distinct_pairs'],digits=1),pm(x['predicted_distinct_pairs'],digits=1),pm(x['absolute_relative_error_distinct_pairs'],100),pm(y['absolute_relative_error_distinct_pairs'],100)])+END)
  if ds!=DS[-1]:lines.append(r'\addlinespace[3pt]')
 write('tab_forecast_counts.tex',lines+[r'\bottomrule',r'\end{tabular}'])
