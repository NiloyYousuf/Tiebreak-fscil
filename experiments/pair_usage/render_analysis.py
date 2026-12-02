#!/usr/bin/env python3
"""Build scientific PGFPlots figures and tables from the reviewed summary."""
import csv,json,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];OUT=BASE/'analysis';S=json.loads((OUT/'summary.json').read_text());DS=['cifar100','cub200','miniimagenet'];SC=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens'];NAMES={'cifar100':'CIFAR-100','cub200':'CUB-200','miniimagenet':'miniImageNet'};SN=['CLIP','SimpleShot','TEEN','FeCAM','RanPAC','Tip-Adapter','BiMC','BiMC-Ens']
assert set(S['datasets'])==set(DS)
head=r'''\documentclass[border=3pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{mathptmx,pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{cifarC}{RGB}{38,104,170}
\definecolor{cubC}{RGB}{209,107,22}
\definecolor{miniC}{RGB}{31,132,94}
\begin{document}
\begin{tikzpicture}
''';tail='\\end{tikzpicture}\n\\end{document}\n';colors=['cifarC','cubC','miniC']
t=[head,r'''\begin{axis}[width=18cm,height=6.6cm,ybar,bar width=5pt,ymin=0,
 enlarge x limits=0.08,xtick={0,...,7},xticklabels={CLIP,SimpleShot,TEEN,FeCAM,RanPAC,Tip-Adapter,BiMC,BiMC-Ens},
 x tick label style={font=\small,rotate=20,anchor=east},ylabel={Active unordered pairs per query},
 legend style={at={(0.5,1.03)},anchor=south,legend columns=3,draw=none},
 grid=major,major grid style={black!9},axis line style={black!55}]
''']
for ds,col in zip(DS,colors):
 pts=[]
 for j,sc in enumerate(SC):
  a=S['datasets'][ds]['scorers'][sc]['pairs'];pts.append('(%d,%.8f) +- (0,%.8f)'%(j,a['mean'],a['hi']-a['mean']))
 t.append('\\addplot+[draw='+col+',fill='+col+'!75,error bars/.cd,y dir=both,y explicit] coordinates {'+' '.join(pts)+'};\n\\addlegendentry{'+NAMES[ds]+'}\n')
t+=['\\end{axis}\n',tail];(OUT/'pair_usage.tex').write_text(''.join(t))
# A log scale separates the sub-one-pair rules from SimpleShot without losing their relative prediction errors.
t=[head,r'''\begin{axis}[width=13cm,height=8cm,xmode=log,ymode=log,xmin=0.35,xmax=9,ymin=0.35,ymax=9,
 xlabel={Observed active pairs (class-balanced, final session)},ylabel={Geometry-model predicted active pairs},
 xtick={0.5,1,2,4,8},ytick={0.5,1,2,4,8},log ticks with fixed point,
 grid=major,major grid style={black!10},legend style={at={(1.02,0.5)},anchor=west,draw=none,font=\small}]
\addplot[black!55,dashed,domain=0.35:9,samples=2,forget plot] {x};
''']
markers={'clip_zeroshot':'o','simpleshot':'square','teen':'triangle'}
for ds,col in zip(DS,colors):
 for sc in ['clip_zeroshot','simpleshot','teen']:
  for model,fill in [('pooled_covariance',col),('isotropic_covariance','white')]:
   r=S['datasets'][ds]['geometry_models'][sc][model];marker={'o':'*','square':'square*','triangle':'triangle*'}[markers[sc]] if model=='pooled_covariance' else markers[sc];t.append('\\addplot[only marks,mark='+marker+',mark size=2.7pt,draw='+col+',mark options={fill='+fill+'},forget plot] coordinates {(%.7f,%.7f)};\n'%(r['observed'],r['predicted']))
for ds,col in zip(DS,colors):t.append('\\addlegendimage{only marks,mark=*,draw='+col+',fill='+col+'}\n\\addlegendentry{'+NAMES[ds]+'}\n')
for sc,label in [('clip_zeroshot','CLIP zero-shot'),('simpleshot','SimpleShot'),('teen','TEEN')]:t.append('\\addlegendimage{only marks,mark='+markers[sc]+',black}\n\\addlegendentry{'+label+'}\n')
t.append('\\addlegendimage{only marks,mark=*,fill=black}\n\\addlegendentry{Pooled covariance}\n\\addlegendimage{only marks,mark=o,fill=white}\n\\addlegendentry{Isotropic covariance}\n\\end{axis}\n');t.append(tail);(OUT/'geometry_prediction.tex').write_text(''.join(t))
# Every displayed observation is generated from the same summary JSON.
lines=[r'\begin{center}\small',r'\begin{tabular}{lrrrr}\toprule',r'Dataset & Pairs/query & Comparative prompts/query & Full generated bank & Stream union pairs\\\midrule']
bankrows=[]
for ds in DS:
 d=S['datasets'][ds];m=d['macro'];lines.append('%s & %.2f & %.2f & %s & %s/%s\\\\'%(NAMES[ds],m['pairs']['mean'],m['comparative_prompts']['mean'],format(d['full_bank_comparative_prompts'],','),format(d['campaign_union_pairs'],','),format(d['eligible_pairs'],',')))
 bankrows.append(dict(dataset=ds,mean_active_pairs=m['pairs']['mean'],pairs_ci95_lo=m['pairs']['lo'],pairs_ci95_hi=m['pairs']['hi'],mean_comparative_prompt_references=m['comparative_prompts']['mean'],mean_class_name_embedding_references=m['class_name_embeddings']['mean'],mean_total_prompt_source_references=m['comparative_prompts']['mean']+m['class_name_embeddings']['mean'],current_dense_projection_dot_products_per_query=d['current_dense_projection_dot_products_per_query'],current_dense_projection_dot_products_final_session=d['current_dense_projection_dot_products_final_session'],full_generated_comparative_bank=d['full_bank_comparative_prompts'],eligible_pairs=d['eligible_pairs'],mean_distinct_pairs_per_scorer_draw=m['unique_pairs']['mean'],mean_distinct_comparative_prompts_per_scorer_draw=m['unique_comparative_prompts']['mean'],union_pairs_all_scorers_and_support_draws=d['campaign_union_pairs'],union_distinct_comparative_prompts=d['campaign_union_comparative_prompts']))
lines += [r'\bottomrule\end{tabular}\end{center}',r'Pairs/query and prompt references average the eight fixed scorers, with empirical query weights across incremental sessions. Stream union counts distinct pairs across all eight scorers and all 20 support draws; its denominator is the eligible new-touching bank. These are different aggregation units. The CUB-200 prompt count respects cached class-name fallbacks.',r'\begin{center}\small\begin{tabular}{lrrr}\toprule Scorer & CIFAR-100 & CUB-200 & miniImageNet\\\midrule']
for sc,name in zip(SC,SN):lines.append(name+' & '+' & '.join('%.3f ($K=%d$)'%(S['datasets'][ds]['scorers'][sc]['pairs']['mean'],S['datasets'][ds]['scorers'][sc]['K']) for ds in DS)+r'\\')
lines += [r'\bottomrule\end{tabular}\end{center}',r'\begin{center}\small\begin{tabular}{llrrrr}\toprule Dataset & Scorer & Observed & Geometry & Uniform & Relative difference\\\midrule']
for ds in DS:
 for sc,label in [('clip_zeroshot','CLIP zero-shot'),('simpleshot','SimpleShot'),('teen','TEEN')]:
  r=S['datasets'][ds]['geometry_models'][sc]['pooled_covariance'];lines.append('%s & %s & %.3f & %.3f & %.3f & %+.1f\\%%\\\\'%(NAMES[ds],label,r['observed'],r['predicted'],r['uniform_shortlist_null'],100*r['relative_bias']))
lines += [r'\bottomrule\end{tabular}\end{center}',r'The last table uses class-balanced final-session counts, training-only means and pooled base covariance, and 256 Gaussian samples per class for each of the 20 support draws. Values are not fit to the observed usage. This approximation has only been examined on these three existing datasets and three scoring rules; it does not establish cross-domain predictive validity.']
evaluation=json.loads((OUT/'geometry_model_comparison.json').read_text())
lines.append('Across the nine scorer--dataset settings, the mean absolute relative difference in predicted mean usage is %.2f\\%% for the geometry model and %.2f\\%% for the uniform-shortlist null; the largest geometry-model difference is %.2f\\%%. Geometry improves the mean-count prediction in %d of the nine settings, so improvement is not universal.'%(100*evaluation['mean_absolute_relative_error_geometry'],100*evaluation['mean_absolute_relative_error_uniform'],100*evaluation['maximum_absolute_relative_error_geometry'],evaluation['contexts_better_than_uniform']))
(OUT/'usage_tables.tex').write_text('\n'.join(lines)+'\n')
with (OUT/'bank_and_query_usage.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(bankrows[0]));w.writeheader();w.writerows(bankrows)
for stem in ['pair_usage','geometry_prediction','pair_usage_derivation']:
 passes=2 if stem=='pair_usage_derivation' else 1
 for _ in range(passes):
  with (OUT/(stem+'_build.log')).open('w') as f:subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',stem+'.tex'],cwd=OUT,stdout=f,stderr=subprocess.STDOUT,check=True)
 if stem!='pair_usage_derivation':subprocess.run(['pdftoppm','-r','180','-png','-singlefile',str(OUT/(stem+'.pdf')),str(OUT/stem)],check=True)
print('Rendered scientific figures, derivation and exact-value tables in',OUT)
