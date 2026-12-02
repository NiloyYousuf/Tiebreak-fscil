#!/usr/bin/env python3
"""Scientific figures, tables and an inspectable PDF for the fixed experiment."""
import json,math,statistics as st,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_forecasts import HERE,DS,SC
from export_bank import export
NAMES={'cifar100':'CIFAR-100','cub200':'CUB-200','miniimagenet':'miniImageNet','clip_zeroshot':'CLIP zero-shot','simpleshot':'SimpleShot','teen':'TEEN','fecam':'FeCAM','ranpac':'RanPAC','tip_adapter':'Tip-Adapter','bimc_sgl':'BiMC','bimc_ens':'BiMC-Ens'}

def pm(x,factor=1,digits=2):return f"{factor*x['mean']:.{digits}f} $\\pm$ {factor*x['sd']:.{digits}f}"
def main():
 out=HERE/'analysis';u=json.loads((out/'summary.json').read_text());groups=u['by_dataset'];colors=plt.get_cmap('tab10').colors
 plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 fig,ax=plt.subplots(2,3,figsize=(11,6.2),sharey='row')
 for col,ds in enumerate(DS):
  for idx,sc in enumerate(SC):
   if 'pooled_covariance' not in groups[ds][sc]:continue
   policies=groups[ds][sc]['pooled_covariance']['policies']['eligible_bank_budget'];points=list(policies.values());x=[p['bank_percent_of_full']['mean'] for p in points]
   for row,key in [(0,'observed_reference_coverage'),(1,'observed_unique_pair_recall')]:
    y=[100*p[key]['mean'] for p in points];ax[row,col].plot(x,y,'o-',ms=2.5,lw=1,color=colors[idx],label=NAMES[sc]);ax[row,col].set_ylim(0,102);ax[row,col].grid(alpha=.2)
  ax[0,col].set_title(NAMES[ds]);ax[1,col].set_xlabel('Selected pairs (% of full pair bank)')
  if col==0:ax[0,col].set_ylabel('Observed pair references covered (%)');ax[1,col].set_ylabel('Observed distinct pairs covered (%)')
 handles,labels=ax[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.025));fig.tight_layout(rect=(0,.05,1,1));fig.savefig(out/'bank_coverage_tradeoffs.pdf',bbox_inches='tight');fig.savefig(out/'bank_coverage_tradeoffs.png',dpi=180,bbox_inches='tight');plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(10,3.5),sharex=True,sharey=True)
 for a,ds in zip(axes,DS):
  for idx,sc in enumerate(SC):
   if 'pooled_covariance' not in groups[ds][sc]:continue
   v=groups[ds][sc]['pooled_covariance'];a.scatter(v['observed_distinct_pairs']['mean'],v['predicted_distinct_pairs']['mean'],color=colors[idx],s=36,label=NAMES[sc])
  a.plot([50,18000],[50,18000],ls='--',color='.5',lw=.8);a.set(xscale='log',yscale='log',title=NAMES[ds],xlabel='Observed distinct pairs');a.grid(alpha=.2)
 axes[0].set_ylabel('Forecast distinct pairs');fig.tight_layout();fig.savefig(out/'distinct_pair_count_prediction.pdf',bbox_inches='tight');fig.savefig(out/'distinct_pair_count_prediction.png',dpi=180,bbox_inches='tight');plt.close(fig)
 rows=[];lines=[r'\documentclass[10pt]{article}',r'\usepackage[a4paper,margin=1.8cm]{geometry}',r'\usepackage{booktabs,graphicx,array,amsmath,hyperref,float}',r'\setlength{\parindent}{0pt}',r'\setlength{\parskip}{5pt}',r'\begin{document}',r'\section*{Predicting a scorer-specific pair bank before seeing queries}',r'\textbf{Scope:} '+('Complete' if u['complete'] else 'Partial')+f" experiment: {u['completed_scorer_seed_cases']} of 480 scorer--support-draw cases. Eight fixed scorers, three datasets, 20 five-shot support draws; final incremental session only.",r'\textbf{Forecast inputs.} Labelled base features, new-class supports, native scorer state and its existing base-selected shortlist size. The worker loads a training-only feature export, not test tensors or comparative pair prompts. Each prepared scorer is checked against its frozen implementation on synthetic probes. Two feature models use pooled within-base covariance or an isotropic covariance with the same trace; both generate 1,024 normalized probes per class and include the predictive factor $\sqrt{1+1/n_c}$. The class mixture is uniform.',r'For each eligible unordered pair, $\hat q_e$ is its synthetic shortlist-occurrence frequency. A reference-mass bank selects the highest-probability pairs until their cumulative $\hat q_e$ reaches a declared fraction of the total. This predicts a fraction of repeated comparisons, not a fraction of distinct pairs. For a declared horizon $N$, the occupancy approximation $r_e=1-(1-\hat q_e)^N$ instead predicts whether a pair is used at least once. Its sum forecasts the number of distinct pairs; an expected-unique-mass bank accumulates $r_e$. The approximation assumes independent queries from the model mixture, which need not match the fixed real-query distribution.',r'\textbf{Evaluation.} Saved forecasts are compared locally with previously recorded, real final-session pair counts. Query outcomes never determine a forecast ranking or bank size. Reference coverage weights repeated uses; unique-pair recall counts every required pair once. Bank percentages divide by all $C(C-1)/2$ pairs, including base--base pairs, which are ineligible at inference. Normal prompt cost is six comparative entries per pair; CUB missing cache entries are handled separately in the CSVs. Every $\pm$ below is the sample SD over 20 support draws for one fixed scorer, not SD across scorers.',r'\textbf{Interpretation.} A predicted target is not a guaranteed real-query coverage level. A pair absent from finite Monte Carlo is not proven impossible. The experiment does not test the classification accuracy of dropping missed pairs, end-to-end latency, earlier incremental sessions, or elimination of base-only calibration costs. No classification rule, selected setting or paper accuracy table is changed.']
 for policy,title in [('reference_mass',r'A bank targeting 99\% of predicted pair references'),('expected_unique_mass',r'A bank targeting 99\% of predicted distinct-pair usage')]:
  lines += [r'\clearpage',r'\section*{'+title+'}',r'Columns report the selected bank fraction of the full bank and actual reference coverage / distinct-pair recall. Values are mean $\pm$ SD across support draws. Both targets are defined from synthetic forecasts only.',r'\begin{center}\scriptsize\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{llrrr}\toprule',r'Dataset & Scorer & Full bank used (\%) & References covered (\%) & Distinct pairs covered (\%) \\',r'\midrule']
  for ds in DS:
   for idx,sc in enumerate(SC):
    if 'pooled_covariance' not in groups[ds][sc]:continue
    x=groups[ds][sc]['pooled_covariance']['policies'][policy]['0.99'];lines.append(' & '.join([NAMES[ds] if idx==0 else '',NAMES[sc],pm(x['bank_percent_of_full']),pm(x['observed_reference_coverage'],100),pm(x['observed_unique_pair_recall'],100)])+r' \\')
    row=dict(dataset=ds,scorer=sc,policy=policy)
    for key in ['selected_pairs','bank_percent_of_full','observed_reference_coverage','observed_unique_pair_recall','observed_unique_prompt_recall']:
     for stat in ['mean','sd','lo','hi']:row[key+'_'+stat]=x[key][stat]
    rows.append(row)
   lines.append(r'\addlinespace[3pt]')
  lines += [r'\bottomrule\end{tabular}\end{center}']
 lines += [r'\clearpage',r'\section*{Bank-size and coverage tradeoffs}',r'Each point uses a budget fixed as a fraction of eligible pairs and ranks pairs by training-only pooled-model probability. Lines join seed means; all per-seed values and conditional intervals are released.',r'\par\noindent\includegraphics[width=\linewidth]{bank_coverage_tradeoffs.pdf}\par',r'\section*{Distinct-bank count forecasts}',r'\par\noindent\includegraphics[width=\linewidth]{distinct_pair_count_prediction.pdf}\par',r'Points average 20 support draws. The diagonal indicates equality. Accurate mean active counts do not imply accurate occupancy or pair identities.']
 lines += [r'\clearpage',r'\section*{Error in forecasting distinct-pair counts}',r'Signed relative error is $(\widehat U-U)/U$; absolute relative errors are averaged over support draws. Pooled and isotropic results are reported without selecting the better model after evaluation. Jeffreys-smoothed counts in the CSV are a sensitivity analysis, not a validated repair for missing edges.',r'\begin{center}\scriptsize\begin{tabular}{llrrr}\toprule',r'Dataset & Scorer & Observed pairs & Pooled error (\%) & Isotropic error (\%) \\ \midrule']
 for ds in DS:
  for idx,sc in enumerate(SC):
   if 'pooled_covariance' not in groups[ds][sc]:continue
   x=groups[ds][sc]['pooled_covariance'];y=groups[ds][sc]['isotropic_covariance'];lines.append(' & '.join([NAMES[ds] if idx==0 else '',NAMES[sc],pm(x['observed_distinct_pairs'],digits=1),pm(x['distinct_pairs_relative_error'],100),pm(y['distinct_pairs_relative_error'],100)])+r' \\')
  lines.append(r'\addlinespace[3pt]')
 lines += [r'\bottomrule\end{tabular}\end{center}',r'\textbf{Reproducibility.} Protocol, scorer checks, input hashes, raw Monte Carlo pair counts, per-seed forecasts, all budget curves, split-half diagnostics and seed-1 bank CSVs are in the experiment directory. \texttt{export\_bank.py} reconstructs a prospective bank for any measured scorer, dataset, seed and declared target without opening observed pair counts.',r'\end{document}']
 (out/'pair_bank_forecast_report.tex').write_text('\n'.join(lines)+'\n')
 import csv
 with (out/'target99_summary.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for ds in DS:
  for sc in SC:
   for policy in ['reference_mass','expected_unique_mass']:
    group='fecam' if sc=='fecam' else 'ranpac' if sc=='ranpac' else 'fast'
    if (HERE/'collected'/f'{ds}_{group}_seed01.json').exists():export(ds,sc,1,'pooled_covariance',policy,.99,out/'banks'/f'{ds}_{sc}_seed01_{policy}_99.csv')
 for _ in range(2):subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','pair_bank_forecast_report.tex'],cwd=out,check=True,stdout=subprocess.DEVNULL)
 print('WROTE report, figures, target-99 summaries and prospective seed-1 banks.')
if __name__=='__main__':main()
