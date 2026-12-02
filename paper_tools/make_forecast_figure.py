#!/usr/bin/env python3
"""Scorer-specific pre-query bank tradeoffs from paper/data/forecast.json."""
import json
from pathlib import Path
from usage_tables import DS,DN,SC,SN
HERE=Path(__file__).resolve().parents[1];F=json.loads((HERE/'data/forecast.json').read_text());U=F['summary']['by_dataset']
COL=['sZS','sSS','sTEEN','sFC','sRP','sTIP','sSGL','sENS'];MARK=['o','square*','triangle*','diamond*','star','x','pentagon','*']
head='\\documentclass[border=2pt]{standalone}\n\\input{figstyle}\n\\begin{document}\n\\begin{tikzpicture}\n'
t=[head,r'''\begin{groupplot}[group style={group size=3 by 2,horizontal sep=0.7cm,vertical sep=1.25cm},plos,
 width=5.45cm,height=4.7cm,xmin=0,ymin=0,ymax=102,xtick={0,20,40,60},ytick={0,20,40,60,80,100}]
''']
for row,key in enumerate(['observed_reference_coverage','observed_unique_pair_recall']):
 for col,ds in enumerate(DS):
  opts=['xmax='+('78' if ds=='cub200' else '68'),'title={('+chr(ord('A')+3*row+col)+') '+DN[ds]+'}']
  if row==1:opts.append(r'xlabel={Full pair bank selected (\%)}')
  if col==0:opts.append(r'ylabel={'+('Pair references covered' if row==0 else 'Distinct pairs covered')+r' (\%)}')
  t.append('\\nextgroupplot['+','.join(opts)+']\n')
  dims=F['class_counts'][ds];C=dims['classes'];B=dims['base_classes'];eligible_percent=100*(1-B*(B-1)/(C*(C-1)))
  t.append('\\addplot[black!45,dashed,line width=.7pt] coordinates {(0,0) (%.8f,100)};\n'%eligible_percent)
  for sc,color,mark in zip(SC,COL,MARK):
   points=U[ds][sc]['pooled_covariance']['policies']['eligible_bank_budget'];coords=' '.join('(%.8f,%.8f)'%(point['bank_percent_of_full']['mean'],100*point[key]['mean']) for point in points.values())
   t.append('\\addplot[draw='+color+',mark='+mark+',mark size=1.3pt,line width=.9pt] coordinates {'+coords+'};\n')
t.append('\\end{groupplot}\n')
for row in range(2):
 legend=[]
 for idx in range(row*4,row*4+4):
  legend.append('\\mbox{\\tikz[baseline=-0.6ex]\\draw['+COL[idx]+',line width=1pt] plot[mark='+MARK[idx]+',mark size=1.5pt] coordinates {(0,0) (.25,0) (.5,0)}; '+SN[SC[idx]]+'}')
 t.append('\\node[anchor=north,font=\\footnotesize] at ($(group c2r2.south)+(0,-'+str(1.2+.4*row)+'cm)$) {'+'\\qquad '.join(legend)+'};\n')
t.append('\\end{tikzpicture}\n\\end{document}\n');(HERE/'figures/S1_Forecast.tex').write_text(''.join(t));print('Wrote S1_Forecast.tex from the frozen training-only forecast snapshot.')
