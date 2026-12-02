#!/usr/bin/env python3
"""Resource figures from the frozen, scoped paper/data/usage.json snapshot."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parents[1];FIG=HERE/'figures';U=json.loads((HERE/'data/usage.json').read_text());DS=['cifar100','cub200','miniimagenet'];DN={'cifar100':'CIFAR-100','cub200':'CUB-200','miniimagenet':'miniImageNet'};COL=['baseC','novelC','okC'];MARK=['*','square*','triangle*']
HEAD='\\documentclass[border=2pt]{standalone}\n\\input{figstyle}\n\\begin{document}\n\\begin{tikzpicture}\n';TAIL='\\end{tikzpicture}\n\\end{document}\n'
t=[HEAD,r'''\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.3cm},plos,width=8.2cm,height=5.7cm,
 xmin=0,xmax=20,ymin=0,ymax=100,xtick={1,5,10,15,20},ytick={0,20,40,60,80,100},
 xlabel={Support seeds included},ylabel={Full comparative bank used (\%)}]
''']
for key,title in [('one_scorer_expected_k_seed_subset','(A) One scorer, mean over eight'),('all_scorers_expected_k_seed_subset','(B) All eight scorers combined')]:
 t.append('\\nextgroupplot[title={'+title+'}]\n')
 for ds,color,mark in zip(DS,COL,MARK):
  values=U['coverage'][ds][key];coords=' '.join('(%d,%.8f)'%(k,values[str(k)]['prompt_percent_of_full_bank']) for k in range(1,21));t.append('\\addplot['+color+',mark='+mark+',mark size=1.5pt,line width=1.0pt] coordinates {'+coords+'};\n')
t.append('\\end{groupplot}\n');legend=[]
for ds,color,mark in zip(DS,COL,MARK):legend.append('\\mbox{\\tikz[baseline=-0.6ex]\\draw['+color+',line width=1pt] plot[mark='+mark+',mark size=1.5pt] coordinates {(0,0) (.25,0) (.5,0)}; '+DN[ds]+'}')
t.append('\\node[anchor=north,font=\\footnotesize] at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-1.0cm)$) {'+'\\qquad '.join(legend)+'};\n');t.append(TAIL);(FIG/'S1_Coverage.tex').write_text(''.join(t))
SC=U['summary']['datasets']['cifar100']['scorers'];names={'clip_zeroshot':'CLIP','simpleshot':'SimpleShot','teen':'TEEN','fecam':'FeCAM','ranpac':'RanPAC','tip_adapter':'Tip-Adapter','bimc_sgl':'BiMC','bimc_ens':'BiMC-Ens'}
t=[HEAD,r'''\begin{axis}[plos,width=18cm,height=6.2cm,ybar,bar width=4pt,ymin=0,enlarge x limits=0.08,
 xtick={0,...,7},xticklabels={CLIP,SimpleShot,TEEN,FeCAM,RanPAC,Tip-Adapter,BiMC,BiMC-Ens},
 x tick label style={rotate=20,anchor=east},ylabel={Active unordered pairs per query},
 legend style={at={(0.5,1.03)},anchor=south,legend columns=3}]
''']
for ds,color in zip(DS,COL):
 pts=[]
 for i,sc in enumerate(SC):
  v=U['summary']['datasets'][ds]['scorers'][sc]['pairs'];pts.append('(%d,%.8f) +- (0,%.8f)'%(i,v['mean'],v['hi']-v['mean']))
 t.append('\\addplot+[draw='+color+',fill='+color+'!75,error bars/.cd,y dir=both,y explicit] coordinates {'+' '.join(pts)+'};\n\\addlegendentry{'+DN[ds]+'}\n')
t.extend(['\\end{axis}\n',TAIL]);(FIG/'S1_Usage.tex').write_text(''.join(t))
t=[HEAD,r'''\begin{axis}[plos,width=12.6cm,height=8cm,xmode=log,ymode=log,xmin=0.35,xmax=9,ymin=0.35,ymax=9,
 xlabel={Observed active pairs (class-balanced final session)},ylabel={Predicted active pairs},
 xtick={0.5,1,2,4,8},ytick={0.5,1,2,4,8},log ticks with fixed point,
 legend style={at={(1.02,0.5)},anchor=west,font=\footnotesize}]
\addplot[black!55,dashed,domain=0.35:9,samples=2,forget plot] {x};
'''];markers={'clip_zeroshot':('o','*'),'simpleshot':('square','square*'),'teen':('triangle','triangle*')}
for ds,color in zip(DS,COL):
 for sc in markers:
  for model in ['pooled_covariance','isotropic_covariance']:
   r=U['summary']['datasets'][ds]['geometry_models'][sc][model];pooled=model=='pooled_covariance';mark=markers[sc][int(pooled)];fill=color if pooled else 'white';t.append('\\addplot[only marks,mark='+mark+',mark size=2.7pt,draw='+color+',mark options={fill='+fill+'},forget plot] coordinates {(%.8f,%.8f)};\n'%(r['observed'],r['predicted']))
for ds,color in zip(DS,COL):t.append('\\addlegendimage{only marks,mark=*,draw='+color+',fill='+color+'}\n\\addlegendentry{'+DN[ds]+'}\n')
for sc in markers:t.append('\\addlegendimage{only marks,mark='+markers[sc][0]+',black}\n\\addlegendentry{'+names[sc]+'}\n')
t.append('\\addlegendimage{only marks,mark=*,fill=black}\n\\addlegendentry{Pooled covariance}\n\\addlegendimage{only marks,mark=o,fill=white}\n\\addlegendentry{Isotropic covariance}\n\\end{axis}\n');t.append(TAIL);(FIG/'S1_Geometry.tex').write_text(''.join(t))
print('Wrote S1_Coverage.tex, S1_Usage.tex and S1_Geometry.tex from data/usage.json.')
