#!/usr/bin/env python3
"""Count actual active pairs of the unchanged, frozen eight-scorer rule.

No settings or predictions are changed. Uses the exact primary support
manifests and base-only K values. Query labels stratify descriptive summaries
only. Pair references, unique pairs, cached descriptions and dense projections
are separate accounting units. Geometry predictions use training features only.
"""
import argparse,hashlib,json,math,random,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
SC=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('--code-dir',required=True);ap.add_argument('--operating-dir',required=True);ap.add_argument('--support-map-dir',required=True);ap.add_argument('--out-dir',required=True);ap.add_argument('--seeds',default='1-20');ap.add_argument('--mc-per-class',type=int,default=256);args=ap.parse_args()
 started=time.time();outdir=Path(args.out_dir).resolve();outdir.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(Path(args.code_dir).resolve()))
 import run_exact_multiscore as R
 from core import DEV,ROOT,SPECS,Bundle,frozen
 from multiscore_anchors import target_anchor_scores,target_shared_lda_metric,target_unit_prototypes,teen_prototypes_masked
 from final_tiebreak import REPAIRED,METHOD_REVISION
 ds=args.dataset;lo,hi=map(int,args.seeds.split('-'));seeds=list(range(lo,hi+1));op,artifacts,_=R.load_operating(Path(args.operating_dir),ds,anchor_names=tuple(SC),variant=REPAIRED)
 spec=SPECS[ds];cfg=frozen.ref.setup_cfg(str(ROOT/spec['data_cfg']),str(ROOT/'configs/trainers/bimc.yaml'));cfg.defrost();cfg.SEED=seeds[0];cfg.DATASET.NUM_INC_SHOT=5;cfg.TRAINER.BiMC.USING_ENSEMBLE=True;cfg.DEVICE.GPU_ID='0';cfg.freeze()
 bundle=Bundle(ds,need_maps=False,fill_missing_pair=True);cache=torch.load(ROOT/('bimc_cache_%s.pt'%ds),map_location='cpu',weights_only=False);D=bundle.ncls;B=bundle.nb;dim=bundle.d
 raw_pair=torch.load(ROOT/spec['pair_cache'],map_location='cpu',weights_only=False)['pair_proto'];valid=(raw_pair.norm(dim=-1)>0).to(DEV);description_cost=3*(valid.long()+valid.T.long());description_cost.fill_diagonal_(0)
 feats,_=frozen.ref.build_feature_maps(bundle.tr_y.detach().cpu().numpy(),bundle.train_f,DEV);lda,_=target_shared_lda_metric(feats,B)
 # Training-only pooled residual covariance: predictive query geometry, not a fitted usage curve.
 scatter=torch.zeros((dim,dim),device=DEV);df=0
 for c in range(B):
  x=feats[c];z=x-x.mean(0);scatter+=z.T@z;df+=x.shape[0]-1
 covariance=scatter/max(df,1);eig,vec=torch.linalg.eigh(.5*(covariance+covariance.T));root=vec*eig.clamp_min(0).sqrt()[None,:];sigma2=float(torch.trace(covariance)/dim)
 by_seed=[];session_rows=[];geometry=[];class_models=[];all_counts={sc:np.zeros((D,D),dtype=np.int64) for sc in SC};npz={};expected_queries=None
 eligible_np=(np.arange(D)[:,None]>=B)|(np.arange(D)[None,:]>=B);upper_np=np.triu(np.ones((D,D),dtype=bool),1)&eligible_np
 cost_np=description_cost.cpu().numpy()
 def summary(matrix,nquery,hist,K):
  total=int(matrix.sum());desc=int((matrix*description_cost).sum());nonzero=matrix>0;uniq=int(nonzero.sum());p=torch.tensor([K*(K-1)//2-b*(b-1)//2 for b in range(K+1)],device=DEV,dtype=torch.float64);h=hist.double();mean=float((h*p).sum()/max(nquery,1));assert abs(mean-total/max(nquery,1))<1e-9
  mu_b=float((h*torch.arange(K+1,device=DEV,dtype=torch.float64)).sum()/max(nquery,1));var_b=float((h*(torch.arange(K+1,device=DEV,dtype=torch.float64)-mu_b)**2).sum()/max(nquery,1));identity=K*(K-1)/2-(var_b+mu_b**2-mu_b)/2;assert abs(identity-mean)<1e-7
  return dict(queries=nquery,active_pair_references=total,mean_active_pairs=mean,sd_active_pairs=float(((h*(p-mean)**2).sum()/max(nquery,1)).sqrt()),comparative_description_references=desc,mean_comparative_descriptions=desc/max(nquery,1),nominal_mean_comparative_descriptions=6*mean,unique_active_pairs=uniq,unique_comparative_descriptions=int((nonzero.long()*description_cost).sum()),zero_active_fraction=float(hist[K])/max(nquery,1),class_name_embedding_references=K*(nquery-int(hist[K])),mean_base_in_shortlist=mu_b,variance_base_in_shortlist=var_b,base_shortlist_histogram=hist.cpu().tolist())
 def pairs_from_shortlist(sl,nclasses):
  K=sl.shape[1];b=(sl<B).sum(1);hist=torch.bincount(b,minlength=K+1);ij=torch.triu_indices(K,K,offset=1,device=DEV);a=sl[:,ij[0]];z=sl[:,ij[1]];mask=(a>=B)|(z>=B);key=torch.minimum(a,z)*D+torch.maximum(a,z);counts=torch.bincount(key[mask],minlength=D*D).reshape(D,D)
  return counts,hist,b
 for seed in seeds:
  cfg.defrost();cfg.SEED=int(seed);cfg.freeze();frozen.ref.set_seed(int(seed));random.seed(int(seed));dm=frozen.ref.DatasetManager(cfg);support=frozen.ref.build_seed_support_state(dm,bundle.train_f);R.validate_support_manifest(Path(args.support_map_dir),ds,5,seed,bundle,support)
  matrices={sc:torch.zeros((D,D),device=DEV,dtype=torch.long) for sc in SC};histograms={sc:torch.zeros(op[sc].K+1,device=DEV,dtype=torch.long) for sc in SC};nq=0;seed_session={sc:[] for sc in SC};final_matrices={};final_class_actual={}
  for task in range(1,dm.num_tasks):
   query,labels,ens=frozen.ref.build_ensemble_scores(cache,dm,bundle.test_f,bundle.test_y,feats,support,task,cfg);C=ens.shape[1];n=int(labels.numel());nq+=n;final=task==dm.num_tasks-1;class_q=torch.bincount(labels,minlength=C)
   for sc in SC:
    scores=target_anchor_scores(sc,bundle,cache,query,feats,support,C,B,ens,lda);K=min(op[sc].K,C);assert K==op[sc].K
    sl=torch.sort(scores,dim=1,descending=True,stable=True).indices[:,:K];matrix,hist,b=pairs_from_shortlist(sl,C);matrices[sc]+=matrix;histograms[sc]+=hist;rec=summary(matrix,n,hist,K);rec.update(anchor_accuracy=100*float((scores.argmax(1)==labels).double().mean()),seed=seed,session=task,classes=C,base_classes=B,novel_classes=C-B,K=K,uniform_shortlist_null=K*(K-1)/2*(1-B*(B-1)/(C*(C-1))))
    for label,mask in [('base_query',labels<B),('novel_query',labels>=B)]:
     hh=torch.bincount(b[mask],minlength=K+1);pp=K*(K-1)/2-b[mask].double()*(b[mask].double()-1)/2;rec[label]={'queries':int(mask.sum()),'mean_active_pairs':float(pp.mean()) if pp.numel() else None}
    session_rows.append(dict(dataset=ds,scorer=sc,**rec));seed_session[sc].append(rec)
    if final:
     final_matrices[sc]=matrix;per_query=K*(K-1)/2-b.double()*(b.double()-1)/2;class_pairs=torch.zeros(C,device=DEV,dtype=torch.float64).scatter_add_(0,labels,per_query);final_class_actual[sc]=(class_pairs/class_q.clamp_min(1)).cpu().tolist();npz['final_%s_seed%02d'%(sc,seed)]=matrix.cpu().numpy()
   if final:
    # Pair-usage versus class geometry. The active-pair distribution is descriptive, with no method feedback.
    class_features=[feats[c] if c<B else support['support_by_class'][c] for c in range(D)];means=torch.stack([x.mean(0) for x in class_features]);proto=F.normalize(means,dim=-1);cos=(proto@proto.T).clamp(-1,1);dist=1-cos
    for sc in SC:
     mm=final_matrices[sc];freq=mm.cpu().numpy();distance=dist.cpu().numpy();row={'seed':seed,'scorer':sc,'pearson_geometry_definition':'cosine similarity of support/base mean visual features','spearman_all':float(spearmanr(-distance[upper_np],freq[upper_np])[0]),'knn_coverage':{}}
     for kind,mask in [('base_new',upper_np&((np.arange(D)[:,None]<B)^(np.arange(D)[None,:]<B))),('new_new',upper_np&(np.arange(D)[:,None]>=B)&(np.arange(D)[None,:]>=B))]:
      row['spearman_'+kind]=float(spearmanr(-distance[mask],freq[mask])[0])
     dd=dist.clone();dd.fill_diagonal_(float('inf'));order=torch.sort(dd,dim=1,stable=True).indices
     for k in [1,2,5,10,20,40]:
      graph=torch.zeros((D,D),device=DEV,dtype=torch.bool).scatter_(1,order[:,:min(k,D-1)],True);graph=graph|graph.T;graph=torch.triu(graph&torch.as_tensor(eligible_np,device=DEV),1);mass=int(mm[graph].sum());row['knn_coverage'][str(k)]={'eligible_pairs':int(graph.sum()),'description_budget_nominal':6*int(graph.sum()),'reference_mass_fraction':mass/max(int(mm.sum()),1),'active_unique_pair_recall':int(((mm>0)&graph).sum())/max(int((mm>0).sum()),1)}
     counts=freq[upper_np];counts=np.sort(counts[counts>0])[::-1];cum=np.cumsum(counts);row['frequency_budget']={str(target):int(np.searchsorted(cum,target*cum[-1])+1) if len(cum) else 0 for target in [.9,.95,.99,1.]};geometry.append(row)
    # Gaussian embedding model uses only stored labelled features and base scatter. Compare to class-balanced observed usage.
    g=torch.Generator(device=DEV).manual_seed(91200+seed);M=args.mc_per_class;owner=torch.arange(D,device=DEV).repeat_interleave(M);eps=torch.randn((D*M,dim),generator=g,device=DEV);sizes=torch.tensor([x.shape[0] for x in class_features],device=DEV);scale=torch.sqrt(1+1/sizes[owner].float())[:,None]
    models={'pooled_covariance':means[owner]+scale*(eps@root.T),'isotropic_covariance':means[owner]+scale*math.sqrt(sigma2)*eps}
    base_mean=torch.cat(class_features[:B]).mean(0);ss_centroids=torch.stack([F.normalize(x-base_mean,dim=-1).mean(0) for x in class_features]);teen=teen_prototypes_masked(proto,torch.arange(D,device=DEV)<B)
    for model,x in models.items():
     x=F.normalize(x,dim=-1)
     score_banks={'clip_zeroshot':x@bundle.text_names.T,'teen':x@teen.T};qss=F.normalize(x-base_mean,dim=-1);score_banks['simpleshot']=2*qss@ss_centroids.T-ss_centroids.square().sum(1)[None,:]
     for sc,scores in score_banks.items():
      K=op[sc].K;sl=torch.sort(scores,dim=1,descending=True,stable=True).indices[:,:K];b=(sl<B).sum(1);v=K*(K-1)/2-b.double()*(b.double()-1)/2;pred=v.reshape(D,M).mean(1);obs=np.array(final_class_actual[sc]);pred_np=pred.cpu().numpy();class_models.append(dict(seed=seed,scorer=sc,model=model,mc_per_class=M,observed_class_balanced_pairs=float(np.mean(obs)),predicted_class_balanced_pairs=float(pred.mean()),observed_base_class_pairs=float(np.mean(obs[:B])),predicted_base_class_pairs=float(pred[:B].mean()),observed_novel_class_pairs=float(np.mean(obs[B:])),predicted_novel_class_pairs=float(pred[B:].mean()),classwise_mean_absolute_error=float(np.mean(abs(pred_np-obs))),monte_carlo_standard_error=float(v.reshape(D,M).var(1,unbiased=True).sum().sqrt()/(D*math.sqrt(M)))))
    del models,score_banks,eps
   del scores,sl,ens,query
  for sc in SC:
   rec=summary(matrices[sc],nq,histograms[sc],op[sc].K);rec.update(dataset=ds,seed=seed,scorer=sc,K=op[sc].K,eta=op[sc].eta,mean_pairs_session_balanced=sum(x['mean_active_pairs'] for x in seed_session[sc])/len(seed_session[sc]),mean_pairs_all_evaluation_queries=rec['mean_active_pairs']*nq/(nq+int(seed_session[sc][0]['base_query']['queries'])),final=seed_session[sc][-1]);by_seed.append(rec);arr=matrices[sc].cpu().numpy();all_counts[sc]+=arr;npz['stream_%s_seed%02d'%(sc,seed)]=arr
  print(ds,'seed',seed,'done; seconds=%.1f'%(time.time()-started),flush=True)
  (outdir/(ds+'_progress.json')).write_text(json.dumps(dict(completed_seeds=seeds[:seeds.index(seed)+1],seconds=time.time()-started)))
 np.savez_compressed(str(outdir/(ds+'_pair_counts.npz')),**npz)
 inputs={'probe_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'method_code_sha256':hashlib.sha256((Path(args.code_dir)/'final_tiebreak.py').read_bytes()).hexdigest(),'operating_sha256':{sc:hashlib.sha256(Path(p).read_bytes()).hexdigest() for sc,p in artifacts.items()},'pair_cache_sha256':hashlib.sha256((ROOT/spec['pair_cache']).read_bytes()).hexdigest()}
 union=np.zeros((D,D),dtype=bool)
 for arr in all_counts.values():union|=arr>0
 result=dict(schema='arbiter-pair-usage-v1',dataset=ds,method_revision=METHOD_REVISION,seeds=seeds,scorers=SC,classes=D,base_classes=B,novel_classes=D-B,unordered_bank_pairs=D*(D-1)//2,generated_comparative_descriptions=3*D*(D-1),eligible_unordered_pairs=int(upper_np.sum()),eligible_comparative_descriptions_nominal=6*int(upper_np.sum()),valid_encoded_directed_pairs=int(valid.sum())-int(valid.diag().sum()),missing_encoded_directed_pairs=int(((~valid)&~torch.eye(D,device=DEV,dtype=torch.bool)).sum()),campaign_union_pairs=int(union.sum()),campaign_union_comparative_descriptions=int((union*cost_np).sum()),by_seed=by_seed,session_rows=session_rows,geometry=geometry,geometry_models=class_models,inputs=inputs,runtime_seconds=time.time()-started,integrity={'manifest_checked':True,'all_20_seeds':seeds==list(range(1,21)),'pair_count_identity_checked':True,'query_labels_used_only_for_description':True})
 tmp=outdir/(ds+'.json.tmp');tmp.write_text(json.dumps(result));tmp.replace(outdir/(ds+'.json'));print('WROTE',outdir/(ds+'.json'),flush=True)
if __name__=='__main__':
 torch.set_grad_enabled(False)
 main()
