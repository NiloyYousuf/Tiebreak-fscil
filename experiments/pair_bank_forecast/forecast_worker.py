#!/usr/bin/env python3
"""Training/support-only pair probabilities, without loading comparative prompts or test tensors.

Synthetic probes use the fixed scorer itself. Forecast arrays are saved before
an independent local evaluator opens the archived observed pair-count matrices.
"""
import argparse, hashlib, json, math, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

FAST=['clip_zeroshot','simpleshot','teen','tip_adapter','bimc_sgl','bimc_ens']
GROUPS={'fast':FAST,'fecam':['fecam'],'ranpac':['ranpac']}
MODELS=['pooled_covariance','isotropic_covariance']

def save_json(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1));tmp.replace(path)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('--group',choices=GROUPS,required=True);ap.add_argument('--code-dir',required=True);ap.add_argument('--operating-dir',required=True);ap.add_argument('--support-map-dir',required=True);ap.add_argument('--out-dir',required=True);ap.add_argument('--seeds',default='1-20');ap.add_argument('--mc-per-class',type=int,default=1024);ap.add_argument('--chunk',type=int,default=512);ap.add_argument('--max-seeds',type=int);args=ap.parse_args()
 out=Path(args.out_dir).resolve();out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(Path(args.code_dir).resolve()));started=time.time()
 from core import ROOT,SPECS,frozen,DEV
 from multiscore_anchors import target_unit_prototypes,teen_prototypes_masked,target_anchor_scores,target_shared_lda_metric
 import extra_anchors as EA
 import run_exact_multiscore as R
 from final_tiebreak import REPAIRED,METHOD_REVISION
 ds=args.dataset;scorers=GROUPS[args.group];op,artifacts,_=R.load_operating(Path(args.operating_dir),ds,anchor_names=tuple(scorers),variant=REPAIRED)
 spec=SPECS[ds];cache=torch.load(ROOT/('bimc_cache_%s.pt'%ds),map_location='cpu',weights_only=False)
 # This training-only export is prepared separately; it has no test fields.
 asset=out.parent/'training_assets'/(ds+'.pt');a=torch.load(asset,map_location='cpu',weights_only=False)
 assert set(a)=={'train','train_labels','source_train_sha256','source_labels_sha256'}
 train=F.normalize(a['train'].float(),dim=-1).to(DEV);tr_y=a['train_labels'].long().to(DEV)
 B=int(cache['num_base']);D=int(cache['num_classes']);d=train.shape[1]
 names=F.normalize(cache['text_features'].float(),dim=-1).to(DEV)
 inherited=F.normalize((1-float(cache['lambda_t']))*names+float(cache['lambda_t'])*F.normalize(cache['description_proto'].float().to(DEV),dim=-1),dim=-1)
 bundle=SimpleNamespace(ds=ds,train_f=train,tr_y=tr_y,nb=B,ncls=D,d=d,text_names=names,t_inherited=inherited)
 feats,_=frozen.ref.build_feature_maps(tr_y.cpu().numpy(),train,DEV)
 scatter=torch.zeros((d,d),device=DEV);df=0
 for c in range(B):
  x=feats[c];z=x-x.mean(0);scatter+=z.T@z;df+=len(x)-1
 cov=scatter/df;eig,vec=torch.linalg.eigh((cov+cov.T)*.5);root=vec*eig.clamp_min(0).sqrt()[None,:];iso=math.sqrt(float(cov.trace())/d)
 base_mean=torch.cat([feats[c] for c in range(B)]).mean(0)
 lda,_=target_shared_lda_metric(feats,B)
 cfg=frozen.ref.setup_cfg(str(ROOT/spec['data_cfg']),str(ROOT/'configs/trainers/bimc.yaml'));cfg.defrost();cfg.DATASET.NUM_INC_SHOT=5;cfg.TRAINER.BiMC.USING_ENSEMBLE=True;cfg.DEVICE.GPU_ID='0';cfg.freeze()
 lo,hi=map(int,args.seeds.split('-'));seeds=list(range(lo,hi+1));done=[]
 # Common class-pair coordinate system, including all pairs; base-base counts remain zero.
 edge_i,edge_j=np.triu_indices(D,1);E=len(edge_i);eligible=(edge_j>=B);lookup=torch.full((D,D),-1,device=DEV,dtype=torch.long);lookup[torch.as_tensor(edge_i,device=DEV),torch.as_tensor(edge_j,device=DEV)]=torch.arange(E,device=DEV)
 pair_slots={sc:torch.triu_indices(op[sc].K,op[sc].K,1,device=DEV) for sc in scorers}
 fecam_parameters={}
 for seed in seeds:
  stem=f'{ds}_{args.group}_seed{seed:02d}';meta_path=out/(stem+'.json');npz_path=out/(stem+'.npz')
  if meta_path.exists() and npz_path.exists():done.append(seed);continue
  tick=time.time();cfg.defrost();cfg.SEED=seed;cfg.freeze();frozen.ref.set_seed(seed);random.seed(seed);dm=frozen.ref.DatasetManager(cfg);support=frozen.ref.build_seed_support_state(dm,train);R.validate_support_manifest(Path(args.support_map_dir),ds,5,seed,bundle,support);task=dm.num_tasks-1
  blocks=[feats[c] if c<B else support['support_by_class'][c] for c in range(D)];means=torch.stack([x.mean(0) for x in blocks]);sizes=torch.tensor([len(x) for x in blocks],device=DEV);scale=torch.sqrt(1+1/sizes.float());proto=target_unit_prototypes(feats,support,D,B)
  is_base=torch.arange(D,device=DEV)<B;predictors={}
  if args.group=='fast':
   ss_centroids=torch.stack([F.normalize(x-base_mean,dim=-1).mean(0) for x in blocks]);teen=teen_prototypes_masked(proto,is_base)
   image=proto.clone();w=torch.softmax((image[B:]@image[:B].T)*float(cache['tau']),dim=1);prior=F.normalize(w@image[:B],dim=-1);image[B:]=F.normalize((1-float(cache['lambda_i']))*image[B:]+float(cache['lambda_i'])*prior,dim=-1);fused=F.normalize(float(cache['beta'])*inherited+(1-float(cache['beta']))*image,dim=-1)
   # Frozen ensemble's own arithmetic for its prototypes and covariance.
   full_proto=frozen.ref.build_base_protos(feats,D).to(DEV);ens_image=full_proto.clone()
   for c in range(B,D):ens_image[c]=frozen.ref.soft_calibrate(frozen.ref.norm_mean(support['support_by_class'][c])[None,:],full_proto[:B],float(cache['tau']),float(cache['lambda_i']))[0]
   ens_fused=F.normalize(float(cache['beta'])*inherited+(1-float(cache['beta']))*ens_image,dim=-1)
   gamma_base=float(cfg.TRAINER.BiMC.get('GAMMA_BASE',cache.get('gamma_base',1.0)));gamma_inc=float(cfg.TRAINER.BiMC.get('GAMMA_INC',cache.get('gamma_inc',1.0)));cov_task=frozen.ref.session_covariances(feats,support,dm,B,gamma_base,gamma_inc)[task];precision=torch.linalg.pinv(cov_task.float());proto_p=ens_image@precision;proto_sq=(proto_p*ens_image).sum(1)[None,:];alpha=float(cfg.DATASET.get('ENSEMBLE_ALPHA',cache.get('ensemble_alpha',0.6)))
   desc=F.normalize(cache['description_features'].float(),dim=-1).to(DEV);targets=cache['description_targets'].long().to(DEV);desc_groups=[torch.nonzero(targets==c,as_tuple=True)[0] for c in range(D)]
   base_key='target:%s:%d'%(ds,B);EA.tip_scores(means[:1],blocks,is_base,names,base_key);beta_t,alpha_t=EA._CACHE[('tip',base_key)];keys=[];values=[]
   for c,b in enumerate(blocks):
    pick=EA._cache_rows(b,base_key+':'+EA._key_of(b[:8])) if c<B else torch.arange(len(b),device=DEV);keys.append(b[pick]);values.append(torch.full((len(pick),),c,device=DEV,dtype=torch.long))
   keys=F.normalize(torch.cat(keys).float(),dim=-1);values=F.one_hot(torch.cat(values),D).float()
   def ss(q):
    q=F.normalize(q-base_mean,dim=-1);return -((q*q).sum(1,keepdim=True)+ss_centroids.square().sum(1)[None,:]-2*q@ss_centroids.T)
   def tip(q):
    q=F.normalize(q,dim=-1);return 100*q@names.T+alpha_t*(torch.exp(-(beta_t-beta_t*(q@keys.T)))@values)
   def ensemble(q):
    pf=torch.softmax(q@ens_fused.T,dim=1);qp=q@precision;lc=-((qp*q).sum(1,keepdim=True)+proto_sq-2*qp@ens_image.T);pc=torch.softmax(lc/512,dim=1);qd=q@desc.T;knn=torch.stack([qd[:,ix].max(1).values for ix in desc_groups],dim=1);pk=torch.softmax(knn,dim=1);return torch.cat([alpha*pf[:,:B]+(1-alpha)*pc[:,:B],alpha*pf[:,B:]+(1-alpha)*pk[:,B:]],dim=1)
   predictors={'clip_zeroshot':lambda q:q@names.T,'simpleshot':ss,'teen':lambda q:q@teen.T,'tip_adapter':tip,'bimc_sgl':lambda q:torch.softmax(q@fused.T,dim=1),'bimc_ens':ensemble}
  elif args.group=='fecam':
   parameters=[]
   base_key='target:%s:%d'%(ds,B);store=EA._CACHE.setdefault(('fecam',base_key),{})
   for block in blocks:
    key=(base_key,EA._key_of(block[:8]),len(block))
    if key not in fecam_parameters:fecam_parameters[key]=EA._fecam_class(block)
    store[key]=fecam_parameters[key];parameters.append(fecam_parameters[key])
   fm=torch.stack([p[0] for p in parameters]);fp=torch.stack([p[1] for p in parameters])
   def fecam(q):
    q=F.normalize(q,dim=-1);score=torch.empty((len(q),D),device=DEV)
    for c in range(D):
     diff=q-fm[c];score[:,c]=-((diff@fp[c])*diff).sum(1)
    return score
   predictors={'fecam':fecam}
  else:
   base_key='target:%s:%d'%(ds,B);EA.ranpac_scores(means[:1],blocks,is_base,base_key);s,V,Qb,lam=EA._CACHE[('ranpac_base',base_key)];Q=torch.zeros((EA.RANPAC_M,D),device=DEV,dtype=torch.float64);Q[:,:B]=Qb
   U=torch.cat([EA._h(blocks[c]).double()/math.sqrt(len(blocks[c])) for c in range(B,D)])
   for c in range(B,D):Q[:,c]=EA._h(blocks[c]).double().mean(0)
   inv=1/(s+lam)
   def a_inv(x):return V@(inv[:,None]*(V.T@x))
   head=a_inv(Q);update=a_inv(U.T);small=torch.eye(len(U),device=DEV,dtype=torch.float64)+U@update;head=(head-update@torch.linalg.solve(small,U@head)).float()
   predictors={'ranpac':lambda q:EA._h(q)@head}
  # Verify the prepared score rules against the frozen implementation on synthetic probes only.
  g=torch.Generator(device=DEV).manual_seed(6720300+seed);probe=F.normalize(means[:min(D,64)]+torch.randn((min(D,64),d),generator=g,device=DEV)@root.T,dim=-1)
  ens_ref=frozen.ref.build_ensemble_scores(cache,dm,probe,torch.zeros(len(probe),device=DEV,dtype=torch.long),feats,support,task,cfg)[2] if args.group=='fast' else torch.empty((len(probe),D),device=DEV)
  checks={}
  for sc in scorers:
   ref=target_anchor_scores(sc,bundle,cache,probe,feats,support,D,B,ens_ref,lda);pred=predictors[sc](probe);k=op[sc].K;ix=torch.sort(ref,dim=1,descending=True,stable=True).indices[:,:k];iy=torch.sort(pred,dim=1,descending=True,stable=True).indices[:,:k];diff=int((ix!=iy).any(1).sum());checks[sc]={'synthetic_probe_queries':len(probe),'max_absolute_score_difference':float((ref-pred).abs().max()),'shortlist_disagreements':diff};assert diff==0,(ds,seed,sc,checks[sc])
  results={};mc_start=time.time()
  # Two halves permit a convergence diagnostic without exposing query outcomes.
  M=args.mc_per_class;assert M%2==0
  for model in MODELS:
   counts={sc:torch.zeros((2,E),device=DEV,dtype=torch.long) for sc in scorers};rng=torch.Generator(device=DEV).manual_seed(891200+seed)
   for c in range(D):
    for begin in range(0,M,args.chunk):
     n=min(args.chunk,M-begin);eps=torch.randn((n,d),generator=rng,device=DEV);res=eps@root.T if model=='pooled_covariance' else iso*eps;q=F.normalize(means[c]+scale[c]*res,dim=-1);half=0 if begin<M//2 else 1
     assert begin+n<=M//2 or begin>=M//2,'chunk must divide each MC half'
     for sc in scorers:
      score=predictors[sc](q);short=torch.sort(score,dim=1,descending=True,stable=True).indices[:,:op[sc].K];ij=pair_slots[sc];a_=short[:,ij[0]];b_=short[:,ij[1]];keep=(a_>=B)|(b_>=B);i=torch.minimum(a_,b_);j=torch.maximum(a_,b_);edge=lookup[i[keep],j[keep]];counts[sc][half]+=torch.bincount(edge,minlength=E)
   for sc in scorers:results[model+'__'+sc]=counts[sc].cpu().numpy()
  arrays=dict(edge_i=edge_i.astype(np.int16),edge_j=edge_j.astype(np.int16),eligible=eligible,**results);tmp=out/(stem+'.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(npz_path)
  info=dict(schema='arbiter-prequery-pair-bank-forecast-v1',dataset=ds,group=args.group,seed=seed,scorers=scorers,method_revision=METHOD_REVISION,classes=D,base_classes=B,scope='Final incremental session; bank selected before any real query is scored or read',mc_per_class=M,mc_samples_per_model=M*D,models=MODELS,synthetic_prior='Uniform class mixture',gaussian='Stored labelled class means; pooled within-base covariance; factor sqrt(1+1/n_c); normalize samples; isotropic trace comparator',training_asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),operating={sc:dict(K=op[sc].K,eta=op[sc].eta) for sc in scorers},operating_source_sha256={sc:hashlib.sha256(Path(artifacts[sc]).read_bytes()).hexdigest() for sc in scorers},scorer_implementation_checks=checks,integrity=dict(support_manifest_checked=True,query_features_used=False,query_labels_used=False,comparative_pair_cache_loaded=False),runtime_seconds=time.time()-tick,mc_seconds=time.time()-mc_start,gpu=torch.cuda.get_device_name(),peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2)
  save_json(meta_path,info);done.append(seed);save_json(out/(ds+'_'+args.group+'_progress.json'),dict(completed_seeds=done,seconds=time.time()-started,last_seed_seconds=time.time()-tick));print('DONE',stem,'seconds',round(time.time()-tick,1),'MC',round(time.time()-mc_start,1),flush=True)
  del predictors,results,arrays,blocks,means,proto
  if args.max_seeds and len(done)>=args.max_seeds:break
 print('COMPLETE',ds,args.group,done,'seconds',time.time()-started,flush=True)

if __name__=='__main__':
 torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
 main()
