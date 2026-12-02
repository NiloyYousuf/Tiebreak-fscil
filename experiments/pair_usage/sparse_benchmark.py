#!/usr/bin/env python3
"""Isolated pair-correction-stage benchmark, final session, support seed 1.

The sparse prototype uses every actually active shortlist edge; it does not
prune edges with a geometry threshold. Existing production code is unchanged.
Counts, predictions, CUDA event times and incremental allocated memory are
reported separately. Timing excludes image encoding, anchor scoring and the
per-session construction of pair moments/axes.
"""
import argparse,json,random,statistics as st,sys,time
from pathlib import Path
import torch

def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('--code-dir',required=True);ap.add_argument('--operating-dir',required=True);ap.add_argument('--support-map-dir',required=True);ap.add_argument('--out-dir',required=True);ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--chunk',type=int,default=1024);args=ap.parse_args();outdir=Path(args.out_dir).resolve();sys.path.insert(0,args.code_dir)
 import run_exact_multiscore as R
 from core import DEV,ROOT,SPECS,Bundle,frozen
 from multiscore_anchors import target_anchor_scores,target_shared_lda_metric
 from variant_bridge import apply_variant,build_structure
 from final_tiebreak import REPAIRED,build_final_query_projections,_branch_evidence
 SC=['clip_zeroshot','simpleshot','teen','fecam','ranpac','tip_adapter','bimc_sgl','bimc_ens'];ds=args.dataset;op,_,_=R.load_operating(Path(args.operating_dir),ds,anchor_names=tuple(SC),variant=REPAIRED);spec=SPECS[ds];cfg=frozen.ref.setup_cfg(str(ROOT/spec['data_cfg']),str(ROOT/'configs/trainers/bimc.yaml'));cfg.defrost();cfg.SEED=1;cfg.DATASET.NUM_INC_SHOT=5;cfg.TRAINER.BiMC.USING_ENSEMBLE=True;cfg.DEVICE.GPU_ID='0';cfg.freeze();frozen.ref.set_seed(1);random.seed(1)
 bundle=Bundle(ds,need_maps=False,fill_missing_pair=True);cache=torch.load(ROOT/('bimc_cache_%s.pt'%ds),map_location='cpu',weights_only=False);pair=frozen.ref.load_pair(str(ROOT/spec['pair_cache']),cache['text_features']);feats,_=frozen.ref.build_feature_maps(bundle.tr_y.detach().cpu().numpy(),bundle.train_f,DEV);B=bundle.nb;lda,_=target_shared_lda_metric(feats,B);dm=frozen.ref.DatasetManager(cfg);support=frozen.ref.build_seed_support_state(dm,bundle.train_f);R.validate_support_manifest(Path(args.support_map_dir),ds,5,1,bundle,support);task=dm.num_tasks-1;query,labels,ens=frozen.ref.build_ensemble_scores(cache,dm,bundle.test_f,bundle.test_y,feats,support,task,cfg);C=ens.shape[1];ids=torch.arange(C,device=DEV);base=ids<B;blocks=[feats[c] if c<B else support['support_by_class'][c] for c in range(C)];structure=build_structure(REPAIRED,pair[:C,:C],blocks,text_names=bundle.text_names[:C],is_base=base);a=structure.axes
 def sparse(scores,config):
  K=min(config.K,C);values,order=torch.sort(scores,dim=1,descending=True,stable=True);short=order[:,:K];offset=values[:,:K]-values[:,:1];correction=torch.zeros_like(offset);ij=torch.triu_indices(K,K,offset=1,device=DEV);P=0
  for start in range(0,len(query),args.chunk):
   stop=min(len(query),start+args.chunk);sl=short[start:stop];first=sl[:,ij[0]];second=sl[:,ij[1]];allowed=~(base[first]&base[second]);rows,edges=allowed.nonzero(as_tuple=True);fc=first[rows,edges];sc=second[rows,edges];P+=int(fc.numel());evidence=torch.zeros((stop-start,K,K),device=DEV,dtype=scores.dtype)
   if fc.numel():
    x=query[start:stop][rows];pc=(x*a.comparative_axes[fc,sc]).sum(1);pn=(x*a.class_name_axes[fc,sc]).sum(1);ec=_branch_evidence(pc,a.comparative_moments,fc,sc,True)[0];en=_branch_evidence(pn,a.class_name_moments,fc,sc,True)[0];rc=_branch_evidence(-pc,a.comparative_moments,sc,fc,True)[0];rn=_branch_evidence(-pn,a.class_name_moments,sc,fc,True)[0];ev=.5*(.5*(ec+en)-.5*(rc+rn));i=ij[0,edges];j=ij[1,edges];evidence[rows,i,j]=ev;evidence[rows,j,i]=-ev
   row=evidence.sum(2)/float(K-1);bb=base[sl];base_mean=(row*bb.to(row.dtype)).sum(1,keepdim=True)/bb.sum(1,keepdim=True).clamp_min(1).to(row.dtype);correction[start:stop]=torch.where(bb,base_mean,row)
  corrected=offset+config.eta*correction;pred=short.gather(1,corrected.argmax(1,keepdim=True)).squeeze(1);return pred,corrected,P
 def dense(scores,config):
  projections=build_final_query_projections(query,a);out=apply_variant(structure,scores,query,ids,base,config,final_query_projections=projections);return out.prediction_classes,out.corrected_scores
 def measure(fn):
  times=[];peaks=[]
  fn();torch.cuda.synchronize()
  for _ in range(args.repeats):
   torch.cuda.reset_peak_memory_stats();resident=torch.cuda.memory_allocated();begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record();result=fn();end.record();torch.cuda.synchronize();times.append(begin.elapsed_time(end));peaks.append((torch.cuda.max_memory_allocated()-resident)/1024**2);del result
  return dict(median_ms=st.median(times),min_ms=min(times),max_ms=max(times),peak_additional_allocated_MiB=max(peaks),repetitions=args.repeats)
 rows=[]
 for sc in SC:
  scores=target_anchor_scores(sc,bundle,cache,query,feats,support,C,B,ens,lda);config=op[sc];torch.cuda.empty_cache();d=dense(scores,config);s=sparse(scores,config);mismatch=int((d[0]!=s[0]).sum());max_error=float((d[1]-s[1]).abs().max());accuracy_dense=100*float((d[0]==labels).double().mean());accuracy_sparse=100*float((s[0]==labels).double().mean());pairs=s[2];del d,s;torch.cuda.synchronize();torch.cuda.empty_cache();td=measure(lambda:dense(scores,config));ts=measure(lambda:sparse(scores,config));record=dict(scorer=sc,K=config.K,queries=len(query),active_pairs=pairs,mean_active_pairs=pairs/len(query),prediction_mismatches=mismatch,max_absolute_corrected_score_difference=max_error,accuracy_dense=accuracy_dense,accuracy_sparse=accuracy_sparse,dense=td,sparse=ts,stage_speedup=td['median_ms']/ts['median_ms'],additional_peak_memory_reduction_fraction=1-ts['peak_additional_allocated_MiB']/td['peak_additional_allocated_MiB']);rows.append(record);print(ds,sc,'speedup=%.2fx'%record['stage_speedup'],'mismatches',mismatch,'memory_MiB %.1f -> %.1f'%(td['peak_additional_allocated_MiB'],ts['peak_additional_allocated_MiB']),flush=True)
  (outdir/(ds+'_benchmark_progress.json')).write_text(json.dumps(rows,indent=1))
 result=dict(schema='arbiter-sparse-stage-benchmark-v1',dataset=ds,support_seed=1,session=task,queries=len(query),gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,sparse_chunk_queries=args.chunk,scope='Pair-correction stage only; includes shortlist sort, query projections, both predictive branches and graph aggregation. Excludes image encoding, anchor scoring and per-session structure fitting.',pruning='None: every active original shortlist pair is retained.',rows=rows)
 (outdir/(ds+'_sparse_benchmark.json')).write_text(json.dumps(result,indent=1));print('WROTE',ds,'benchmark',flush=True)
if __name__=='__main__':
 torch.set_grad_enabled(False)
 main()
