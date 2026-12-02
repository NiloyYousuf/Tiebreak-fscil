#!/usr/bin/env python3
"""Refresh study tables for the adopted predictive-vote rule; no promotion gate."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

def complete(p):
 try:
  d=json.loads(p.read_text());seeds=list(range(1,21))
  return d.get('completed_seeds')==seeds and d.get('integrity',{}).get('all_pass') is True and all([r['seed'] for r in a['per_seed']]==seeds for a in d['arms'].values())
 except (OSError,ValueError,KeyError,TypeError):return False

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--canonical',required=True);ap.add_argument('--tasks',type=Path,required=True);ap.add_argument('--lane',required=True);args=ap.parse_args()
 root=args.root;code=Path(__file__).resolve().parent;v=root/'v6';state=v/'lanes'/args.lane;state.mkdir(parents=True,exist_ok=True);(state/'COMPLETE').unlink(missing_ok=True)
 os.environ.update(BIMC_ROOT=args.canonical,PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',TMPDIR=str(root/'tmp'),PYTHONPYCACHEPREFIX=str(root/'tmp/pycache'),TIEBREAK_ANCHORS='clip_zeroshot,simpleshot,teen,fecam,ranpac,tip_adapter,bimc_sgl,bimc_ens')
 gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0');records=[]
 def run(cmd,log):
  with log.open('w') as f:subprocess.run([sys.executable,'-u']+list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True)
 for task in json.loads(args.tasks.read_text()):
  identity=task['id'];out=v/task['result'];op=v/task['operating'];variant=task.get('variant','repaired');anchors=task['anchors'];ds=task['dataset'];shots=task.get('shots',5)
  os.environ['ARBITER_TIP_CACHE_SHOTS']=str(shots)
  if complete(out):continue
  while True:
   free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
   if free>=14000:break
   (state/'WAITING').write_text(json.dumps({'id':identity,'free_mb':free}));time.sleep(30)
  (state/'WAITING').unlink(missing_ok=True);(state/'RUNNING').write_text(json.dumps(task));start=time.time();print('START',identity,flush=True)
  try:
   extra=[]
   if 'pair_cache' in task:extra+=['--pair-cache',root/task['pair_cache']]
   if 'backbone' in task:extra+=['--backbone-bundle',v/'assets/backbones'/task['backbone']]
   if 'fdr_asset' in task:extra+=['--fdr-asset',v/task['fdr_asset']]
   op.mkdir(parents=True,exist_ok=True);ok=[]
   for sc in anchors:
    artifact=op/(ds+'_'+sc+'.json')
    if task.get('derive') and not artifact.exists():
     try:run([code/'derive_multiscore_compact.py',ds,sc,'--shots',shots,'--episodes',6,'--variant',variant,'--out',artifact]+extra,state/(identity+'_derive_'+sc+'.log'))
     except subprocess.CalledProcessError:
      text=(state/(identity+'_derive_'+sc+'.log')).read_text()
      if task['kind']=='shots' and 'exact selector deployment-lattice mismatch:' in text:
       (state/('SELECTOR_REJECTED_'+identity+'_'+sc)).write_text(text[-5000:]);continue
      raise
    ok.append(sc)
   out.parent.mkdir(parents=True,exist_ok=True)
   if out.exists():out.rename(out.with_suffix('.interrupted-%d.json'%time.time()))
   if task['kind']=='bias':
    for sc in anchors:
     artifact=op/(ds+'_'+sc+'.json')
     if not artifact.exists():run([code/'derive_global_novel_bias.py',ds,sc,'--shots',5,'--episodes',6,'--out',artifact],state/(identity+'_derive_'+sc+'.log'))
    cmd=[code/'run_global_novel_bias.py',ds,'--bias-dir',op,'--reference-canonical',v/'primary_raw'/(ds+'.json'),'--shots',5,'--seeds','1-20','--support-map-dir',Path(args.canonical)/'experiments/ojcs_extensions_20260810/support_maps','--out',out]
   else:
    cmd=[code/'run_exact_multiscore.py',ds,'--anchors',','.join(ok),'--shots',shots,'--variant',variant,'--operating-dir',op,'--seeds','1-20','--support-map-dir',Path(args.canonical)/'experiments/ojcs_extensions_20260810/support_maps','--out',out]+extra
    if task['kind']=='orders':cmd+=['--novel-order',v/'orders_manifests'/(ds+'_order%02d.json'%task['order'])]
    if task['kind']=='corruption':cmd+=['--support-corruption',task['mode']]
   run(cmd,state/(identity+'_eval.log'))
   if not complete(out):raise RuntimeError('incomplete result: '+str(out))
   rec={'task':task,'seconds':time.time()-start,'result':'v6/'+task['result'],'sha256':hashlib.sha256(out.read_bytes()).hexdigest()};records.append(rec);(state/('FAILED_'+identity)).unlink(missing_ok=True);(state/('DONE_'+identity)).write_text(json.dumps(rec));print('DONE',identity,rec['seconds'],flush=True)
  except Exception as e:
   (state/('FAILED_'+identity)).write_text(repr(e));print('FAILED',identity,repr(e),flush=True)
  finally:(state/'RUNNING').unlink(missing_ok=True);(state/'records.json').write_text(json.dumps(records))
 (state/'COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S%z'))
if __name__=='__main__':main()
