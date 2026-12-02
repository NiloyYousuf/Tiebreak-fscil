#!/usr/bin/env python3
"""Sequential jobs on one assigned GPU; leaves unrelated jobs untouched."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('plan');a=p.parse_args();plan=json.loads(Path(a.plan).read_text());root=Path(plan['root']);out=root/'out';out.mkdir(exist_ok=True)
def status(x):
 x['updated_at']=time.time();q=out/(plan['lane']+'_lane_status.json');tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=1));tmp.replace(q)
for task in plan['tasks']:
 ds,group=task;need=6500 if group=='ranpac' else 1600
 while True:
  result=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i',str(plan['gpu'])],text=True);free=int(result.strip())
  if free>=need:break
  status(dict(state='waiting_for_memory',task=task,free_MiB=free,required_MiB=need));time.sleep(20)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['gpu']),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',BIMC_ROOT=plan['canonical'],PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:64')
 cmd=[sys.executable,'-u',str(root/'code/forecast_worker.py'),ds,'--group',group,'--code-dir',plan['legacy_root']+'/code_v6','--operating-dir',plan['legacy_root']+'/v6/operating/k5','--support-map-dir',plan['canonical']+'/experiments/ojcs_extensions_20260810/support_maps','--out-dir',str(out),'--mc-per-class','1024','--chunk','256']
 status(dict(state='running',task=task,command=cmd));print('LAUNCH',task,flush=True)
 with (out/(ds+'_'+group+'.log')).open('a') as f:
  child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT);rc=child.wait()
 if rc:
  status(dict(state='failed',task=task,returncode=rc));print('FAILED',task,rc,flush=True);sys.exit(rc)
 print('COMPLETE',task,flush=True)
status(dict(state='complete',tasks=plan['tasks']))
