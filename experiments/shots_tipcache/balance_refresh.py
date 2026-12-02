#!/usr/bin/env python3
"""Dynamically assign unfinished paper studies to available GPUs.

Checkpoint the previous static queues at the end of their current subprocess;
keep completed derivations/results and resume their scopes on the same host.
Only our exact refresh-worker processes are managed. Other GPU workloads stay
untouched. A task owns one lane until its worker exits.
"""
import argparse,concurrent.futures,hashlib,importlib.util,json,shlex,time
from pathlib import Path
REMOTE = r'''import json,os,pathlib,signal,subprocess,sys
root=pathlib.Path(sys.argv[1]);mode=sys.argv[2];checkpoint=root/'v6/rebalance_checkpoint.json'
def argv(pid):
 try:return [v.decode() for v in pathlib.Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
 except (OSError,UnicodeDecodeError):return []
if mode=='start' and not checkpoint.exists():
 info=[]
 for p in pathlib.Path('/proc').glob('[0-9]*'):
  a=argv(p.name)
  if str(root/'code_v6/refresh_worker.py') not in a or '--lane' not in a:continue
  lane=a[a.index('--lane')+1]
  if lane.startswith('balanced_'):continue
  pid=int(p.name)
  try:os.kill(pid,signal.SIGSTOP)
  except ProcessLookupError:continue
  state=root/'v6/lanes'/lane;task=json.loads((state/'RUNNING').read_text()) if (state/'RUNNING').exists() else None
  info.append(dict(pid=pid,lane=lane,task=task,released=False))
 checkpoint.write_text(json.dumps(info))
info=json.loads(checkpoint.read_text()) if checkpoint.exists() else []
rows=[line.split() for line in subprocess.check_output(['ps','-eo','pid=,ppid=,stat='],text=True).splitlines()];tree={};states={}
for pid,parent,status in rows:tree.setdefault(int(parent),[]).append(int(pid));states[int(pid)]=status
def descendants(pid):
 for child in tree.get(pid,[]):
  yield child
  yield from descendants(child)
for row in info:
 if row['released']:continue
 pid=row['pid'];a=argv(pid)
 if str(root/'code_v6/refresh_worker.py') not in a:row['released']=True;continue
 live=[p for p in descendants(pid) if p in states and not states[p].startswith('Z')]
 if live:continue
 try:os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
 except ProcessLookupError:pass
 row['released']=True;state=root/'v6/lanes'/row['lane'];(state/'RUNNING').unlink(missing_ok=True);(state/'WAITING').unlink(missing_ok=True);(state/'COMPLETE').write_text('Static queue replaced by dynamic scheduling.\n')
checkpoint.write_text(json.dumps(info))
seeds=list(range(1,21));done=[]
for task in json.loads((root/'v6/ALL_REFRESH_TASKS.json').read_text()):
 p=root/'v6'/task['result']
 try:
  d=json.loads(p.read_text())
  if d.get('completed_seeds')==seeds and d.get('integrity',{}).get('all_pass') is True and all([x['seed'] for x in a['per_seed']]==seeds for a in d['arms'].values()):done.append(task['id'])
 except (OSError,ValueError,KeyError,TypeError):pass
workers={}
for p in pathlib.Path('/proc').glob('[0-9]*'):
 a=argv(p.name)
 if str(root/'code_v6/refresh_worker.py') not in a or '--lane' not in a:continue
 lane=a[a.index('--lane')+1]
 if not lane.startswith('balanced_'):continue
 state=root/'v6/lanes'/lane;entry={'pid':int(p.name)}
 for name in ['RUNNING','WAITING']:
  if (state/name).exists():
   try:entry[name.lower()]=json.loads((state/name).read_text())
   except ValueError:pass
 workers[lane]=entry
free=[int(v) for v in subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()]
print(json.dumps({'checkpoints':info,'done':done,'workers':workers,'gpu_free':free}))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--transport',required=True);ap.add_argument('--paper',type=Path,required=True);args=ap.parse_args()
 spec=importlib.util.spec_from_file_location('transport',args.transport);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
 paper=args.paper.resolve();base=paper.parent/'experiments/provider-transfer-20261121';col=base/'collected/v6';roots=json.loads((base/'code/v5/rerun_plan_20261125.json').read_text())['hosts']
 py={'workera':'${CONDA_ENV}/bin/python','workerb':roots['workerb']+'/fscil-env/bin/python','cse':roots['cse']+'/runtime/fscil-env/bin/python','workerc':'${HOME}/tiebreak-runtime-20261125/fscil-env/bin/python'}
 canon={'workera':'${BIMC_ROOT}','workerb':'${WORK_ROOT}/tiebreak-final-proof-worker/canonical_bimc_source','cse':roots['cse']+'/canonical','workerc':roots['workerc']+'/canonical'}
 lanes=[('workera',0),('workerb',0),('cse',0),('workerc',0),('workerc',1)];tasks={t['id']:t for t in json.loads((col/'TASKS.json').read_text())}
 history_path=col/'BALANCE_STATUS.json';previous=json.loads(history_path.read_text()) if history_path.exists() else {};attempts=previous.get('attempts',{});assigned={};first=True
 def probe(h):
  cmd='python3 - '+shlex.quote(roots[h])+' '+('start' if first else 'poll')+" <<'BALANCE_STATUS'\n"+REMOTE+'\nBALANCE_STATUS'
  q=remote.run(h,cmd,capture_output=True,text=True,timeout=60);q.check_returncode();return json.loads(q.stdout)
 def prepare(h):
  root=roots[h];remote.sync(h,str(col/'TASKS.json'),root+'/v6/ALL_REFRESH_TASKS.json');remote.sync(h,str(base/'code/v6')+'/',root+'/code_v6/')
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(prepare,roots))
 print('Dynamic refresh scheduler started; checkpointing the old queues without discarding completed fits.',flush=True)
 while True:
  probes={};errors={}
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
   futures={h:ex.submit(probe,h) for h in roots}
   for h,f in futures.items():
    try:probes[h]=f.result()
    except Exception as e:errors[h]=repr(e)
  first=False;done={i for p in probes.values() for i in p['done']};running=set();reserved=set()
  for h,p in probes.items():
   for entry in p['workers'].values():
    if 'running' in entry:running.add(entry['running']['id'])
    elif 'waiting' in entry:running.add(entry['waiting']['id'])
   for entry in p['checkpoints']:
    if not entry['released'] and entry['task']:reserved.add(entry['task']['id'])
  for label,item in list(assigned.items()):
   if item['id'] in done:assigned.pop(label);continue
   h=item['host'];name='balanced_'+label
   if h in probes and name not in probes[h]['workers'] and time.time()-item['time']>30:
    print('RETRY_NEEDED',label,item['id'],flush=True);assigned.pop(label)
   else:running.add(item['id'])
  available=[t for i,t in tasks.items() if i not in done|running|reserved and attempts.get(i,0)<3]
  priority={'providers':0,'backbones':1,'bias':2,'companion':3,'corruption':4,'orders':5,'sensitivity':6,'shots':7,'ablation':8}
  available.sort(key=lambda t:(priority[t['kind']],t['id']))
  for h,gpu in lanes:
   label=h+str(gpu);name='balanced_'+label
   if h not in probes or label in assigned or name in probes[h]['workers']:continue
   checkpoints=[x for x in probes[h]['checkpoints'] if x['lane']==label]
   if any(not x['released'] for x in checkpoints):continue
   if probes[h]['gpu_free'][gpu]<14000:continue
   if not available:break
   preferred=next((x['task']['id'] for x in checkpoints if x['task'] and x['task']['id'] not in done),None)
   task=next((t for t in available if t['id']==preferred),available[0]);available.remove(task)
   local=col/('balance_'+label+'.json');local.write_text(json.dumps([task],indent=1));remote.sync(h,str(local),roots[h]+'/v6/'+local.name)
   root=roots[h];cmd='nohup env CUDA_VISIBLE_DEVICES='+str(gpu)+' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '+py[h]+' -u '+root+'/code_v6/refresh_worker.py --root '+root+' --canonical '+canon[h]+' --tasks '+root+'/v6/'+local.name+' --lane '+name+' >> '+root+'/v6/lanes/'+name+'.log 2>&1 < /dev/null & echo $!'
   q=remote.run(h,cmd,text=True,capture_output=True,timeout=30)
   if q.returncode:errors[label]=q.stderr[-1000:];continue
   attempts[task['id']]=attempts.get(task['id'],0)+1;assigned[label]=dict(id=task['id'],host=h,time=time.time(),pid=q.stdout.strip());running.add(task['id']);print('DISPATCH',label,task['id'],'pid',q.stdout.strip(),flush=True)
  status=dict(time=time.time(),complete=len(done),planned=len(tasks),running=sorted(running),checkpointing=sorted(reserved),assigned=assigned,attempts=attempts,errors=errors,gpu_free={h:p['gpu_free'] for h,p in probes.items()},exhausted=[i for i in tasks if i not in done and attempts.get(i,0)>=3 and i not in running])
  history_path.write_text(json.dumps(status,indent=1));print('PROGRESS',len(done),'/',len(tasks),'running',len(running),'checkpointing',len(reserved),'errors',errors,flush=True)
  if len(done)==len(tasks):break
  time.sleep(30)
if __name__=='__main__':main()
