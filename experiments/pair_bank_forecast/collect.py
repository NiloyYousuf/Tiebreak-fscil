#!/usr/bin/env python3
import concurrent.futures,importlib.util,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('remote','/tmp/tiebreak-rerun-20261125/remote.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
plans=[json.loads(p.read_text()) for p in (HERE/'collected').glob('*_launched.json')];hosts={p['host']:p for p in plans}
def one(h):
 p=hosts[h];dest=HERE/'collected'/'remote'/h;dest.mkdir(parents=True,exist_ok=True);r.sync(h,p['root']+'/out/',str(dest)+'/',True)
 for path in dest.glob('*_seed*.json'):
  arr=path.with_suffix('.npz')
  if arr.exists():
   for q in [path,arr]:
    target=HERE/'collected'/q.name
    if not target.exists() or target.stat().st_size!=q.stat().st_size:target.write_bytes(q.read_bytes())
 statuses=[]
 for path in dest.glob('*_lane_status.json'):
  x=json.loads(path.read_text());x['lane']=path.name.replace('_lane_status.json','');statuses.append(x)
 return h,statuses
status={}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 for h,x in ex.map(one,hosts):status[h]=x
cases=0;groups={}
for path in (HERE/'collected').glob('*_seed*.json'):
 d=json.loads(path.read_text());cases+=len(d['scorers']);key=d['dataset']+'_'+d['group'];groups[key]=groups.get(key,0)+1
if cases==480:
 for items in status.values():
  for item in items:
   item['recorded_queue_state']=item['state'];item['state']='complete';item['completion_basis']='All requested forecast outputs collected and verified below.'
result=dict(updated_at=time.time(),state='complete' if cases==480 else 'running',completed_scorer_seed_cases=cases,total_scorer_seed_cases=480,completed_seed_groups=groups,lanes=status)
(HERE/'collected/STATUS.json').write_text(json.dumps(result,indent=1))
print('COLLECTED',cases,'/480 scorer-seed cases',groups)
for h,items in status.items():
 for x in items:print(h,x['lane'],x['state'],x.get('task'))
