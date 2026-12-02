#!/usr/bin/env python3
"""Collect only complete current-rule outputs and refresh the paper's data."""
import argparse,concurrent.futures,hashlib,importlib.util,json,shlex,subprocess,time
from pathlib import Path
PROBE='''import importlib.util,json,pathlib,sys
root=pathlib.Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('reducer',root/'code_v6/reduce_results.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
out={'schema':'arbiter-refresh-summary-v1','files':{},'lanes':{},'selector_rejected':[]}
for p in (root/'v6').rglob('*.json'):
 if 'interrupted-' in p.name or not any(t in p.parts for t in ['results','corruption']):continue
 try:
  d=json.loads(p.read_text());seeds=list(range(1,21))
  if d.get('completed_seeds')!=seeds or d.get('integrity',{}).get('all_pass') is not True:continue
  if not all([x['seed'] for x in a['per_seed']]==seeds for a in d['arms'].values()):continue
  rec=m.reduce_file(p);rec['sha256']=__import__('hashlib').sha256(p.read_bytes()).hexdigest();out['files'][str(p.relative_to(root))]=rec
 except (OSError,ValueError,KeyError,TypeError):pass
for p in (root/'v6/lanes').glob('*'):
 if not p.is_dir():continue
 row={'done':len(list(p.glob('DONE_*'))),'failed':{q.name:q.read_text() for q in p.glob('FAILED_*')},'complete':(p/'COMPLETE').exists()}
 for name in ['RUNNING','WAITING']:
  if (p/name).exists():
   try:row[name.lower()]=json.loads((p/name).read_text())
   except ValueError:pass
 out['lanes'][p.name]=row
 out['selector_rejected'] += [q.name for q in p.glob('SELECTOR_REJECTED_*')]
out['probes']=[p.name for p in (root/'v6/probe').glob('*.json')]
print(json.dumps(out))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--transport',type=Path,required=True);ap.add_argument('--paper',type=Path,required=True);ap.add_argument('--watch',action='store_true');args=ap.parse_args()
 s=importlib.util.spec_from_file_location('remote',args.transport);r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
 paper=args.paper.resolve();base=paper.parent/'experiments/provider-transfer-20261121';col=base/'collected/v6';roots=json.loads((base/'code/v5/rerun_plan_20261125.json').read_text())['hosts'];probe_dst=paper/'data/probe';probe_dst.mkdir(exist_ok=True)
 def collect(h):
  cmd='python3 - '+shlex.quote(roots[h])+" <<'REFRESH_COLLECT'\n"+PROBE+'\nREFRESH_COLLECT'
  q=r.run(h,cmd,capture_output=True,text=True,timeout=60);q.check_returncode();d=json.loads(q.stdout);(col/('summary_'+h+'.json')).write_text(json.dumps(d,indent=1))
  for name in d['probes']:
   if not (probe_dst/name).exists() or not (col/('probe_collected_'+name)).exists():
    r.sync(h,roots[h]+'/v6/probe/'+name,str(probe_dst/name),download=True);(col/('probe_collected_'+name)).write_text(h)
  return h,d
 previous=None;last_build_exit=None
 while True:
  hosts={};errors={}
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
   fs={h:ex.submit(collect,h) for h in roots}
   for h,f in fs.items():
    try:hosts[h]=f.result()[1]
    except Exception as e:errors[h]=repr(e)
  unique={rel for d in hosts.values() for rel in d['files']}
  tasks=json.loads((col/'TASKS.json').read_text());completed_ids={t['id'] for t in tasks if 'v6/'+t['result'] in unique}
  for d in hosts.values():
   for lane in d['lanes'].values():
    lane['failed']={k:v for k,v in lane['failed'].items() if k.removeprefix('FAILED_') not in completed_ids}
  status={'time':time.time(),'primary_cells_complete':24,'complete_files':len(unique),'planned_files':len(tasks),'hosts':{h:d['lanes'] for h,d in hosts.items()},'errors':errors,'probes':sorted({p for d in hosts.values() for p in d['probes']}),'paper_build_exit':last_build_exit};(col/'REFRESH_STATUS.json').write_text(json.dumps(status,indent=1))
  signature=hashlib.sha256(json.dumps([{h:{'files':d['files'],'probes':d['probes']} for h,d in hosts.items()}],sort_keys=True).encode()).hexdigest()
  if signature!=previous:
   subprocess.run(['python3','tools/derive_eight.py'],cwd=paper,check=True)
   if all((col/('probe_collected_geometry_'+ds+'.json')).exists() for ds in ['cifar100','cub200','miniimagenet']) and (col/'probe_collected_case_cub200.json').exists():
    with (col/'paper_build.log').open('w') as log:p=subprocess.run(['bash','tools/build.sh'],cwd=paper,stdout=log,stderr=subprocess.STDOUT)
    last_build_exit=p.returncode;status['paper_build_exit']=last_build_exit;(col/'REFRESH_STATUS.json').write_text(json.dumps(status,indent=1))
   previous=signature
  print('COLLECTED',len(unique),'of',status['planned_files'],'files; probes',status['probes'],'errors',errors,flush=True)
  if not args.watch or len(unique)>=status['planned_files']:break
  time.sleep(60)
if __name__=='__main__':main()
