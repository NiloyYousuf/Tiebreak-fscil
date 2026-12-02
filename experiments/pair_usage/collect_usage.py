#!/usr/bin/env python3
import argparse,concurrent.futures,importlib.util,json,shlex,time
from pathlib import Path

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--transport',required=True);ap.add_argument('--watch',action='store_true');args=ap.parse_args();base=Path(__file__).resolve().parents[1];col=base/'collected';plan=json.loads((col/'LAUNCHED.json').read_text())['workers'];spec=importlib.util.spec_from_file_location('remote',args.transport);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
 def check(h):
  row=plan[h];ds=row['dataset'];out=row['out'];cmd="python3 - "+shlex.quote(out)+' '+ds+' '+row['pid']+" <<'USAGE_STATUS'\nimport json,pathlib,sys,os\np=pathlib.Path(sys.argv[1]);ds=sys.argv[2];out={'complete':(p/(ds+'.json')).exists()}\ntry:out.update(json.loads((p/(ds+'_progress.json')).read_text()))\nexcept (OSError,ValueError):pass\ntry:os.kill(int(sys.argv[3]),0);out['alive']=True\nexcept ProcessLookupError:out['alive']=False\nlog=(p/(ds+'.log')).read_text(errors='replace')\nif 'Traceback' in log:out['error']=log[-3500:]\nprint(json.dumps(out))\nUSAGE_STATUS"
  q=r.run(h,cmd,capture_output=True,text=True,timeout=35);q.check_returncode();status=json.loads(q.stdout)
  if status['complete'] and not (col/(ds+'.json')).exists():
   for name in [ds+'.json',ds+'_pair_counts.npz',ds+'.log']:r.sync(h,out+'/'+name,str(col/name),download=True)
  return h,status
 while True:
  status={}
  with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
   for h,row in ex.map(check,plan):status[h]=row
  (col/'STATUS.json').write_text(json.dumps(status,indent=1));print(json.dumps({h:dict(complete=x['complete'],seeds=len(x.get('completed_seeds',[])),alive=x['alive'],error=x.get('error')) for h,x in status.items()}),flush=True)
  if all(x['complete'] for x in status.values()):break
  if any('error' in x for x in status.values()):raise RuntimeError('A usage probe failed; see collected/STATUS.json')
  if not args.watch:break
  time.sleep(25)
if __name__=='__main__':main()
