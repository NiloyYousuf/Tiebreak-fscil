#!/usr/bin/env python3
"""Export only legal training tensors from the existing mixed feature archives."""
import argparse,hashlib,sys
from pathlib import Path
import torch
ap=argparse.ArgumentParser();ap.add_argument('--code-dir',required=True);ap.add_argument('--out-dir',required=True);a=ap.parse_args();sys.path.insert(0,a.code_dir)
from core import ROOT,SPECS
out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
for ds in ['cifar100','cub200','miniimagenet']:
 path=out/(ds+'.pt')
 if path.exists():print('EXISTS',ds,flush=True);continue
 f=torch.load(ROOT/SPECS[ds]['feature_cache'],map_location='cpu',weights_only=False);train=f['train'];del f
 l=torch.load(ROOT/SPECS[ds]['vitl_cache'],map_location='cpu',weights_only=False);labels=l['train_labels'];del l
 data=dict(train=train,train_labels=labels,source_train_sha256=hashlib.sha256(train.contiguous().numpy().tobytes()).hexdigest(),source_labels_sha256=hashlib.sha256(labels.contiguous().numpy().tobytes()).hexdigest())
 tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path);print('EXPORTED',ds,len(train),flush=True)
