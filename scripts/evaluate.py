"""Evaluate a trusted local checkpoint on the held-out partition."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from synhp.data import HEDataset
from synhp.manifest import file_hash
from synhp.model import model_from_config, source_architectures_available
from synhp.engine import evaluate,write_evaluation

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if not source_architectures_available():
        p.error('Compatible anatomical architecture modules are required; see README.md.')
    # Load only checkpoints produced locally by scripts/train.py.
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    c=checkpoint['config']
    if file_hash(a.manifest)!=c['manifest_sha256']:
        raise ValueError('Use the same frozen split manifest as training')
    model=model_from_config(c).to(a.device)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    data=HEDataset(a.manifest,a.split,c['size'],False)
    metrics,records=evaluate(model,DataLoader(data,batch_size=c['batch_size'],shuffle=False),a.device)
    task=c.get('evaluation_task','joint')
    if task=='classification':
        metrics={k:v for k,v in metrics.items() if k not in {'dice_patch_mean','iou_patch_mean','n_segmentation'}}
        records=[{k:v for k,v in r.items() if k not in {'dice','iou'}} for r in records]
    elif task=='segmentation':
        metrics={k:v for k,v in metrics.items() if k not in {'accuracy','recall_macro','f1_macro','n_classification'}}
        records=[{k:v for k,v in r.items() if k!='prediction'} for r in records]
    metrics['split']=a.split
    metrics['checkpoint_sha256']=file_hash(a.checkpoint)
    write_evaluation(a.output,metrics,records)
    print(metrics)
