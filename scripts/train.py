"""Train the corrected two-network reconstruction using an explicit manifest."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from synhp.data import HEDataset
from synhp.manifest import file_hash
from synhp.model import model_from_config, source_architectures_available
from synhp.losses import JointLoss
from synhp.engine import seed_all,evaluate

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    if not source_architectures_available():
        parser.error('Compatible anatomical architecture modules are required; see README.md.')
    config=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    torch.set_num_threads(config.get('num_threads',4))
    if config['size']%16:
        raise ValueError('Image size must be divisible by 16')
    seed_all(config['seed'])
    device=torch.device(config['device'])
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; choose cpu explicitly')
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=False)
    train=HEDataset(config['manifest'],'train',config['size'],True)
    val=HEDataset(config['manifest'],'val',config['size'],False)
    train_loader=DataLoader(train,batch_size=config['batch_size'],shuffle=True,num_workers=0)
    val_loader=DataLoader(val,batch_size=config['batch_size'],shuffle=False,num_workers=0)
    model=model_from_config(config).to(device)
    templates=None
    if config['gamma']>0:
        template_dir=Path(config['templates'])
        provenance=json.loads((template_dir/'provenance.json').read_text(encoding='utf-8'))
        if provenance['manifest_sha256']!=file_hash(config['manifest']):
            raise ValueError('Template manifest hash mismatch')
        valid={r['sample_id'] for r in train.rows}
        if any(sample not in valid for samples in provenance['samples'].values() for sample in samples):
            raise ValueError('Template source not in training partition')
        templates={label:np.load(template_dir/(name+'.npy'),allow_pickle=False) for label,name in [(1,'GMC'),(2,'GMS')]}
    criterion=JointLoss(templates,config['alpha'],config['beta'],config['gamma'],
                        mode=config.get('loss_mode','soft'),segmentation_loss=config.get('segmentation_loss','source_weighted')).to(device)
    cls_optimizer=torch.optim.SGD(model.classifier.parameters(),lr=config['classification_lr'],momentum=0.9,weight_decay=5e-5)
    seg_optimizer=torch.optim.Adam(model.segmenter.parameters(),lr=config['segmentation_lr'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(cls_optimizer,T_max=config['epochs'],eta_min=config['classification_lr']*0.01)
    config['manifest_sha256']=file_hash(config['manifest'])
    config['environment']={'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'platform':platform.platform()}
    config['implementation']='corrected two-network reconstruction; not verified historical experiment'
    (output/'run.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    best=-1.
    for epoch in range(config['epochs']):
        model.train();total=0.
        for image,label,mask,_ in train_loader:
            cls_optimizer.zero_grad();seg_optimizer.zero_grad()
            logits,probabilities=model(image.to(device))
            loss,parts=criterion(logits,probabilities,label.to(device),mask.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            loss.backward();cls_optimizer.step();seg_optimizer.step()
            total+=float(loss.detach())*len(image)
        scheduler.step()
        metrics,_=evaluate(model,val_loader,device)
        task=config.get('evaluation_task','joint')
        if task=='classification':
            metrics={k:v for k,v in metrics.items() if k not in {'dice_patch_mean','iou_patch_mean','n_segmentation'}}
        elif task=='segmentation':
            metrics={k:v for k,v in metrics.items() if k not in {'accuracy','recall_macro','f1_macro','n_classification'}}
        score=metrics['f1_macro'] if task=='classification' else metrics['dice_patch_mean']
        if score is None:
            raise ValueError('Validation partition needs GMC/GMS masks')
        record={'epoch':epoch+1,'training_loss':total/len(train),**metrics}
        with (output/'history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record))
        if score>best:
            best=score
            torch.save({'state_dict':model.state_dict(),'config':config,'epoch':epoch+1,
                'classification_optimizer':cls_optimizer.state_dict(),'segmentation_optimizer':seg_optimizer.state_dict(),
                'scheduler':scheduler.state_dict()},output/'best.pt')
