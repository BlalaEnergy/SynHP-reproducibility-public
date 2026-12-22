"""Evaluation with one sigmoid in the network and explicit averaging."""
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from .metrics import classification_metrics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    truth,pred,dices,ious,records=[],[],[],[],[]
    for images,labels,masks,ids in loader:
        logits,probabilities=model(images.to(device))
        predictions=logits.argmax(1).cpu()
        binary=(probabilities.cpu()>=0.5)
        for i,sample in enumerate(ids):
            y=int(labels[i]); yh=int(predictions[i]); truth.append(y);pred.append(yh)
            row={'sample_id':sample,'label':y,'prediction':yh,'dice':'','iou':''}
            if y != 0:
                target=masks[i]>0.5
                intersection=int((binary[i]&target).sum())
                size=int(binary[i].sum()+target.sum())
                union=int((binary[i]|target).sum())
                dice=2*intersection/size if size else 1.
                iou=intersection/union if union else 1.
                dices.append(dice);ious.append(iou)
                row.update(dice=dice,iou=iou)
            records.append(row)
    metrics=classification_metrics(truth,pred)
    metrics.update(dice_patch_mean=sum(dices)/len(dices) if dices else None,
        iou_patch_mean=sum(ious)/len(ious) if ious else None,n_classification=len(truth),n_segmentation=len(dices))
    return metrics,records


def write_evaluation(output,metrics,records):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding='utf-8')
    with (output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
