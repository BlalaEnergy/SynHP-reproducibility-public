"""Generate synthetic images for software checks only, never paper results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from synhp.manifest import FIELDS

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='data/demo');a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(42);rows=[];targets=[]
    for patient,split in enumerate(['train','train','train','val','test','test']):
        for label,name in enumerate(['GMO','GMC','GMS']):
            sid=f'synthetic_p{patient}_{name}'
            mask=np.zeros((32,32),dtype='uint8')
            if label: mask[4:20+label,7:19+label]=255
            image=rng.integers(0,100,(32,32,3),dtype='uint8')
            image[mask>0]=[145,90,40]
            Image.fromarray(image).save(root/(sid+'.png'))
            if label: Image.fromarray(mask).save(root/(sid+'_mask.png'))
            rows.append(dict(sample_id=sid,patient_id=f'synthetic_p{patient}',slide_id=f'synthetic_s{patient}',image=sid+'.png',
                mask=sid+'_mask.png' if label else '',label=name,split=split))
            targets.append((sid,float(label*10+patient)))
    with (root/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    with (root/'targets.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['sample_id','target']);w.writerows(targets)
    config=dict(manifest=str(root/'manifest.csv'),output='outputs/demo_training',device='cpu',seed=42,size=32,smoke_model=True,
        epochs=1,batch_size=3,classification_lr=0.001,segmentation_lr=0.0001,alpha=1.,beta=1.,gamma=1.,templates=str(root/'templates'))
    (root/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
