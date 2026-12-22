"""Predict classes and foreground masks for ordinary HE patch images."""
import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from synhp.model import model_from_config, source_architectures_available

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--images',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if not source_architectures_available():
        p.error('Compatible anatomical architecture modules are required; see README.md.')
    torch.set_num_threads(4)
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    c=checkpoint['config'];model=model_from_config(c).to(a.device)
    model.load_state_dict(checkpoint['state_dict'],strict=True);model.eval()
    files=sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.tif','.tiff'})
    if not files: raise ValueError('No patch images found')
    output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
    with (output/'classification.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['filename','predicted_label','p_GMO','p_GMC','p_GMS','mask_file'])
        with torch.no_grad():
            for i,path in enumerate(files):
                with Image.open(path) as file:
                    original=file.convert('RGB');size=original.size
                    image=original.resize((c['size'],c['size']),Image.Resampling.BILINEAR)
                tensor=torch.from_numpy(np.asarray(image).copy().transpose(2,0,1)).float().unsqueeze(0).to(a.device)/255
                logits,probabilities=model(tensor)
                cls=logits.softmax(1)[0].cpu().tolist()
                mask=Image.fromarray((probabilities[0,0].cpu().numpy()>=0.5).astype('uint8')*255)
                mask_name=f'{i:06d}_mask.png'
                mask.resize(size,Image.Resampling.NEAREST).save(output/mask_name)
                writer.writerow([path.name,['GMO','GMC','GMS'][int(logits.argmax(1))],*cls,mask_name])
