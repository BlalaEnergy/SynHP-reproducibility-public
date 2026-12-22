"""Portable version of the supplied two-stain HSV feature extraction."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from synhp.manifest import read_manifest

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True,help='IHC-specific manifest with patient IDs and frozen splits')
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    c=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    rows=read_manifest(a.manifest)
    root=Path(a.manifest).resolve().parent
    fields=['sample_id','patient_id','split','H1','H2','L1','L2','H2_H1','L2_L1','H2_L2','H1_L1','Total_H','Total_L']
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            image=cv2.imread(str(root/row['image']))
            if image is None:
                raise ValueError('Unreadable image '+row['sample_id'])
            hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            values=[]
            for name in ['brown','dark']:
                lower,upper=c[name]['lower'],c[name]['upper']
                if not all(0<=v<=179 for v in [lower[0],upper[0]]):
                    raise ValueError('OpenCV hue must be in [0,179]')
                mask=cv2.inRange(hsv,np.array(lower,dtype='uint8'),np.array(upper,dtype='uint8'))>0
                values.append((float(hsv[:,:,0][mask].sum()),int(mask.sum())))
            (h1,l1),(h2,l2)=values
            result=dict(sample_id=row['sample_id'],patient_id=row['patient_id'],split=row['split'],H1=h1,H2=h2,L1=l1,L2=l2,
                H2_H1=h2/h1 if h1 else 0.,L2_L1=l2/l1 if l1 else 0.,H2_L2=h2/l2 if l2 else 0.,H1_L1=h1/l1 if l1 else 0.,
                Total_H=h1+h2,Total_L=l1+l2)
            writer.writerow(result)
