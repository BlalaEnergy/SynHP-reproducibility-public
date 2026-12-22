"""Select deterministic representative masks from the training partition only."""
import argparse
import json
from pathlib import Path
import numpy as np
from synhp.data import HEDataset
from synhp.manifest import file_hash

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--count', type=int, default=5)
    p.add_argument('--method',choices=['kmeans','area_quantile'],default='kmeans')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.count < 1:
        raise ValueError('Template count must be positive')
    dataset=HEDataset(a.manifest,'train',a.size,False)
    output=Path(a.output); output.mkdir(parents=True,exist_ok=False)
    provenance={'manifest_sha256':file_hash(a.manifest),'selection':a.method,'seed':a.seed,'size':a.size,'samples':{}}
    for label,name in [(1,'GMC'),(2,'GMS')]:
        candidates=[]
        for i,row in enumerate(dataset.rows):
            if row['label']==name:
                _,_,mask,sample=dataset[i]
                candidates.append((float(mask.sum()),sample,mask.numpy()))
        if not candidates:
            raise ValueError('No training masks for '+name)
        candidates.sort(key=lambda x:(x[0],x[1]))
        if a.method=='kmeans':
            from sklearn.cluster import KMeans
            if len(candidates)<a.count:
                raise ValueError('Too few training samples for requested cluster count')
            values=np.stack([x[2] for x in candidates])
            centers=KMeans(n_clusters=a.count,random_state=a.seed,n_init=10,max_iter=300).fit(values.reshape(len(values),-1)).cluster_centers_
            np.save(output/(name+'.npy'),np.clip(centers.reshape(a.count,1,a.size,a.size),0,1))
            provenance['samples'][name]=[x[1] for x in candidates]
        else:
            selected=sorted(set(np.linspace(0,len(candidates)-1,min(a.count,len(candidates))).astype(int)))
            np.save(output/(name+'.npy'),np.stack([candidates[i][2] for i in selected]))
            provenance['samples'][name]=[candidates[i][1] for i in selected]
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
