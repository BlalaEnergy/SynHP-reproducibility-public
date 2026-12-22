"""Fit random forest on explicit partitions; do not infer cluster ranges."""
import argparse
import csv
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from synhp.metrics import regression_metrics
from synhp.manifest import file_hash

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config')
    p.add_argument('--features')
    p.add_argument('--targets',help='CSV columns: sample_id,target')
    p.add_argument('--output')
    p.add_argument('--columns')
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    config=json.loads(Path(a.config).read_text(encoding='utf-8')) if a.config else {}
    for key,default in [('features',None),('targets',None),('output',None),('columns','H1,H2,L1,L2'),('seed',42)]:
        if getattr(a,key) is None:setattr(a,key,config.get(key,default))
    if not all([a.features,a.targets,a.output]):p.error('Provide features, targets and output via config or arguments')
    with open(a.features,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    with open(a.targets,encoding='utf-8-sig',newline='') as f: targets=list(csv.DictReader(f))
    if not rows or not targets: raise ValueError('Empty input')
    if len({r['sample_id'] for r in rows})!=len(rows) or len({r['sample_id'] for r in targets})!=len(targets):
        raise ValueError('Duplicate sample ID')
    values={r['sample_id']:float(r['target']) for r in targets}
    if set(values)!={r['sample_id'] for r in rows}: raise ValueError('Features and targets must align exactly')
    groups={}
    for r in rows:
        if not r['patient_id'].strip() or r['split'] not in {'train','val','test'}: raise ValueError('Missing patient or invalid split')
        if groups.setdefault(r['patient_id'],r['split'])!=r['split']: raise ValueError('Patient crosses partitions')
    columns=a.columns.split(',')
    train=[r for r in rows if r['split']=='train'];test=[r for r in rows if r['split']=='test']
    if not train or len(test)<2: raise ValueError('Need training data and at least two test samples')
    def x(part):
        array=np.array([[float(r[k]) for k in columns] for r in part])
        if not np.isfinite(array).all(): raise ValueError('Nonfinite features')
        return array
    def y(part):
        array=np.array([values[r['sample_id']] for r in part])
        if not np.isfinite(array).all(): raise ValueError('Nonfinite targets')
        return array
    model=RandomForestRegressor(n_estimators=300,random_state=a.seed,n_jobs=1)
    model.fit(x(train),y(train));pred=model.predict(x(test))
    metrics=regression_metrics(y(test).tolist(),pred.tolist())
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    joblib.dump(model,out/'random_forest.joblib')
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding='utf-8')
    (out/'run.json').write_text(json.dumps({'seed':a.seed,'columns':columns,'parameters':model.get_params(),
        'features_sha256':file_hash(a.features),'targets_sha256':file_hash(a.targets),
        'scope':'two-stain feature baseline; not a verified small/large-cluster reproduction'},indent=2),encoding='utf-8')
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['sample_id','target','prediction'])
        w.writerows((r['sample_id'],values[r['sample_id']],float(v)) for r,v in zip(test,pred))
    print(metrics)
