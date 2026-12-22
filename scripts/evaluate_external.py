"""Evaluate frozen predictions by explicit ID alignment, without fitting a model."""
import argparse
import csv
import json
from pathlib import Path
from synhp.metrics import regression_metrics
from synhp.manifest import file_hash

def read_values(path,id_column,value_column):
    with open(path,encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    result={}
    for row in rows:
        key=row[id_column]
        if key in result:raise ValueError('Duplicate ID in input')
        result[key]=float(row[value_column])
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--targets',required=True);p.add_argument('--predictions',required=True);p.add_argument('--output',required=True)
    p.add_argument('--target-id',default='Name');p.add_argument('--target-column',default='num')
    p.add_argument('--prediction-id',default='filename');p.add_argument('--prediction-column',default='predicted_num')
    p.add_argument('--round-counts',action='store_true')
    a=p.parse_args()
    target=read_values(a.targets,a.target_id,a.target_column)
    pred=read_values(a.predictions,a.prediction_id,a.prediction_column)
    if set(target)!=set(pred):raise ValueError('Target/prediction IDs must match exactly')
    ids=sorted(target)
    estimates=[round(pred[k]) if a.round_counts else pred[k] for k in ids]
    report=dict(regression_metrics([target[k] for k in ids],estimates),n=len(ids),round_counts=a.round_counts,
        targets_sha256=file_hash(a.targets),predictions_sha256=file_hash(a.predictions),scope='frozen prediction evaluation only; no model fit')
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
