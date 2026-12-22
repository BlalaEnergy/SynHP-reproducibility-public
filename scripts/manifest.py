"""Validate manifests or create a new split explicitly at patient level."""
import argparse
import csv
from pathlib import Path
from synhp.manifest import read_manifest, split_patients, FIELDS

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest')
    p.add_argument('--split-output')
    p.add_argument('--seed', type=int, default=42)
    a=p.parse_args()
    rows=read_manifest(a.manifest)
    if a.split_output:
        dest=Path(a.split_output).resolve()
        if dest.parent != Path(a.manifest).resolve().parent:
            raise ValueError('Keep split manifests beside the original so relative paths remain valid')
        rows=split_patients(rows, seed=a.seed)
        with dest.open('x', newline='', encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print({s:sum(r['split']==s for r in rows) for s in ['train','val','test','unassigned']})
