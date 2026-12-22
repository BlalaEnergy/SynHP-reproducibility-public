"""Validate explicit patient-grouped image manifests without ML dependencies."""
import csv
import hashlib
import random
from pathlib import Path

FIELDS = ['sample_id', 'patient_id', 'slide_id', 'image', 'mask', 'label', 'split']
LABELS = {'GMO': 0, 'GMC': 1, 'GMS': 2}


def read_manifest(path, check_files=True):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError('Required columns: ' + ','.join(FIELDS))
        rows = list(reader)
    if not rows:
        raise ValueError('Manifest must not be empty')
    seen, groups, slides, files, masks = set(), {}, {}, {}, {}
    for row in rows:
        if any(not row[k].strip() for k in ['sample_id', 'patient_id', 'slide_id', 'image']):
            raise ValueError('Empty identifier or image path')
        if row['sample_id'] in seen:
            raise ValueError('Duplicate sample_id: ' + row['sample_id'])
        seen.add(row['sample_id'])
        if row['label'] not in LABELS:
            raise ValueError('Invalid label: ' + row['label'])
        if row['split'] not in {'train', 'val', 'test', 'unassigned'}:
            raise ValueError('Invalid split')
        for key, registry in [('patient_id', groups), ('slide_id', slides)]:
            previous = registry.setdefault(row[key], row['split'])
            if previous != row['split']:
                raise ValueError(key + ' crosses partitions: ' + row[key])
        for key in ['image', 'mask']:
            if row[key]:
                p = Path(row[key])
                if p.is_absolute() or '..' in p.parts:
                    raise ValueError('Use portable paths beneath the manifest directory')
                p = (path.parent / p).resolve()
                if path.parent not in p.parents:
                    raise ValueError('Path escapes manifest directory')
                if check_files and not p.is_file():
                    raise FileNotFoundError(p)
                if key == 'image':
                    if p in files:
                        raise ValueError('Image reused under multiple sample IDs')
                    files[p] = row['sample_id']
                else:
                    if p in masks:
                        raise ValueError('Mask reused under multiple sample IDs')
                    masks[p] = row['sample_id']
        if row['label'] != 'GMO' and not row['mask']:
            raise ValueError('Missing foreground segmentation mask')
    return rows


def split_patients(rows, seed=42, val_fraction=0.2, test_fraction=0.2):
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError('Invalid split fractions')
    patients = sorted({r['patient_id'] for r in rows})
    if len(patients) < 3:
        raise ValueError('At least three patients are needed')
    random.Random(seed).shuffle(patients)
    ntest = max(1, int(len(patients) * test_fraction))
    nval = max(1, int(len(patients) * val_fraction))
    if ntest + nval >= len(patients):
        raise ValueError('No training patients left')
    assignment = {p: 'test' if i < ntest else 'val' if i < ntest + nval else 'train'
                  for i, p in enumerate(patients)}
    return [dict(r, split=assignment[r['patient_id']]) for r in rows]


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
