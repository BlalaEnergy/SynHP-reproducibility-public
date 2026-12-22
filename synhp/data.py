"""Paired image/mask transforms with explicit class semantics."""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .manifest import read_manifest, LABELS


class HEDataset(Dataset):
    def __init__(self, manifest, split, size=224, augment=False):
        self.root = Path(manifest).resolve().parent
        self.rows = [r for r in read_manifest(manifest) if r['split'] == split]
        if not self.rows:
            raise ValueError('No samples in split: ' + split)
        self.size, self.augment = size, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row['image']) as image_file:
            image = image_file.convert('RGB')
        original_size = image.size
        if row['mask']:
            path = self.root / row['mask']
            if path.suffix == '.npy':
                raw = np.load(path, allow_pickle=False)
            else:
                with Image.open(path) as mask_file:
                    raw = np.asarray(mask_file.convert('L'))
            if raw.ndim != 2 or raw.shape != (original_size[1], original_size[0]):
                raise ValueError('Mask/image shape mismatch for ' + row['sample_id'])
            if not np.isfinite(raw).all():
                raise ValueError('Non-finite mask')
            mask = Image.fromarray((raw > 0).astype('uint8') * 255)
        else:
            mask = Image.new('L', original_size)
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            turns = random.randrange(4)
            image, mask = image.rotate(90 * turns), mask.rotate(90 * turns)
        image = torch.from_numpy(np.asarray(image).copy().transpose(2, 0, 1)).float() / 255
        mask = torch.from_numpy((np.asarray(mask).copy() > 0).astype('float32')).unsqueeze(0)
        return image, torch.tensor(LABELS[row['label']]), mask, row['sample_id']
