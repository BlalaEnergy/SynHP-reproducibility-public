"""Regression checks for leakage prevention, paired data, and gradient flow."""
import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from synhp.manifest import FIELDS,read_manifest,split_patients
from synhp.metrics import regression_metrics
from synhp.losses import JointLoss
from synhp.data import HEDataset
from synhp.model import AnatomicalModel, source_architectures_available


class CoreTests(unittest.TestCase):
    def test_patient_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.csv'
            rows=[dict(sample_id='a',patient_id='patient',slide_id='s1',image='a.png',mask='',label='GMO',split='train'),
                  dict(sample_id='b',patient_id='patient',slide_id='s2',image='b.png',mask='',label='GMO',split='test')]
            with p.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
            with self.assertRaisesRegex(ValueError,'crosses partitions'):
                read_manifest(p,check_files=False)

    def test_patient_split_is_deterministic(self):
        rows=[dict(patient_id=str(i//2),sample_id=str(i)) for i in range(20)]
        first=split_patients(rows,42)
        self.assertEqual(first,split_patients(rows,42))
        for patient in {r['patient_id'] for r in first}:
            self.assertEqual(len({r['split'] for r in first if r['patient_id']==patient}),1)

    def test_constraint_has_gradients_in_both_predictions(self):
        torch.manual_seed(7)
        logits=torch.randn(2,3,requires_grad=True)
        raw=torch.randn(2,1,8,8,requires_grad=True)
        templates={1:torch.zeros(1,1,8,8),2:torch.ones(1,1,8,8)}
        criterion=JointLoss(templates,alpha=0,beta=0,gamma=1)
        loss,_=criterion(logits,raw.sigmoid(),torch.tensor([1,2]),torch.ones(2,1,8,8))
        loss.backward()
        self.assertGreater(float(logits.grad.abs().sum()),0)
        self.assertGreater(float(raw.grad.abs().sum()),0)

    def test_gmo_has_no_segmentation_supervision(self):
        raw=torch.randn(2,1,8,8,requires_grad=True)
        loss,parts=JointLoss()(torch.randn(2,3,requires_grad=True),raw.sigmoid(),torch.zeros(2,dtype=torch.long),torch.zeros(2,1,8,8))
        loss.backward()
        self.assertEqual(float(parts['segmentation']),0.)
        self.assertEqual(float(raw.grad.abs().sum()),0.)

    def test_historical_constraint_has_no_segmentation_gradient(self):
        logits=torch.randn(2,3,requires_grad=True)
        raw=torch.randn(2,1,8,8,requires_grad=True)
        loss,_=JointLoss({1:torch.ones(1,1,8,8),2:torch.ones(1,1,8,8)*0.5},
            alpha=0,beta=0,gamma=1,mode='historical_hard')(logits,raw.sigmoid(),torch.tensor([1,2]),torch.ones(2,1,8,8))
        loss.backward()
        self.assertGreater(float(logits.grad.abs().sum()),0)
        self.assertEqual(float(raw.grad.abs().sum()),0)

    @unittest.skipUnless(source_architectures_available(), 'Compatible external architecture modules are required')
    def test_explicit_ablation_variants(self):
        torch.set_num_threads(2)
        for options in [dict(use_kan=False,extra_residual=True,use_cbam=False,use_ccsa=False),
                        dict(use_kan=True,extra_residual=True,use_cbam=True,use_ccsa=False),
                        dict(kan_in_blocks=True,kan_in_head=False,use_cbam=False,use_ccsa=True,segmenter_normalization='symmetric')]:
            model=AnatomicalModel(32,True,**options)
            cls,seg=model(torch.rand(2,3,32,32))
            loss,_=JointLoss()(cls,seg,torch.tensor([1,2]),torch.ones_like(seg))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_absolute_tolerance_and_constant_target(self):
        metrics=regression_metrics([10,10],[20,31])
        self.assertEqual(metrics['tacc_10'],0.5)
        self.assertEqual(metrics['tacc_20'],0.5)
        self.assertIsNone(metrics['r2'])

    def test_image_mask_geometry_is_paired(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            mask=np.zeros((32,32),dtype='uint8');mask[3:19,6:22]=255
            Image.fromarray(np.repeat(mask[:,:,None],3,axis=2)).save(root/'image.png')
            Image.fromarray(mask).save(root/'mask.png')
            with (root/'manifest.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
                writer.writerow(dict(sample_id='x',patient_id='p',slide_id='s',image='image.png',mask='mask.png',label='GMC',split='train'))
            dataset=HEDataset(root/'manifest.csv','train',32,True)
            for _ in range(5):
                image,_,target,_=dataset[0]
                self.assertTrue(torch.equal(image[:1]>0.5,target>0.5))

    @unittest.skipUnless(source_architectures_available(), 'Compatible external architecture modules are required')
    def test_source_architecture_smoke(self):
        torch.set_num_threads(2)
        model=AnatomicalModel(32,smoke=True)
        logits,prob=model(torch.rand(2,3,32,32))
        self.assertEqual(tuple(logits.shape),(2,3))
        self.assertEqual(tuple(prob.shape),(2,1,32,32))
        self.assertTrue(bool(((prob>=0)&(prob<=1)).all()))
        loss,_=JointLoss()(logits,prob,torch.tensor([1,2]),torch.ones_like(prob))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__=='__main__':
    unittest.main()
