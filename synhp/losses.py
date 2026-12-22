"""Corrected soft constraint; this changes historical optimization behavior."""
import torch
from torch import nn
from torch.nn import functional as F


def soft_distance(pred, templates):
    # pred: B,1,H,W; templates: K,1,H,W. No threshold or second sigmoid.
    p, t = pred.flatten(1), templates.flatten(1)
    intersection = p @ t.T
    dice = (2 * intersection + 1e-6) / (p.sum(1, keepdim=True) + t.sum(1)[None, :] + 1e-6)
    return (1 - dice).min(dim=1).values


def historical_distance(pred, templates):
    # Preserve the supplied operation for audit, not as a differentiable loss.
    p=(pred.sigmoid()>=0.5).float().flatten(1)
    t=(templates>0).float().flatten(1)
    return (1-(2*(p@t.T))/(p.sum(1,keepdim=True)+t.sum(1)[None,:]+1e-8)).min(1).values


def source_segmentation_loss(p,y):
    # Match active utils.py: class-balanced BCE and weighted squared-denominator Dice.
    pixel=F.binary_cross_entropy(p,y,reduction='none')
    pos=(y>0.5).float();neg=(y<0.5).float()
    bce=(0.5*pos*pixel/(pos.sum()+1e-12)+0.5*neg*pixel/(neg.sum()+1e-12)).sum()
    wp,wy=(0.5*p).flatten(1),(0.5*y).flatten(1)
    dice=(1-(2*(wp*wy).sum(1)+1e-5)/(wp.square().sum(1)+wy.square().sum(1)+1e-5)).mean()
    return 0.5*bce+0.5*dice


class JointLoss(nn.Module):
    def __init__(self, templates=None, alpha=1., beta=1., gamma=0., mode='soft',segmentation_loss='source_weighted'):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        if mode not in {'soft','historical_hard'}:
            raise ValueError('Unknown constraint mode')
        if segmentation_loss not in {'source_weighted','standard'}:
            raise ValueError('Unknown segmentation loss')
        self.mode,self.segmentation_loss=mode,segmentation_loss
        if gamma < 0 or alpha < 0 or beta < 0:
            raise ValueError('Loss weights must be nonnegative')
        if gamma > 0 and (templates is None or set(templates) != {1, 2}):
            raise ValueError('Positive gamma requires both GMC and GMS training-only templates')
        for label, values in (templates or {}).items():
            values = torch.as_tensor(values).float()
            if values.ndim != 4 or values.shape[0] == 0 or values.shape[1] != 1:
                raise ValueError('Templates must have shape K,1,H,W')
            if not torch.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError('Template values must be finite probabilities')
            self.register_buffer('templates_' + str(label), values)

    def forward(self, cls_logits, probabilities, labels, masks):
        cls = F.cross_entropy(cls_logits, labels)
        selected = labels != 0
        zero = probabilities.sum() * 0
        seg, constraint = zero, zero
        if selected.any():
            p, y = probabilities[selected], masks[selected]
            if p.shape != y.shape:
                raise ValueError('Prediction and mask shapes differ')
            bce = F.binary_cross_entropy(p.clamp(1e-6, 1-1e-6), y)
            dice = 1 - ((2*(p*y).flatten(1).sum(1)+1e-6) /
                        (p.flatten(1).sum(1)+y.flatten(1).sum(1)+1e-6)).mean()
            seg = source_segmentation_loss(p,y) if self.segmentation_loss=='source_weighted' else 0.5*bce+0.5*dice
            if self.gamma:
                distance=soft_distance if self.mode=='soft' else historical_distance
                distances = torch.stack([distance(p, torch.zeros_like(p[:1])),
                    distance(p, self.templates_1), distance(p, self.templates_2)], dim=1)
                constraint = (cls_logits[selected].softmax(1) * distances).sum(1).mean()
        total = self.alpha*cls + self.beta*seg + self.gamma*constraint
        return total, {'classification': cls.detach(), 'segmentation': seg.detach(), 'constraint': constraint.detach()}
