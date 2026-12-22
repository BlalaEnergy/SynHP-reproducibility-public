"""Composition interface for separately supplied anatomical architectures."""
from importlib.util import find_spec
import torch.nn as nn
from ml_collections import ConfigDict


def source_architectures_available():
    return all(find_spec(f'{__package__}.models.{name}') is not None
               for name in ('vit', 'uct', 'CTrans'))


def uct_config(smoke=False):
    c = ConfigDict()
    c.base_channel = 16 if smoke else 64
    c.KV_size = c.base_channel * 15
    c.expand_ratio = 4
    c.patch_sizes = [16, 8, 4, 2]
    c.n_classes = 1
    c.transformer = ConfigDict(dict(num_heads=4, num_layers=1 if smoke else 4,
        embeddings_dropout_rate=0.1, attention_dropout_rate=0.1, dropout_rate=0.0))
    return c


class AnatomicalModel(nn.Module):
    def __init__(self, size=224, smoke=False, use_kan=True, extra_residual=False,
                 use_cbam=True, use_ccsa=True, kan_in_blocks=None,kan_in_head=None,
                 segmenter_normalization='unit'):
        super().__init__()
        if not source_architectures_available():
            raise RuntimeError('Compatible anatomical architecture modules are required. See README.md, Anatomical model interfaces.')
        from .models.vit import VisionTransformer, Mlp, MySequential
        from .models.uct import UCTransNet, CCA
        from .models.CTrans import Attention_org
        if segmenter_normalization not in {'unit','symmetric'}:
            raise ValueError('Unknown segmenter normalization')
        self.segmenter_normalization=segmenter_normalization
        self.classifier = VisionTransformer(img_size=size, patch_size=16, num_classes=3,
            embed_dim=32 if smoke else 768, depth=1 if smoke else 12,
            num_heads=4 if smoke else 12, representation_size=None)
        self.segmenter = UCTransNet(uct_config(smoke), img_size=size, n_channels=3, n_classes=1)
        if not (use_kan if kan_in_blocks is None else kan_in_blocks):
            for block in self.classifier.blocks:
                dim=block.norm2.normalized_shape[0]
                block.kan=Mlp(in_features=dim,hidden_features=dim*4)
        if not (use_kan if kan_in_head is None else kan_in_head):
            self.classifier.head=nn.Linear(self.classifier.num_features,3)
        if extra_residual:
            # Exact extra residual from the supplied commented MySequential variant.
            # Each block already has internal residuals; this adds one more x.
            self.classifier.blocks=MySequential(*list(self.classifier.blocks.children()))
        if not use_cbam:
            c=uct_config(smoke)
            channels=[c.base_channel*(2**i) for i in range(4)]
            for block in self.segmenter.mtc.encoder.layer:
                block.channel_attn=Attention_org(c,False,channels)
        if not use_ccsa:
            for up in [self.segmenter.up1,self.segmenter.up2,self.segmenter.up3,self.segmenter.up4]:
                old=up.coatt
                up.coatt=CCA(F_g=old.conv_g.in_channels,F_x=old.conv_x.in_channels)

    def forward(self, image):
        # The segmenter already returns sigmoid probabilities.
        segmenter_input=(image-0.5)/0.5 if self.segmenter_normalization=='symmetric' else image
        return self.classifier((image - 0.5) / 0.5), self.segmenter(segmenter_input)


def model_from_config(config):
    return AnatomicalModel(config['size'],config.get('smoke_model',False),
                           **config.get('model_options',{}))
