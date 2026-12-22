# Algorithm specification

This document specifies the anatomical models and the accompanying publicly
available data-processing, loss, evaluation and regression code, ablation
configurations and synthetic examples. The anatomical network interfaces are in
`synhp/model.py` and require separately supplied compatible model implementations.
The clinical dataset is subject to access restrictions. Synthetic inputs support
software-operation checks.

## Anatomical analysis

Input is a batch of RGB HE patches with shape B x 3 x H x W. The dataset adapter
provides class labels (GMO=0, GMC=1, GMS=2) and binary masks for GMC/GMS. The
configured network size is 224 by 224 for real-data settings; small models are
explicitly marked as software smoke tests.

```mermaid
flowchart LR
    X[HE patch] --> C[ViT classifier]
    X --> S[UCTransNet-derived segmenter]
    C --> P[Three class probabilities]
    S --> M[Foreground probability mask]
    P --> L[Template consistency objective]
    M --> L
    T[Training-only templates] --> L
```

The networks have separate parameters. Sharing an input patch and optimizing a
combined loss is not a shared backbone. There is no forward connection that
feeds classifier features or predicted labels into the segmenter in this code.

## Classification components

Standard blocks apply residual self-attention and an MLP. The KAN option replaces
the block MLP and the classifier head with KAN modules. Separate head and block
switches support the commented historical mixed variant with KAN blocks and a
linear head. Classification output is three unnormalized logits; cross entropy
uses these directly.

The additional outer residual is exactly `x = x + block(x)` from MySequential.
The block already includes its internal residual operations. There is no learned
lambda gate in this implementation.

## Segmentation components

The convolutional encoder produces four feature scales. A channel transformer
combines their information. The ECCT option selects CBAM_Attention_org, which
applies CBAM after attention outputs; the baseline selects Attention_org.
The decoder selects either the original CCA or the modified CCSA operation.
CCSA uses local pooling, convolutions, interpolation and multiplication with the
skip feature before decoder fusion. Its modulation map is not sigmoid gated.

The final single-channel output is already a sigmoid probability map. Losses
consume this probability once, and standard evaluation thresholds it directly at
0.5. A second sigmoid must not be inserted into that evaluation path.

## Joint objective and templates

The objective is `alpha * CE + beta * segmentation_loss + gamma * constraint`.
Only reference GMC/GMS patches contribute segmentation supervision and template
consistency. GMO still contributes classification supervision.

The source-weighted segmentation objective combines class-balanced BCE and the
source squared-denominator Dice loss. The alternative standard BCE/Dice formula
is explicitly selectable; it is not silently substituted for the source loss.

Templates are generated from the training partition only. Default K-means uses
five centroids per class, seed 42, n_init 10 and max_iter 300. For soft predicted
mask S and template T, the corrected distance is

`d(S,T) = 1 - (2 sum(S*T) + eps) / (sum(S) + sum(T) + eps)`.

Take the minimum distance within each class's template set and weight the class
distances by classifier softmax probabilities. This permits gradients into both
predictions. Exact weights and input normalization are stored in each config.

Historical hard mode deliberately retains the original second sigmoid and hard
threshold for comparison. That operation yields an all-foreground template
comparison mask and no constraint gradient into the segmenter. It is documented
as historical behavior, not claimed to implement bidirectional coupling. Corrected
soft mode changes the algorithm and needs fresh real-data results before being
assigned the old manuscript scores.

## Quantification features

On the corresponding registered IHC region, HSV thresholds separate brown and
dark staining. The author interprets these as smaller/less-overlapping versus
densely overlapping bacterial clusters. Features are hue sums H1/H2, pixel
counts L1/L2 and four ratios. Undefined ratios are assigned zero.

- Separated feature comparison: H1,H2,L1,L2,H2_H1,L2_L1,H2_L2,H1_L1.
- Pooled feature comparison: Total_H=H1+H2 and Total_L=L1+L2. The configured hue
  ranges are disjoint, so this pooling does not double-count pixels.
- Regression target: bacterial count in the corresponding image region.

The implemented random forest predicts a point count. The author's additional
large-cluster interval-estimation idea has no recovered interval boundaries or
point-conversion rule yet. No interval algorithm or clinical validation is
invented for that unresolved component.

## Evaluation interface

Classification reports accuracy and macro recall/F1. Segmentation reports
patch-mean foreground Dice/IoU on GMC/GMS reference patches. Regression reports
RMSE, R2 and absolute-count tolerances of 10 and 20. Independent-cohort evaluation
loads frozen predictions and aligns them to reference labels by sample ID; it
does not fit another model.

The private clinical pipeline must still specify its preprocessing, partition
strategy, model selection and evaluation protocol in the manuscript. A public
repository can describe those procedures without disclosing patient records or
clinical images. The optional WSI registration adapter is not a claim that the
entire coordinate-transfer pipeline has been validated here.
