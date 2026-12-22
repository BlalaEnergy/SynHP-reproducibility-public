# Explicit experiment variants

The author confirmed that models were switched manually by commenting and
uncommenting alternatives. A commented class is therefore a historical candidate,
not evidence that it was never used. The repository now represents these choices
as separate JSON configurations in `configs/experiments/`.

| Config | Classification | Segmentation | Constraint |
| --- | --- | --- | --- |
| vit | Standard attention + MLP blocks, linear head | Not evaluated | Off |
| vit_kan | KAN blocks and KAN head | Not evaluated | Off |
| vit_res | MLP blocks, linear head, extra block residual | Not evaluated | Off |
| vit_res_kan | KAN blocks/head, extra block residual | Not evaluated | Off |
| commented_vit_encoder_kan_linear_head | KAN blocks, linear head, extra residual | Not evaluated | Off |
| uct | Not evaluated | Attention_org + original CCA | Off |
| uct_ccsa | Not evaluated | Attention_org + CCSA | Off |
| uct_ecct | Not evaluated | CBAM_Attention_org + CCA | Off |
| uct_ccsa_ecct | Not evaluated | CBAM_Attention_org + CCSA | Off |
| joint_no_constraint | KAN blocks/head + extra residual | CBAM attention + CCSA | Off |
| joint_historical_hard | Same | Same | Original second-sigmoid and hard-threshold behavior |
| joint_corrected_soft | Same | Same | Differentiable soft template distance |

After supplying compatible anatomical model modules (see the README), run one
configuration explicitly:

```sh
python scripts/train.py --config configs/experiments/vit_res_kan.json
```

The exact extra residual is the supplied `MySequential` operation
`x = x + block(x)`. Since the block already contains internal residuals, it is
an additional outer residual, not a learnable lambda gate. No such gate appears
in the supplied implementation. The commented VisionTransformer class has a
linear head; if paired with the active KAN Block, it is the separate mixed
variant listed above, rather than automatically the full KAN-head model.

For CBAM ablation, the code selects the actual `Attention_org` implementation,
not merely an identity in place of CBAM. For CCSA ablation, it restores the
original CCA module. Thus it mirrors the author's manual module switches.

`source_weighted` segmentation loss preserves the active source's class-balanced
BCE and squared-denominator weighted Dice. `standard` remains an explicitly
different option. Template generation defaults to five training-only K-means
centroids (seed 42, n_init 10, max_iter 300); area-quantile exemplars remain an
optional alternative, never silently substituted.

The historical constraint mode is for auditing behavior. It does not propagate
gradients into the segmenter. Because its extra sigmoid is applied to
probabilities before a 0.5 threshold, its binary mask is all foreground; the
resulting template penalty is independent of the segmenter prediction. The soft
mode fixes this, but requires real-data reruns before attributing table results
to it. Joint training alone, without a functional coupling term or shared
parameters, does not make the networks exchange learned features.

These configs specify the planned model variants. They do not establish which historical
checkpoint produced each manuscript row. Single-task configs report only their
selected task's metrics and select checkpoints on validation macro F1 or Dice,
respectively. Inference should likewise use only the trained component.
