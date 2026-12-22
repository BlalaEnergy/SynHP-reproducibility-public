# SynHP research code

Source code and experiment configurations accompanying **SynHP: Anatomy-Guided Helicobacter pylori Quantification in Paired Histopathology**.

This release includes the data manifest and preprocessing interface, paired image/mask transformations, template generation, the joint objective, classification and segmentation evaluation routines, HSV feature extraction, random forest regression, model integration interfaces, experiment configurations and synthetic examples. Neural training and inference require separately obtained compatible ViT and UCTransNet-derived anatomical network implementations.

The clinical images, annotations and checkpoints are subject to data-sharing restrictions. Synthetic inputs demonstrate software operation. Reproduction of the clinical performance tables requires the original data, model implementations and historical experimental settings.

## Install and run the public workflow

Use Python 3.10 or later and install a PyTorch build appropriate to your operating system. From the repository root:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/smoke_pipeline.py --output outputs/example_software_check
```

The default software check creates synthetic patches, validates the manifest, generates training-only templates, extracts HSV features, and fits and evaluates the regression model. Neural architecture tests are run once the compatible external model components have been supplied.

## Method and experiment documentation

- [Algorithm specification](docs/METHODS.md)
- [Classification, segmentation and joint ablation configurations](docs/EXPERIMENT_VARIANTS.md)
- [Software validation](docs/VALIDATION.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## Anatomical model interfaces

The composition adapter is `synhp/model.py`. The neural training and inference commands require compatible implementations of the following modules in `synhp/models/`:

| Module | Interface |
| --- | --- |
| `vit.py` | `VisionTransformer`, `Mlp`, `MySequential` with the configured classification-block and head interfaces |
| `uct.py` | `UCTransNet`, `CCA` with the multiscale encoder/decoder and skip-attention interfaces |
| `CTrans.py` | `Attention_org` and compatible channel-transformer components |

Related original projects are [timm](https://github.com/huggingface/pytorch-image-models) and [UCTransNet](https://github.com/McGregorWwww/UCTransNet). The ablation settings require the compatible SynHP-specific KAN, CBAM and CCSA integration described in the method documents. See `model.py` for the constructor, output and component requirements. The corresponding models have distinct parameters and process the same HE patch.

After supplying the compatible model components and local data, use the configured training and inference entry points:

```sh
python scripts/train.py --config configs/experiments/joint_corrected_soft.json
python scripts/evaluate.py --checkpoint outputs/joint_corrected_soft/best.pt --manifest data/manifest.csv --output outputs/test_evaluation
python scripts/predict.py --checkpoint outputs/joint_corrected_soft/best.pt --images data/he_patches --output outputs/predictions
```

The optional `--with-architectures` flag to `scripts/smoke_pipeline.py` runs the neural training, evaluation and inference software checks after supplying the compatible model components.

## Data and count regression

The HE and IHC dataset adapter uses CSV manifests with the fields:

`sample_id,patient_id,slide_id,image,mask,label,split`

Image and mask paths are relative to the manifest directory. Labels are GMO, GMC and GMS; the training, validation and test partitions are explicitly specified. `scripts/make_demo.py` illustrates the contract using generated images.

```sh
python scripts/templates.py --manifest data/manifest.csv --output data/templates
python scripts/extract_hsv.py --manifest data/ihc_manifest.csv --config configs/hsv.json --output outputs/ihc_features.csv
python scripts/regression.py --config configs/regression/separated_features.json
python scripts/regression.py --config configs/regression/pooled_features.json
```

The regression target is the regional bacterial count and the features distinguish brown and dark staining. `scripts/evaluate_external.py` evaluates aligned frozen predictions. The optional `scripts/register.py` uses a separately installed [DeeperHistReg](https://github.com/MWod/DeeperHistReg) package.
