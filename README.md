# CT foundation models for survival prediction in lung cancer: a benchmark protocol

Code to test whether pretrained CT encoders carry prognostic information beyond clinical variables, tumour volume and
radiomics in non-small cell lung cancer. Models are developed on LUNG1 (NSCLC-Radiomics) and applied unchanged to
NSCLC-Radiogenomics. Both cohorts are public.

| Question | Folder |
|---|---|
| RQ1. Do frozen foundation models carry prognostic information, and does it add to what is already known? | `rq1/` |
| RQ2. Does further training on the cohort improve on the frozen representations, and does the advantage of foundation models grow as training patients become fewer? | `rq2/` |
| RQ3. Do foundation models maintain their survival discrimination when the tumour is hidden inside the encoder? | `rq3/` |
| RQ4. Do discrimination, incremental clinical value and calibration transfer to an external cohort? | `rq4/` |

The main metric is Uno's C at 36 months, averaged over five locked outer folds (`configs/lung1_folds.csv`). Comparisons
are paired, with bootstrap intervals, Holm adjustment within families and an equivalence margin of 0.03.

## Models

| Key | Model |
|---|---|
| `colipri`, `tangerine`, `radjepa`, `ctclip`, `dinov3` | Frozen encoder: L2 Cox model on the full global vector |
| `stage_volume` | Overall stage and GTV volume |
| `C1` | Clinical+Volume |
| `radiomics` | 107 PyRadiomics features of the GTV |
| `C2` | Clinical+Volume+Radiomics |
| `pai`, `hosny` | Tumour-centred networks |
| `C3-<encoder>`, `C4-<encoder>`, `SV-<encoder>` | Encoder added to `C1`, `C2` or `stage_volume` |

## 1. Install

Linux, Python 3.10 and an NVIDIA GPU. Four environments are needed because some dependencies conflict.

```bash
python3.10 -m venv .venv
PYTHON=.venv/bin/python bash requirements/install_main.sh

for name in dinov3 lungmask totalsegmentator; do
  python3.10 -m venv .venv-$name
  .venv-$name/bin/pip install -r requirements/$name.txt
done
```

Run every command from the root of the repository, in the main environment unless stated otherwise. `data/`, `external/`
and `outputs/` are created in the repository, or in the folder given by the environment variable `CTFM_WORKDIR`.

Check the installation with `.venv/bin/python -m pytest tests`.

## 2. Download

**Images and clinical data**, from The Cancer Imaging Archive:

| Collection | DICOM | Clinical table |
|---|---|---|
| [NSCLC-Radiomics](https://www.cancerimagingarchive.net/collection/nsclc-radiomics/) | `data/dicom/lung1/`, with the `metadata.csv` of the download | `data/clinical/NSCLC_Radiomics_Lung1.clinical-version3-Oct_2019.csv` |
| [NSCLC-Radiogenomics](https://www.cancerimagingarchive.net/collection/nsclc-radiogenomics/) | `data/dicom/radiogenomics/` | `data/clinical/NSCLCR01Radiogenomic_DATA_LABELS_2018-05-22_1500-shifted.csv` |

Other locations can be given with `--metadata`, `--dicom-root` and `--clinical`.

**Encoders and networks.** No weights or third-party code are included here; each has its own licence.

| Model | Source | Place in |
|---|---|---|
| COLIPRI | weights: [microsoft/colipri](https://huggingface.co/microsoft/colipri) | `external/colipri/model.safetensors` |
| TANGERINE | code: [3D-MAE-MedImaging](https://github.com/niccolo246/3D-MAE-MedImaging), commit `5bc575f`; weights: link in its README | `external/tangerine/`, weights as `tangerine.pth` |
| Rad-JEPA-3D | code: [RadJepa](https://github.com/huyquoctrinh/RadJepa), commit `a8eb575`; weights: [Rad-Jepa-3D](https://huggingface.co/huyquoctrinh/Rad-Jepa-3D) | `external/RadJepa/`; `external/Rad-Jepa-3D-hf/` |
| CT-CLIP | code: [CT-CLIP](https://github.com/ibrahimethemhamamci/CT-CLIP), commit `a2a155c`; weights: `CT-CLIP_v2.pt` in [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) (access on request) | `external/ctclip/repo/`; `external/ctclip/CT-CLIP_v2.pt` |
| DINOv3 | [dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) (access on request) | `external/dinov3-vitb16-pretrain-lvd1689m/` |
| Pai et al. | [foundation-cancer-image-biomarker](https://github.com/AIM-Harvard/foundation-cancer-image-biomarker), commit `1f1c0c8`; weights: link in its README | `external/pai_fmcib/repo/`; `external/pai_fmcib/weights/model_weights.torch` |
| Hosny et al. | [deep-prognosis](https://github.com/modelhub-ai/deep-prognosis), commit `38e46d8` | `external/hosny_deep_prognosis/repo/` |

CT-CLIP is released under CC BY-NC-SA 4.0 (non-commercial use). The MIT licence of this repository covers only the code
in this repository.

## 3. Run

Steps are listed in order. Every module explains its inputs and outputs in its first lines, also shown by `--help`.
`<encoder>` is one of the five encoder keys. Commands with `--model dinov3` run in `.venv-dinov3`.

### Data

```bash
python -m data_prep.lung1_cohort
python -m data_prep.lung1_gtv_volume
python -m data_prep.lung1_preprocess              # .venv-lungmask
python -m data_prep.radiogenomics_cohort
python -m data_prep.radiogenomics_preprocess      # .venv-lungmask
```

### Features

```bash
# for --cohort lung1 and --cohort radiogenomics
python -m features.encoders --model <encoder> --cohort <cohort>
python -m features.tumour_networks --cohort <cohort>
python -m features.radiomics --cohort <cohort>
python -m features.encoder_inputs --model <encoder> --cohort <cohort>   # RQ3, LoRA and partial fine-tuning
# LUNG1 only
python -m features.tokens --model <encoder>                             # RQ3 and survival query adapter
```

### RQ1

```bash
python -m rq1.frozen_linear
python -m rq1.references
python -m rq1.combined_models
python -m rq1.comparisons
python -m rq1.components                          # 16 and 32 principal components
python -m rq1.stage3_subgroup
```

### RQ2

```bash
python -m rq2.label_budget
# --method mlp for the encoders, pai and hosny; --method sqa for the encoders
python -m rq2.train_heads --stage inner --method mlp --model <model>
python -m rq2.select_heads                        # after all the inner runs
python -m rq2.train_heads --stage final --method mlp --model <model>
python -m rq2.train_adaptation --method lora --model <encoder>          # and --method partial
python -m rq2.trainable_comparisons               # after all the models above
```

`configs/adaptation.json` holds the LoRA and partial fine-tuning configuration used in the paper. To use another one,
edit the file or pass your own with `--config`.

### RQ3

```bash
python -m rq3.structure_masks
python -m rq3.segment_organs                      # .venv-totalsegmentator
python -m rq3.organ_dice
python -m rq3.control_masks
python -m rq3.region_weights
python -m rq3.hidden_tokens
python -m rq3.masked_embeddings --model <encoder>
python -m rq3.regional_cox
python -m rq3.masking_cox
python -m rq3.masking_no_refit
python -m rq3.probing
```

### RQ4

```bash
python -m rq4.freeze_models
python -m rq4.external_validation --stage predict
python -m rq4.external_validation --stage evaluate
python -m rq4.components                          # 16 and 32 principal components
python -m rq4.calibration
python -m rq4.risk_groups
python -m rq4.risk_split                          # exploratory: risk by principal components
# for --stage train, predict and evaluate, in this order
python -m rq4.lora_external --model <encoder> --stage <stage>
```

## 4. Results

Every step writes its numbers to `outputs/`, as CSV or JSON files:

| Result | File in `outputs/` | Computed by |
|---|---|---|
| RQ1, all models and comparisons | `rq1/comparisons/{summary,tests}.csv` | `rq1.comparisons` |
| Principal components | `rq1/components/` and `rq4/components/`, `{summary,tests}.csv` | `rq1.components`, `rq4.components` |
| Stage III | `rq1/stage3_subgroup/{summary,tests}.csv` | `rq1.stage3_subgroup` |
| RQ2, label budget | `rq2/label_budget/{summary,tests}.csv` | `rq2.label_budget` |
| RQ2, trainable models | `rq2/trainable_comparisons.csv` | `rq2.trainable_comparisons` |
| RQ3, regional pooling and organs | `rq3/regional_cox/*_{summary,differences}.csv` | `rq3.regional_cox` |
| RQ3, native-token masking | `rq3/masking_cox/<analysis>/{summary,differences}.csv` | `rq3.masking_cox` |
| RQ3, masking without refitting | `rq3/masking_no_refit/{summary,differences}.csv` | `rq3.masking_no_refit` |
| RQ3, decoding of clinical variables | `rq3/probing/summary.csv` | `rq3.probing` |
| RQ4, external evaluation | `rq4/external/results.json` | `rq4.external_validation` |
| RQ4, LoRA | `rq4/lora/<encoder>/results.json` | `rq4.lora_external` |
| Calibration | `rq4/calibration/{internal,external}.csv` | `rq4.calibration` |
| Risk groups | `rq4/risk_groups/{groups,tests}.csv` | `rq4.risk_groups` |
| Risk by principal components | `rq4/risk_split/summary.csv` | `rq4.risk_split` |

## Extend

**Another encoder.** Add its key to `ENCODERS` and `NAMES` in `core/models.py`, and its loader, input transform, global
vector and vector size to `features/encoders.py`. This is enough for RQ1, the label budget, the multilayer perceptron and
RQ4. The survival query adapter also needs its final tokens (`final_tokens`), LoRA and partial fine-tuning its last block
(`last_blocks` in `rq2/adaptation.py`), and RQ3 its token grid (`rq3/geometry.py`) and masking rule
(`rq3/masked_embeddings.py`).

**Another cohort.** Write a table with the columns of `data/derived/lung1/cohort_with_gtv_volume.csv` and the thorax crops
in `data/processed/<cohort>/thorax_hu/`, and add the cohort to `COHORTS` in `core/paths.py`. In the same file, `DEVELOPMENT`
and `EXTERNAL` choose which cohort has each role. A new development cohort also needs its own folds: point `FOLDS` to a new
file, which is created at the first run. The contours used by RQ3 are read from the files of LUNG1
(`rq3/structure_masks.py`), so another development cohort needs its own reader.

## Reproducibility

- Seeds, folds and training subsets are fixed. The Cox models give the same numbers on every run.
- Encoder outputs depend slightly on the GPU. Between an A100 and a V100 we saw relative differences of about 0.001, up to
  0.006 for DINOv3. Repeated training of the survival query adapter and of LoRA changed Uno C of a fold by up to 0.002.
- Trainable heads and fine-tuning use BF16 and need a GPU that supports it. `--precision` changes it for fine-tuning.
- `rq4` stores the hash of every frozen model and removes the outcomes before predicting.

## Licence

MIT, see `LICENSE`.
