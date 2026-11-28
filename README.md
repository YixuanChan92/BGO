# BGO

Code release for **BGO: Backward Gradient Organization for Transferable Vision-Language Attacks in Multimodal Search**.

This README accompanies the current manuscript prepared for submission to *Multimedia Systems*. The manuscript has not been accepted or published.

## Brief Introduction

Image-text retrieval is an important component of multimodal search over online content, but the vision-language pre-training (VLP) models used for this task remain vulnerable to transferable adversarial examples. Cross-modal objectives, transformed inputs, and sampled adversarial states produce image-side gradients whose history and current spatial responses provide different information for perturbation updates.

BGO is a backward gradient organization framework that treats the back-propagated image-side gradient as an intermediate optimization signal to be organized before the image update. It combines two modules:

- **Temporal Gradient Purification (TGP)** accumulates normalized image-side gradients to attenuate iteration-specific directional variations.
- **Residual Spatial Gradient Reweighting (RSGR)** converts the current gradient magnitude response into a positive residual mask that modulates update strengths across spatial locations while preserving the sign direction supplied by TGP.

The main implementation uses the adversarial-text generation, adversarial evolution-triangle sampling, and semantic projection components of [SA-AET](https://github.com/jiaxiaojunQAQ/SA-AET) as its forward attack instance. After back-propagation, TGP determines the update signs from gradient history, and RSGR assigns residual spatial step sizes from the current response. Their joint projected update preserves an image-wide update path and reuses the existing gradient without additional VLP forward or backward branches.

The manuscript evaluates BGO on Flickr30K and MSCOCO with ALBEF, TCL, CLIP-ViT, and CLIP-CNN, and applies the framework to SGA as a second forward attack instance. It also reports component and spatial-position controls, a post-hoc cross-model analysis of the spatial ranking used by RSGR, and an output-only LMM evaluation. The public implementation here covers the SA-AET-based retrieval pipeline; the release scope is detailed below.

<p align="left">
    <img src="./images/framework.png" width="100%">
</p>

The framework figure shows the SA-AET instantiation used in the main retrieval experiments and matches the current manuscript overview.

## Repository Structure

```text
BGO.py                   # SA-AET instantiation of BGO with TGP/RSGR
eval_BGO.py              # Image-text retrieval transfer evaluation entry
SA_AET.py                # Reproduced SA-AET baseline kept for comparison
eval_AET.py              # SA-AET baseline evaluation entry
configs/                 # Retrieval and model configuration files
models/                  # ALBEF/CLIP/TCL-compatible model code
data_annotation/         # Evaluation annotations used by the released pipeline
std_eval_idx/            # Clean retrieval rank indices used to compute ASR
refTools/, vqaTools/     # Auxiliary evaluation utilities
images/                  # Framework figure used in the paper and README
```

Large local artifacts are intentionally not included:

```text
data/
checkpoints/
bert-base-uncased/
output/
new_paper_visual/
bgo_text_visual/
visualization/
```

## Quick Start

### 1. Install Dependencies

Python 3.8 is recommended. The main retrieval results were obtained with PyTorch 1.10.0 and CUDA 11.3. The commands below and the pinned `requirements.txt` provide a PyTorch 2.1.0 / CUDA 12.1 setup; numerical results may differ from the original environment.

```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

For the historical environment, use PyTorch 1.10.0 with CUDA 11.3 and a matching torchvision release, then install the remaining dependencies without the PyTorch 2.1.0 and torchvision 0.16.0 pins. Installing the unmodified requirements file, even with `--no-deps`, installs its explicitly listed versions.

### 2. Prepare Datasets

Download Flickr30K and MSCOCO, then set the dataset root in the config files:

- Flickr30K: `configs/Retrieval_flickr.yaml`, field `image_root`
- MSCOCO: `configs/Retrieval_coco.yaml`, field `image_root`

The annotation files required by the evaluation scripts are provided in [data_annotation/](data_annotation/). The image files are not included in this repository. Flickr30K contains about 31K images with five captions per image, and the paper uses the standard 1K test split. MSCOCO contains 123,287 images with five captions per image, and the paper uses the common 5K test split. Images are resized and cropped by the source and target model transforms in `eval_BGO.py`; no additional samples are excluded beyond the standard evaluation split.

Official dataset pages:

- [Flickr30K](https://shannon.cs.illinois.edu/DenotationGraph/)
- [MSCOCO downloads](https://cocodataset.org/#download)

Follow the dataset providers' access and reuse terms; Flickr30K access is requested through the form on its official page. Use the released annotations and [clean rank indices](std_eval_idx/) with their corresponding model checkpoints. The two retrieval configs select `data_annotation/flickr30k_test.json` and `data_annotation/coco_test.json`, respectively.

### 3. Prepare Model Weights

Create a local checkpoint directory:

```bash
mkdir checkpoints
```

Download the dataset-specific retrieval checkpoints listed by the official [ALBEF repository](https://github.com/salesforce/ALBEF), then place or link them to the expected local names:

```text
checkpoints/albef_flickr.pth
checkpoints/albef_coco.pth
```

| Model / dataset | Resource | Expected local name |
| --- | --- | --- |
| ALBEF / Flickr30K | [Official retrieval checkpoint](https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/flickr30k.pth) | `checkpoints/albef_flickr.pth` |
| ALBEF / MSCOCO | [Official retrieval checkpoint](https://storage.googleapis.com/sfr-pcl-data-research/ALBEF/mscoco.pth) | `checkpoints/albef_coco.pth` |
| TCL / Flickr30K | [SA-AET-author-linked checkpoint mirror](https://huggingface.co/Sensen02/VLPTransferAttackCheckpoints) (`tcl_flickr.pth`) | `checkpoints/tcl_flickr.pth` |
| TCL / MSCOCO | [Same mirror](https://huggingface.co/Sensen02/VLPTransferAttackCheckpoints) (`tcl_mscoco.pth`) | `checkpoints/tcl_coco.pth` |

The [TCL project](https://github.com/uta-smile/TCL) remains the original model reference. The [SA-AET README](https://github.com/jiaxiaojunQAQ/SA-AET) documents that the earlier TCL checkpoint links were removed and points to the mirror above. Select the checkpoint for the correct model, task, and dataset; matching a local filename alone does not establish checkpoint equivalence.

Expected local names:

```text
checkpoints/tcl_flickr.pth
checkpoints/tcl_coco.pth
```

CLIP weights are loaded and SHA256-checked by the bundled OpenAI-compatible helper in `models/clip_model/clip.py`, then cached locally. `CLIP_ViT` selects `ViT-B/16`, and `CLIP_CNN` selects `RN101`. Use the [OpenAI CLIP resources](https://github.com/openai/CLIP) and the helper's model URLs; a Hugging Face Transformers CLIP checkpoint has a different file format from the `.pt` files expected by this loader.

BERT is loaded with the `bert-base-uncased` identifier. Its canonical model page is [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased). For offline use, download the model and tokenizer resources and pass their local directory through `--source_text_encoder` and `--target_text_encoder`.

## Transferability Evaluation

By default, `--model_list` is `ALBEF,TCL,CLIP_ViT,CLIP_CNN`; adversarial examples are generated on `--source_model` and evaluated on the remaining models. To reproduce the main retrieval matrix, run the evaluation once for each source model:

```text
ALBEF
TCL
CLIP_ViT
CLIP_CNN
```

### Flickr30K

```bash
python eval_BGO.py --config ./configs/Retrieval_flickr.yaml \
    --cuda_id 0 \
    --source_model CLIP_CNN \
    --albef_ckpt ./checkpoints/albef_flickr.pth \
    --tcl_ckpt ./checkpoints/tcl_flickr.pth \
    --original_rank_index_path ./std_eval_idx/flickr30k/
```

### MSCOCO

```bash
python eval_BGO.py --config ./configs/Retrieval_coco.yaml \
    --cuda_id 0 \
    --source_model CLIP_CNN \
    --albef_ckpt ./checkpoints/albef_coco.pth \
    --tcl_ckpt ./checkpoints/tcl_coco.pth \
    --original_rank_index_path ./std_eval_idx/mscoco/
```

The same commands can be repeated with `--source_model ALBEF`, `--source_model TCL`, `--source_model CLIP_ViT`, and `--source_model CLIP_CNN`. For the SA-AET baseline, use `eval_AET.py` with the same dataset, source model, checkpoints, and rank indices. Pass these paths explicitly because its legacy defaults differ from `eval_BGO.py`. The BGO-specific parameter and `--result_file` flags shown below belong to `eval_BGO.py` and are not accepted by `eval_AET.py`.

To run all four source models used in the main retrieval matrix:

```bash
for SOURCE in ALBEF TCL CLIP_ViT CLIP_CNN; do
    python eval_BGO.py --config ./configs/Retrieval_flickr.yaml \
        --cuda_id 0 \
        --source_model ${SOURCE} \
        --albef_ckpt ./checkpoints/albef_flickr.pth \
        --tcl_ckpt ./checkpoints/tcl_flickr.pth \
        --original_rank_index_path ./std_eval_idx/flickr30k/ \
        --result_file ./result_bgo_flickr.txt
done

for SOURCE in ALBEF TCL CLIP_ViT CLIP_CNN; do
    python eval_BGO.py --config ./configs/Retrieval_coco.yaml \
        --cuda_id 0 \
        --source_model ${SOURCE} \
        --albef_ckpt ./checkpoints/albef_coco.pth \
        --tcl_ckpt ./checkpoints/tcl_coco.pth \
        --original_rank_index_path ./std_eval_idx/mscoco/ \
        --result_file ./result_bgo_coco.txt
done
```

## Reproducing Main Results

The following tables list the BGO rows reported in the main retrieval matrix. Values are attack success rates at Recall@1; `TR` denotes image-to-text retrieval and `IR` denotes text-to-image retrieval.

### Flickr30K

| Source | Target | TR R@1 ASR | IR R@1 ASR |
| --- | --- | ---: | ---: |
| ALBEF | ALBEF | 99.79 | 99.88 |
| ALBEF | TCL | 95.36 | 95.31 |
| ALBEF | CLIP_ViT | 60.25 | 68.75 |
| ALBEF | CLIP_CNN | 60.15 | 67.62 |
| TCL | ALBEF | 97.60 | 97.80 |
| TCL | TCL | 100.00 | 100.00 |
| TCL | CLIP_ViT | 59.51 | 67.20 |
| TCL | CLIP_CNN | 64.50 | 70.53 |
| CLIP_ViT | ALBEF | 41.40 | 53.93 |
| CLIP_ViT | TCL | 42.36 | 54.62 |
| CLIP_ViT | CLIP_ViT | 100.00 | 99.97 |
| CLIP_ViT | CLIP_CNN | 69.22 | 75.54 |
| CLIP_CNN | ALBEF | 30.34 | 43.69 |
| CLIP_CNN | TCL | 31.40 | 45.81 |
| CLIP_CNN | CLIP_ViT | 62.45 | 69.17 |
| CLIP_CNN | CLIP_CNN | 100.00 | 99.93 |

### MSCOCO

| Source | Target | TR R@1 ASR | IR R@1 ASR |
| --- | --- | ---: | ---: |
| ALBEF | ALBEF | 99.97 | 99.97 |
| ALBEF | TCL | 96.14 | 95.89 |
| ALBEF | CLIP_ViT | 78.48 | 81.85 |
| ALBEF | CLIP_CNN | 78.42 | 82.26 |
| TCL | ALBEF | 97.11 | 97.28 |
| TCL | TCL | 99.97 | 99.97 |
| TCL | CLIP_ViT | 77.57 | 81.70 |
| TCL | CLIP_CNN | 78.05 | 82.64 |
| CLIP_ViT | ALBEF | 61.74 | 69.14 |
| CLIP_ViT | TCL | 60.45 | 67.55 |
| CLIP_ViT | CLIP_ViT | 99.92 | 99.99 |
| CLIP_ViT | CLIP_CNN | 84.63 | 87.93 |
| CLIP_CNN | ALBEF | 49.96 | 60.19 |
| CLIP_CNN | TCL | 52.14 | 61.52 |
| CLIP_CNN | CLIP_ViT | 78.06 | 82.23 |
| CLIP_CNN | CLIP_CNN | 99.96 | 99.96 |

The paper reports the main retrieval results with random seed 42. A repeated-run check additionally evaluates the CLIP_CNN -> CLIP_ViT setting across three random seeds.

## Additional Evaluations Reported in the Paper

The post-hoc RSGR analysis evaluates 100 images for each of four source-target settings on Flickr30K and MSCOCO. Across these settings, source-ranked low-response regions contain 11.21% to 15.65% of the target-gradient magnitude, compared with 20.30% to 20.34% for equal-area shuffled regions; the mean source-target Spearman rank correlations range from 0.407 to 0.735. Target-model gradients are used only for this analysis and are not accessed during attack generation.

The output-only LMM evaluation uses ALBEF as the surrogate and 100 Flickr30K images, with a perturbation budget of 16/255, a step size of 0.5/255, and 100 attack iterations. SA-AET is locally reproduced on the same image subset, target services, and evaluation protocol as BGO. The reported R@1 attack success rates are:

| Attack | GPT-4o | Claude Sonnet 4.6 | Qwen-VL-Max |
| --- | ---: | ---: | ---: |
| No Attack | 0.0 | 0.0 | 0.0 |
| SA-AET | 16.0 | 17.0 | 14.0 |
| BGO | 20.0 | 22.0 | 17.0 |

## Main Parameters

The default attack setting follows the paper:

```text
--eps 8
--steps 10
--step_size 2
--sample_numbers 5
--momentum_decay 1.0
--spatial_topk_ratio 0.8
--spatial_temperature 0.5
--spatial_beta 0.1
--scales 0.5,0.75,1.25,1.5
```

Text-side perturbation settings are defined in `TextAttacker` in `BGO.py`; the default `text_ratios` is `[0.6, 0.2, 0.2]`.

## Release Scope and Citation

- The released materials cover the SA-AET-based BGO attacker, the SA-AET reference implementation, retrieval evaluation entries, configs, evaluation annotations, and clean rank indices.
- The additional evaluations described above summarize the manuscript. Dedicated complete pipelines for the SGA application, component and Shuffled controls, post-hoc spatial analysis, and LMM evaluation are not included in this release.
- No dataset images, downloaded checkpoints, cached language-model weights, or generated experiment folders are included.
- This work does not train a new VLP model; the shared code is for attack generation and transferability evaluation.
- The framework figure in `images/framework.png` matches the BGO method overview used in the paper.
- The manuscript is unpublished. Use the full title above when referring to this work; a formal publication citation will be added when available. No accepted-publication year, journal volume, or DOI is assigned here.
