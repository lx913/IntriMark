# IntriMark: Watermarking as a Learned Intrinsic Property of Diffusion Models

This repository contains the official implementation of **"Watermarking as a Learned Intrinsic Property of Diffusion Models"** (NeurIPS 2026), an intrinsic watermarking method for provenance verification of diffusion models.

[![Paper](https://img.shields.io/badge/Paper-OpenReview-blue)](https://openreview.net/pdf?id=v26DCJujUa)
[![Hugging Face Model](https://img.shields.io/badge/🤗-Model-yellow)](https://huggingface.co/Xiang3/IntriMark-UNet)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗-Dataset-yellow)](https://huggingface.co/datasets/Xiang3/IntriMark-Generated-Images)

## 1. Quick Evaluation

If you already have `torch`, `torchvision`, and `Pillow (PIL)` installed, you can directly evaluate IntriMark on the provided example images without installing the full dependencies, downloading the diffusion model, or performing any training.

```bash
git clone https://github.com/lx913/IntriMark.git
cd IntriMark
python detect_watermark.py -image_dir example_images
```

We provide example images and a pretrained watermark decoder for quick evaluation. The script reports the bit accuracy and watermark detection result for each image, as well as the overall mean bit accuracy and detection rate.

You can also evaluate your own images by specifying a different image directory.

## 2. Installation

For full reproduction, including model training, image generation, and robustness evaluation, install the required dependencies:

```bash
pip install -r requirements.txt
```

All commands below should be executed from the root directory of this repository.

## 3. Method Workflow

The overall workflow of IntriMark is illustrated below.

![IntriMark Workflow](./workflow.png)

IntriMark consists of two training stages: latent watermark pre-training and watermarking the diffusion model. After training, watermarks are intrinsically embedded into generated images and can be detected using the pretrained watermark decoder.

### Step 1: Latent Watermark Pre-training

We provide the pretrained watermark encoder and decoder in the `ckpts/` directory:

```text
ckpts/pretained_latentwm.pth
```

You can directly use this checkpoint for subsequent training and evaluation without repeating the latent watermark pre-training stage.

For more details on latent watermark pre-training, please refer to the [AquaLoRA repository](https://github.com/Georgefwt/AquaLoRA/tree/master/train).

### Step 2: Watermarking the Diffusion Model

To reproduce the watermarking process, fine-tune Stable Diffusion v2.1 on the MS COCO 2017 training dataset using the following command:

```bash
bash scripts/finetuning_dm.sh
```

Before training, please download the [MS COCO 2017 dataset](https://cocodataset.org/#download) and configure the dataset paths and training settings in `scripts/finetuning_dm.sh` according to your environment.

We also release an IntriMark-watermarked U-Net on Hugging Face, which can be directly used for image generation and watermark evaluation without additional training:

**Pretrained watermarked U-Net:** [IntriMark-UNet](https://huggingface.co/Xiang3/IntriMark-UNet)

### Step 3: Image Generation and Watermark Detection

To generate images using the watermarked diffusion model and evaluate watermark detection performance, run:

```bash
bash scripts/generate_text2img.sh
```

Before running the script, please configure the path to the watermarked U-Net checkpoint and prepare the MS COCO 2017 validation dataset.

The script generates images based on MS COCO validation captions and evaluates their watermark bit accuracy and detection performance.

We also provide 5,000 images generated using the IntriMark-watermarked diffusion model based on MS COCO validation captions.

**Pre-generated images:** [IntriMark-Generated-Images](https://huggingface.co/datasets/Xiang3/IntriMark-Generated-Images)

These images can be directly used for watermark evaluation without running the diffusion model.

## 4. Robustness against Image Distortions

To evaluate the robustness of IntriMark against common image distortions, run:

```bash
bash scripts/test_distortion.sh
```

The evaluation covers common image distortions, including:

- Color jitter
- Cropping
- Gaussian blur
- Noise
- JPEG compression
- Resizing
- Sharpness adjustment
- Diffusion-based regeneration (SDEdit)

## Acknowledgments

Our implementation of latent watermark pre-training is based on [AquaLoRA](https://github.com/Georgefwt/AquaLoRA). We thank the authors for making their code publicly available.
