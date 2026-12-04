# CSMemSeg: A Unified Lightweight Missing-Modality Brain Tumor Segmentation Framework via 2D Cross-Slice Memory Bank

> JinHui Chen<sup>a</sup>, Zizhang Wu<sup>b</sup>, Jia Wei<sup>a</sup>
>
> <sup>a</sup> School of Computer Science and Engineering, South China University of Technology, Guangzhou, China
> <sup>b</sup> School of Computer Science and Engineering, University of New South Wales (UNSW Sydney), Sydney, Australia

**[[Paper]](../main.pdf)** [[GitHub]](https://github.com/JohnChan6/CSMS)

> **Note**: The complete source code will be released after the paper is accepted.

## Overview

Latent feature space-based (LFS) methods dominate missing-modality brain tumor segmentation on multimodal MRI, since they support arbitrary incomplete inputs in an end-to-end pipeline. However, most LFS models use heavy 3D-CNN backbones to capture volumetric cross-slice anatomical dependencies, leading to redundant parameters.

**CSMemSeg** is a unified lightweight missing-modality brain tumor segmentation framework via 2D cross-slice memory bank. It converts 3D modules into 2D counterparts and recovers missing cross-slice context through a memory-augmented module. Thanks to the unified component-level mapping strategy, CSMemSeg can be integrated into existing LFS backbones without altering their native multimodal fusion logic.

### Highlights

- A **unified lightweight 3D-to-2D transformation paradigm** for LFS-based missing-modality brain tumor segmentation, broadly applicable across multiple representative baselines
- A **cross-slice memory bank** with position-aware memory attention recovers the cross-slice context lost by 2D conversion
- A **foreground reinforcement module** (FRM) enhances tumor regions and suppresses background noise
- CSMemSeg reduces parameters to roughly **one-third** of vanilla 3D counterparts while improving Dice scores across seven LFS baselines on BraTS2018 and BraTS2020

---

## Method

### Overall Architecture

The overall pipeline of CSMemSeg is shown below. The framework jointly pursues parameter efficiency and explicit cross-slice modeling. A unified 3D-to-2D architecture remapping module converts convolutional, normalization and upsampling blocks from the original 3D network into their 2D counterparts and performs slice-wise inference to cut down parameter and computational overhead. Depth-wise context lost in dimensionality reduction is compensated by a dedicated memory-augmented unit comprising the cross-slice memory bank, memory attention, and Foreground Reinforcement Module (FRM).

![Architecture of CSMemSeg](architecture.png)

> **Figure 2: Overall architecture of CSMemSeg.** The framework processes a 3D MRI volume slice by slice. Each slice passes through four modality-specific 2D encoders; a cross-slice memory bank (four modality-specific queues, initialized with a pre-trained VAE encoder) provides historical context via Memory Attention (MemAttn); the Foreground Reinforcement Module (FRM) uses preceding-slice masks to suppress background noise; the fusion block and shared decoder produce per-slice segmentations, which are stacked along the depth axis to form the final 3D prediction. Solid arrows = mainstream path; dashed arrows = memory read/write.

### Unified 3D-to-2D Remapping

CSMemSeg converts existing LFS networks from their original 3D backbones into lightweight 2D counterparts via a **component-level mapping scheme** that guarantees topological equivalence:

| Component | 3D | 2D | Parameter Ratio (κ=3) |
|-----------|-----|-----|------------------------|
| Convolution | `Conv3d` | `Conv2d` | P₂D / P₃D = 1/κ ≈ 33% |
| Normalization | `InstanceNorm3d` | `InstanceNorm2d` | — |
| Upsampling | Trilinear interpolation | Bilinear interpolation | — |

Key insight: For convolution kernel size κ, 3D convolution yields parameters P₃D = C_in · C_out · κ³ while 2D gives P₂D = C_in · C_out · κ², producing a parameter ratio P₂D / P₃D = 1/κ. The depth dimension is no longer downsampled or modeled via convolutions; this function is separated and explicitly handled by the slice-wise inference loop and the cross-slice memory module.

### Slice-wise Processing Paradigm

Given a 3D input volume X ∈ ℝ^(C×H×W×D), CSMemSeg splits it along the depth axis into a sequence of 2D slices {xₖ}ₖ=1ᴰ. Each slice xₖ is sequentially passed into the 2D backbone to generate the corresponding slice-wise feature and segmentation prediction. The pipeline:

1. **Initialize** modality-specific memory banks with a pre-trained VAE encoder (cold-start mitigation)
2. For each slice k = 1 … D:
   - Encode: fₖ ← Encoder(xₖ)
   - Memory read: fₖᴹ ← MemoryAttention(Q=fₖ, K=ℳₖ, V=ℳₖ)
   - Foreground enhance: fₖᴹ ← FRM(fₖᴹ)
   - Segment: ŷₖ ← Decoder(fₖᴹ)
   - Memory write: ℳ ← Update(ℳ, fₖ, ŷₖ)
3. **Stack** per-slice predictions along depth → final 3D volumetric segmentation Ŷ

### Key Components

#### 1. Modality-Specific 2D Encoder
Each of the four MRI modalities (T1, T1ce, T2, FLAIR) has an independent 2D UNet-style encoder. The encoder consists of five stages with feature maps at resolutions `(128,128) → (64,64) → (32,32) → (16,16) → (8,8)`, and channel dimensions `8 → 16 → 32 → 64 → 128` (with `basic_dims=8`).

#### 2. Cross-Slice Memory Bank
The memory bank stores slice-level latent features for each modality independently. It manages three entries per stored slice:
- **Visual features**: bottleneck feature from the slice encoder (compressed by MemoryEncoder)
- **Spatial position encodings**: 2D sinusoidal encodings + learnable temporal position encodings
- **Segmentation masks**: predicted high-resolution masks for foreground reinforcement

#### 3. Memory Attention
Memory attention retrieves cross-slice features from the modality-specific memory bank. Current-slice features serve as queries, while historical memory entries serve as key-value pairs. Rotary Position Encoding (RoPE) is used to inject spatiotemporal position information.

#### 4. Foreground Reinforcement Module (FRM)
Leverages the predicted mask from the previous slice (stored in the memory bank) as a spatial prior. It masks background regions and enhances tumor-related features via a mask-guided local attention mechanism with learnable gating factors.

#### 5. Cross-Modality Fusion
After memory augmentation, features from present modalities are fused using a four-stage hybrid **Mamba + Transformer** architecture:
- Stages 1–3: Mamba selective state space layers for efficient sequence modeling
- Stage 4: Transformer blocks with self-attention for high-level feature mixing

---

## Project Structure

```
CSMemSeg/
├── train.py                  # Main training script
├── train_vae.py              # VAE pre-training script (memory bank initialization)
├── test.py                   # Test/evaluation script
├── predict.py                # Inference utilities (Dice metric, sliding window)
├── preprocess.py             # Data preprocessing
├── preprocess_test.py        # Test data preprocessing
├── start.sh                  # Training launcher (background)
├── start_test.sh             # Test launcher (background)
├── start_vae.sh              # VAE pre-training launcher
│
├── modeling/                 # Model architecture
│   ├── MMF_net.py            # Main MemMamba network (unified 3D-to-2D model)
│   ├── encoder.py            # Modality-specific 2D Encoder
│   ├── decoder.py            # Shared Decoder + Separate Decoder
│   ├── memory_bank.py        # Memory bank variants (MaskMemoBank, VaeInitMemoBank, etc.)
│   ├── memory_attention.py   # Memory attention layer with RoPE
│   ├── memory_encoder.py     # MemoryEncoder + ForegroundReinforcingModule (FRM)
│   ├── mamba_block.py        # Mamba vision mixer + hybrid Mamba-Transformer blocks
│   ├── mbi_vae.py            # Multi-modal VAE for memory cold-start initialization
│   ├── discriminator.py      # PatchDiscriminator for VAE adversarial loss
│   ├── layers.py             # Custom layers (RoPE, position encoding, conv blocks)
│   └── utils.py              # Utility functions (bounding box filling, etc.)
│
├── data/                     # Data loading and augmentation
│   ├── datasets_nii.py       # BraTS dataset classes (2D slice-wise, 3D volumetric)
│   ├── datasets.py           # Additional dataset utilities
│   ├── data_utils.py         # Data loading helpers
│   ├── transforms.py         # Augmentations (RandCrop3D, RandomFlip, RandomRotion, etc.)
│   ├── sampler.py            # MinZBatchSampler (handles variable-depth volumes)
│   └── rand.py               # Random sampling utilities
│
├── datalist/                 # Train/val/test split files
│   ├── train_32frames_2020.txt
│   ├── val_32frames_2020.csv
│   └── test_32frames_2020.csv
│
├── utils/                    # Training utilities
│   ├── parser.py             # Argument parser + config manager
│   ├── criterions.py         # Loss functions (Dice loss, cross-entropy loss, etc.)
│   ├── lr_scheduler.py       # Learning rate scheduler + custom DataLoader
│   ├── random_seed.py        # Reproducibility seed setup
│   ├── initialization.py     # Weight initialization
│   ├── str2bool.py           # Boolean argument parsing
│   └── generate.py           # Sample generation utilities
│
└── result/
    └── model_save_dir/
        └── best_16.pth       # Pre-trained model checkpoint (bank_size=16)
```

---

## Environment Requirements

- Python 3.10+
- PyTorch ≥ 1.12 (with CUDA support)
- CUDA ≥ 11.8

### Core Dependencies

```bash
pip install torch torchvision numpy nibabel pandas scipy scikit-image
pip install einops timm mamba-ssm
pip install opencv-python-headless pillow pyyaml
pip install thop fvcore          # optional, for FLOPs/parameter counting
```

> **Note**: `mamba-ssm` requires CUDA toolkit for compilation. Install via `pip install mamba-ssm --no-cache-dir` or follow the [official guide](https://github.com/state-spaces/mamba) for your platform.

---

## Data Preparation

### BraTS Datasets

MemFusion is evaluated on **BraTS2018** and **BraTS2020** brain tumor segmentation datasets. Each dataset provides four MRI modalities (T1, T1ce, T2, FLAIR) with manual annotations for three tumor sub-regions: ET (enhancing tumor), TC (tumor core), WT (whole tumor).

### Preprocessing Pipeline

1. **Bounding box cropping**: 3D volumes are cropped to non-zero voxel bounding boxes
2. **Z-score normalization**: Per-modality normalization using brain tissue statistics
3. **32-slice extraction**: A continuous sequence of 32 slices centered on the slice with maximum tumor area
4. **Missing-modality simulation**: 15 possible missing-modality combinations (single-modality to full-modality) with zero-padding

### Data Directory Structure

Preprocessed npy files should be organized as:

```
BraTS2020_Training_mmFormer_npy_2d/
├── case_001.npy     # shape (H, W, 32, 4) — 4 modalities × 32 slices
├── case_002.npy
└── ...
```

Update `--datapath` in `train.py` / `test.py` to point to this directory.

---

## Usage

### 1. Training

```bash
# Default training (MaskMemoBank, no VAE)
python train.py \
    --batch_size 1 \
    --bank_size 16 \
    --num_epochs 200 \
    --lr 1e-3 \
    --datapath /path/to/BraTS2020_Training_mmFormer_npy_2d \
    --savepath result

# With VAE initialization (cold-start mitigation)
python train.py \
    --bank_size 16 \
    --resume_vae path/to/vae_checkpoint.pth \
    --pre_mask_as_prior True

# Resume interrupted training
python train.py --resume result/model_save_dir/best.pth
```

Or use the launcher script:

```bash
bash start.sh --bank_size 16 --num_epochs 200
```

#### Key Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--batch_size` | 1 | Batch size (1 in practice due to variable Z-depth) |
| `--bank_size` | 8 | Memory bank capacity (window size) |
| `--lr` | 1e-3 | Learning rate |
| `--num_epochs` | 2 | Total training epochs |
| `--weight_decay` | 3e-5 | Optimizer weight decay |
| `--seed` | 999 | Random seed for reproducibility |
| `--datapath` | `../BraTS2020/...` | Path to preprocessed data |
| `--savepath` | `result` | Checkpoint save directory |
| `--resume` | None | Path to resume training checkpoint |
| `--resume_vae` | None | Path to pre-trained VAE (enables cold-start init) |
| `--pre_mask_as_prior` | False | Enable Foreground Reinforcement Module |
| `--first_prompt` | False | Use ground truth as first-slice prompt |

#### Loss Function

Training computes per-slice 2D losses and averages across the depth axis:
- **Fused prediction loss**: Dice loss + softmax weighted cross-entropy
- **Per-modality separated prediction loss**: auxiliary supervision for each modality's decoder
- **Pyramid prediction loss**: multi-stage auxiliary supervision from decoder intermediate layers

### 2. VAE Pre-training (Optional)

```bash
python train_vae.py
```

The VAE pre-training objective:
$$\mathcal{L}_{\text{VAE}} = \mathcal{L}_{\text{rec}} + \mathcal{L}_{\text{adv}} + 0.5 \cdot \mathcal{L}_{\text{KL}}$$

- $\mathcal{L}_{\text{rec}}$: Multi-modal L2 reconstruction loss
- $\mathcal{L}_{\text{adv}}$: Least-squares GAN loss with PatchDiscriminator
- $\mathcal{L}_{\text{KL}}$: KL divergence regularization toward standard normal

After pre-training, only the content encoder is retained for memory bank initialization.

### 3. Testing

```bash
# Default testing (uses best checkpoint)
python test.py \
    --dataname BRATS2020 \
    --bank_size 16 \
    --resume result/model_save_dir/best_16.pth \
    --vae_flag True \
    --pre_mask_as_prior True
```

Or use the launcher script:

```bash
bash start_test.sh --bank_size 16 --resume result/model_save_dir/best_16.pth
```

Test covers all 15 missing-modality combinations (from single-modality to full-modality input). Evaluation metrics:
- **Dice score** for WT (whole tumor), TC (tumor core), ET (enhancing tumor)
- **Parameters** and **FLOPs** for efficiency comparison

### 4. Inference

For inference on new volumes with sliding window:

```python
from predict import test_softmax_2d

# Sliding window: 128 × 128 × 32 with overlap
dice_score = test_softmax_2d(
    test_loader, model,
    dataname='BRATS2020',
    feature_mask=mask,       # missing-modality boolean array
    compute_loss=False,
    save_masks=True,
    save_dir='result/predictions'
)
```

---

## Memory Bank Selection

`MemMamba` automatically selects a memory bank variant based on two flags:

```python
if vae_flag and rf_flag:
    memory_bank = VaeInitMemoBank_with_RF()   # VAE init + relevance freshness
elif vae_flag and not rf_flag:
    memory_bank = VaeInitMemoBank()            # VAE init + FIFO
else:
    memory_bank = MaskMemoBank()               # Online FIFO (no VAE)
```

- **`vae_flag=True`**: Initialize memory bank with VAE-encoded features before slice-wise processing (mitigates cold start)
- **`rf_flag=True`**: Use Relevance-Freshness scoring for memory update (cosine similarity + temporal distance)

---

## Missing-Modality Combinations

All 15 possible modality combinations are evaluated. Missing modalities are zero-padded in the input tensor:

| # | Present Modalities | # | Present Modalities |
|---|--------------------|---|--------------------|
| 1 | T2 only | 9 | FLAIR + T2 |
| 2 | T1ce only | 10 | FLAIR + T1ce |
| 3 | T1 only | 11 | FLAIR + T1ce + T1 |
| 4 | FLAIR only | 12 | FLAIR + T1 + T2 |
| 5 | T1ce + T2 | 13 | FLAIR + T1ce + T2 |
| 6 | T1ce + T1 | 14 | T1ce + T1 + T2 |
| 7 | FLAIR + T1 | 15 | All four |
| 8 | T1 + T2 |   |                    |

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{chen2025csmemseg,
  title     = {CSMemSeg: A Unified Lightweight Missing-Modality Brain Tumor Segmentation
               Framework via 2D Cross-Slice Memory Bank},
  author    = {Chen, JinHui and Wu, Zizhang and Wei, Jia},
  journal   = {arXiv preprint},
  year      = {2025}
}
```

---

## License

This code is released for academic research use only.
