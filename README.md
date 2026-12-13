# L1-STDF: L1-Norm Based Filter Pruning for Efficient Compressed Video Quality Enhancement

[![Conference](https://img.shields.io/badge/SBCCI-2026-blue.svg)](https://doi.org/10.1109/SBCCI69725.2026.11706741)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FSBCCI69725.2026.11706741-green.svg)](https://doi.org/10.1109/SBCCI69725.2026.11706741)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](LICENSE)

Official PyTorch implementation of **"L1-STDF: L1-Norm Based Filter Pruning for Efficient Compressed Video Quality Enhancement"**, published at the **39th SBC/SBMicro/IEEE Symposium on Integrated Circuits and Systems Design (SBCCI 2026)**.

> **Authors:** Luis Carlos Linares¹, Gilberto Kreisler¹², Daniel Palomino¹, Bruno Zatt¹, Attilio Fiandrotti², and Guilherme Corrêa¹  
> ¹ *Video Technology Research Group (ViTech), PPGC, CDTec – Federal University of Pelotas (UFPel), Brazil*  
> ² *EIDOS Lab – Computer Science Department – University of Turin (UniTo), Italy*  
> **Paper:** [IEEE Xplore / DOI: 10.1109/SBCCI69725.2026.11706741](https://doi.org/10.1109/SBCCI69725.2026.11706741)  
> **Related Project:** See also [**TE-STDF**](https://github.com/Cmakii/TE-STDF) (IEEE ICECS 2026), our gradient-guided Taylor-expansion structural pruning counterpart.

---

## 0. Background

Deep learning-based Multi-Frame Video Quality Enhancement (MFVQE) architectures such as **STDF** (*Spatio-Temporal Deformable Fusion*) achieve strong compression artifact reduction on HEVC-compressed videos, but their high computational cost and memory footprint hinder real-time deployment on resource-constrained devices.

**L1-STDF** applies **structured $L_1$-norm filter pruning** on top of the STDF architecture using dependency-graph analysis (`Torch-Pruning`), followed by end-to-end fine-tuning:

- **Structured Channel Pruning:** Ranks convolutional filters by their $L_1$-norm magnitude and physically removes redundant channels (producing a genuinely smaller dense model with no sparse-library overhead).
- **Topology-Aware Constraints:** Automatically maintains channel consistency across U-Net skip connections inside the STDF module while protecting structurally critical layers (`offset_mask` for deformable convolution geometry and the final quality enhancement output layer).
- **Efficiency Gains (50% Pruning Ratio):** Achieves **68.27% fewer parameters** (`0.3645M → 0.1157M`), **66.40% fewer GFLOPs**, an average **+65.8% FPS speedup** (**+63.4%** at 1080p), and **40.7% lower energy consumption per frame** on an NVIDIA RTX A6000 GPU, with only a **-0.10 dB** drop in average ΔPSNR.

### Visual Quality Comparison (MFQEv2, HEVC QP37)

| Sequence | Ground Truth (RAW) | HEVC (QP37) | Original STDF | **L1-STDF (Ours)** |
| :--- | :---: | :---: | :---: | :---: |
| **FourPeople** (720p) | ![FourPeople RAW](exp/FINE_0.5_finetuned/Crops_Paper_Final/FourPeople_1280x720_600_RAW_crop.png) | ![FourPeople HEVC](exp/FINE_0.5_finetuned/Crops_Paper_Final/FourPeople_1280x720_600_HEVC_crop.png) | ![FourPeople Original](exp/FINE_0.5_finetuned/Crops_Paper_Final/FourPeople_1280x720_600_Original_crop.png) | ![FourPeople Pruned](exp/FINE_0.5_finetuned/Crops_Paper_Final/FourPeople_1280x720_600_Pruned_crop.png) |
| **Johnny** (720p) | ![Johnny RAW](exp/FINE_0.5_finetuned/Crops_Paper_Final/Johnny_1280x720_600_RAW_crop.png) | ![Johnny HEVC](exp/FINE_0.5_finetuned/Crops_Paper_Final/Johnny_1280x720_600_HEVC_crop.png) | ![Johnny Original](exp/FINE_0.5_finetuned/Crops_Paper_Final/Johnny_1280x720_600_Original_crop.png) | ![Johnny Pruned](exp/FINE_0.5_finetuned/Crops_Paper_Final/Johnny_1280x720_600_Pruned_crop.png) |
| **KristenAndSara** (720p) | ![KristenAndSara RAW](exp/FINE_0.5_finetuned/Crops_Paper_Final/KristenAndSara_1280x720_600_RAW_crop.png) | ![KristenAndSara HEVC](exp/FINE_0.5_finetuned/Crops_Paper_Final/KristenAndSara_1280x720_600_HEVC_crop.png) | ![KristenAndSara Original](exp/FINE_0.5_finetuned/Crops_Paper_Final/KristenAndSara_1280x720_600_Original_crop.png) | ![KristenAndSara Pruned](exp/FINE_0.5_finetuned/Crops_Paper_Final/KristenAndSara_1280x720_600_Pruned_crop.png) |

---

## 1. Prerequisites

### 1.1. Environment

Create a Conda environment and install PyTorch (matching your CUDA toolkit version) along with the required packages:

```bash
conda create -n l1-stdf python=3.10 -y
conda activate l1-stdf

git clone https://github.com/Cmakii/L1-STDF.git
cd L1-STDF

# Install PyTorch matching your CUDA version (see https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

### 1.2. Build DCNv2 (Deformable Convolution CUDA Extension)

STDF relies on a custom CUDA implementation of Modulated Deformable Convolution (`ops/dcn/`). Compile it before running training, pruning, or evaluation:

```bash
cd ops/dcn
# Edit CUDA_HOME / CUDNN paths in build.sh if needed, or run setup.py directly:
python setup.py build_ext --inplace

# Verify the compiled extension
python simple_check.py
cd ../..
```

If `simple_check.py` runs without errors, DCNv2 is ready.

### 1.3. MFQEv2 Dataset

1. Download the **MFQEv2** dataset (108 training sequences + 18 test sequences compressed with HM 16.5 LDP at QP37). See the [original STDF repository](https://github.com/ryanxingql/stdf-pytorch) and [MFQEv2](https://github.com/ryanxingql/mfqev2.0) for dataset preparation details.
2. Edit `option_R3_mfqev2_1G.yml` to point `dataset.train.root`, `dataset.val`, and `dataset.test` to your local MFQEv2 directories.
3. *(Required only for training/fine-tuning)* Generate the LMDB databases for fast training I/O:

```bash
python create_lmdb_mfqev2.py --opt_path option_R3_mfqev2_1G.yml
```

This script generates `mfqev2_train_gt.lmdb` and `mfqev2_train_lq.lmdb` and creates a symbolic link at `./data/MFQEv2`.

---

## 2. Pruning & Fine-Tuning

Pre-trained checkpoints for both the **Original STDF** baseline and the fine-tuned **L1-STDF (50% pruning ratio)** model are already included in `exp/`. If you want to reproduce the full pruning and fine-tuning pipeline from scratch, follow the steps below.

### 2.1. Pre-trained STDF Baseline

The baseline STDF-R3 checkpoint (trained on MFQEv2 HEVC QP37) is included at:

```text
exp/STDF_Original/ckp_290000.pt
```

### 2.2. Apply L1-Norm Structured Filter Pruning

Run `prune_stdf_L1.py` to prune convolutional filters in both the STDF U-Net (`ffnet`) and Quality Enhancement (`qenet`) modules while preserving `offset_mask` and the final output convolution:

```bash
python prune_stdf_L1.py \
    --checkpoint exp/STDF_Original/ckp_290000.pt \
    --ratio 0.5 \
    --output model_l1_pruned_0.5.pth
```

> **Note:** Because structured pruning alters the channel dimensions of each layer, the pruned model is saved as a complete serialized PyTorch module (`.pth`) containing both the modified architecture and its weights.

### 2.3. Fine-Tune the Pruned Model

Fine-tune the pruned architecture on MFQEv2 to recover reconstruction quality using `TrainFineTuning.py`:

```bash
# Single GPU
python TrainFineTuning.py \
    --opt_path option_R3_mfqev2_1G.yml \
    --pruned_model model_l1_pruned_0.5.pth
```

Checkpoints are saved every `interval_val` iterations in `exp/<exp_name>_finetune/` in two formats:
- `ckp_<iter>.pt` — state dict, optimizer, and iteration metadata.
- `ckp_<iter>_full.pth` — complete pruned model object ready for direct evaluation.

*(To train the unpruned STDF baseline from scratch instead, run `python train.py --opt_path option_R3_mfqev2_1G.yml`.)*

---

## 3. Evaluation & Benchmarks

All evaluation scripts default to the included pre-trained checkpoints:
- **Baseline:** `exp/STDF_Original/ckp_290000.pt`
- **L1-STDF (50% pruned & fine-tuned):** `exp/FINE_0.5_finetuned/ckp_320000_full.pth`

### 3.1. Evaluate on MFQEv2 (PSNR, FLOPs, Parameters)

Compare the original STDF baseline against the pruned L1-STDF model across all 18 MFQEv2 test videos and multiple resolutions:

```bash
python testPruned.py
```

For full multi-metric evaluation (**PSNR, SSIM, and LPIPS**):

```bash
python testPrunedALL.py
```

### 3.2. GPU Throughput (FPS) & Energy Telemetry Benchmark

Measure real-world inference FPS, energy consumption per frame (Joules), GPU SM clock, and power draw via NVIDIA NVML alongside GFLOPs and PSNR:

```bash
python testPruned_Energy_Consumption.py
```

### 3.3. Extract Visual Comparison Frames

Save frame-by-frame visual comparisons (`RAW`, `HEVC`, `Original`, `Pruned`):

```bash
python test_save_frames.py
```

> **Tip:** To export full-color RGB PNGs instead of grayscale Y-channel frames, use the YUV-returning dataset loader in `dataset/mfqev2PARAIMG.py`.

### 3.4. Test on a Single Video & Measure Per-Video FPS

Update `raw_yuv_path`, `lq_yuv_path`, and resolution parameters inside the scripts, then run:

```bash
# Single-video PSNR evaluation
python test_one_video.py

# Single-video latency, FPS, and peak GPU memory comparison (Original vs. L1-STDF)
python test_one_video_fps.py
```

---

## 4. Results

All results below match the published SBCCI 2026 paper, evaluating **Original STDF-R3** (`exp/STDF_Original/ckp_290000.pt`) against **L1-STDF** (`exp/FINE_0.5_finetuned/ckp_320000_full.pth`, 50% pruning ratio) on the **MFQEv2** dataset (HEVC HM 16.5 LDP, QP37), with hardware telemetry measured on an **NVIDIA RTX A6000 GPU**.

### Pruning Ratio Sweep (Table I — 200k Fine-Tuning Iterations)

| Pruning Ratio | 0.2 | 0.3 | 0.4 | **0.5 (Selected)** | 0.6 | 0.7 | 0.8 | 0.9 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PSNR (dB)** | 32.44 | 32.38 | 32.30 | **32.22** | 32.08 | 31.99 | 31.90 | 31.80 |
| **Param. Reduction (%)** | 33.9% | 47.1% | 58.8% | **68.3%** | 78.7% | 86.0% | 91.8% | 96.1% |

### Model Size & Computational Cost (Table II)

| Metric / Resolution | Original STDF | **L1-STDF (Ours)** | Reduction |
| :--- | :---: | :---: | :---: |
| **Parameters (M)** | `0.3645` | **`0.1157`** | **-68.27%** |
| **GFLOPs @ 416×240** | `50.40` | **`16.94`** | **-66.4%** |
| **GFLOPs @ 832×480** | `201.61` | **`67.75`** | **-66.4%** |
| **GFLOPs @ 1280×720** | `465.24` | **`156.34`** | **-66.4%** |
| **GFLOPs @ 1920×1080** | `1046.80` | **`351.77`** | **-66.4%** |
| **GFLOPs @ 2560×1600** | `2067.76` | **`694.86`** | **-66.4%** |

### Quality Enhancement Performance — MFQEv2, HEVC QP37 (Table III)

| Resolution | STDF ΔPSNR (dB) | **L1-STDF ΔPSNR (dB)** | Diff | STDF ΔSSIM (×10⁻²) | **L1-STDF ΔSSIM (×10⁻²)** | Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2560×1600** | +0.930 | **+0.806** | -0.124 | +1.55 | **+1.36** | -0.19 |
| **1920×1080** | +0.675 | **+0.574** | -0.100 | +1.31 | **+1.03** | -0.29 |
| **1280×720** | +0.927 | **+0.852** | -0.074 | +1.02 | **+0.94** | -0.08 |
| **832×480** | +0.673 | **+0.568** | -0.105 | +1.58 | **+1.26** | -0.32 |
| **416×240** | +0.816 | **+0.714** | -0.102 | +1.76 | **+1.40** | -0.36 |
| **Average** | **+0.776** | **+0.676** | **-0.100** | **+1.45** | **+1.20** | **-0.25** |

### Hardware-Level Inference Speed & Energy Savings — NVIDIA RTX A6000 (Table IV)

| Resolution | STDF FPS | **L1-STDF FPS** | FPS Gain | STDF Energy (J/frame) | **L1-STDF Energy (J/frame)** | Energy Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **416×240** | 209.95 | **352.54** | **+67.9%** | 1.48 | **0.87** | **-41.3%** |
| **832×480** | 56.72 | **95.77** | **+68.8%** | 5.35 | **2.99** | **-44.1%** |
| **1280×720** | 24.97 | **41.56** | **+66.4%** | 11.93 | **7.16** | **-40.0%** |
| **1920×1080** | 11.09 | **18.12** | **+63.4%** | 27.16 | **16.39** | **-39.7%** |
| **2560×1600** | 5.61 | **9.10** | **+62.3%** | 53.00 | **32.64** | **-38.4%** |
| **Average** | — | — | **+65.8%** | — | — | **-40.7%** |

Additional experimental logs are provided in [comparativo_final_telemetria.txt](exp/FINE_0.5_finetuned/comparativo_final_telemetria.txt) and [log.log](exp/FINE_0.5_finetuned/log.log).

---

## 5. Repository Structure

```text
L1-STDF/
├── dataset/                             # MFQEv2 & Vimeo-90K data loaders
├── exp/
│   ├── STDF_Original/
│   │   └── ckp_290000.pt                # Pre-trained baseline STDF-R3 checkpoint
│   └── FINE_0.5_finetuned/
│       ├── ckp_320000.pt                # Fine-tuned L1-STDF state dict
│       ├── ckp_320000_full.pth          # Fine-tuned L1-STDF full pruned model
│       ├── comparativo_final.txt        # GFLOPs & parameter comparison log
│       ├── comparativo_final_telemetria.txt  # FPS & NVML energy telemetry log
│       ├── log.log                      # Fine-tuning training/validation log
│       └── Crops_Paper_Final/           # Visual comparison crops from the paper
├── ops/dcn/                             # Modulated Deformable Convolution (DCNv2) CUDA ops
├── utils/                               # Metrics (PSNR), YUV/LMDB I/O, schedulers, helpers
├── net_stdf.py                          # STDF + PlainCNN (MFVQE) architecture
├── option_R3_mfqev2_1G.yml              # Training/testing YAML configuration
├── create_lmdb_mfqev2.py                # LMDB builder for MFQEv2 training set
├── prune_stdf_L1.py                     # L1-norm structured filter pruning script
├── TrainFineTuning.py                   # Fine-tuning script for pruned models
├── train.py                             # Original STDF training script
├── test.py                              # Original STDF evaluation script
├── testPruned.py                        # Pruned vs. Original evaluation (PSNR, FLOPs, Params)
├── testPrunedALL.py                     # Multi-metric evaluation (PSNR, SSIM, LPIPS)
├── testPruned_Energy_Consumption.py     # NVML energy, FPS, FLOPs, and PSNR benchmark
├── test_save_frames.py                  # Evaluation with visual comparison frame export
├── test_one_video.py                    # Single-video enhancement evaluation
├── test_one_video_fps.py                # Single-video FPS & memory benchmark
├── requirements.txt
└── LICENSE
```

---

## 6. Citation

If you find this work or code useful in your research, please cite our paper:

```bibtex
@inproceedings{linares2026l1stdf,
  title     = {{L1-STDF}: L1-Norm Based Filter Pruning for Efficient Compressed Video Quality Enhancement},
  author    = {Linares, Luis Carlos and Kreisler, Gilberto and Palomino, Daniel and Zatt, Bruno and Fiandrotti, Attilio and Corr{\^e}a, Guilherme},
  booktitle = {2026 39th SBC/SBMicro/IEEE Symposium on Integrated Circuits and Systems Design (SBCCI)},
  year      = {2026},
  doi       = {10.1109/SBCCI69725.2026.11706741}
}
```

Please also consider citing the original STDF paper:

```bibtex
@inproceedings{deng2020stdf,
  title     = {Spatio-Temporal Deformable Convolution for Compressed Video Quality Enhancement},
  author    = {Deng, Jianing and Wang, Li and Pu, Shiliang and Zhuo, Cheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2020}
}
```

---

## 7. Acknowledgements & License

This work was developed by the **Video Technology Research Group (ViTech, UFPel)** in collaboration with **EIDOS Lab (University of Turin)**, with partial support from **CAPES**, **CNPq**, and **FAPERGS**.

This repository builds upon the PyTorch implementation of STDF ([ryanxingql/stdf-pytorch](https://github.com/ryanxingql/stdf-pytorch)) and uses [Torch-Pruning](https://github.com/VainF/Torch-Pruning) for dependency-aware structural pruning. Original STDF components also derive from [BasicSR](https://github.com/xinntao/BasicSR) and [DCNv2](https://github.com/CharlesShang/DCNv2).

This project is released under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
