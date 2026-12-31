# ELIC for Satellite Image Compression

Adaptation of **ELIC** (*Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding*, CVPR 2022) for **multispectral satellite image compression** (RGB + Near-Infrared).

Built on top of [CompressAI](https://github.com/InterDigitalInc/CompressAI) and [Wei Jiang's unofficial ELIC implementation](https://github.com/JiangWeibeta/ELIC), this repository extends the architecture and data pipeline to train and evaluate learned compression models on multi-band geospatial imagery from the **WorldStrat** dataset.

---

## Key Adaptations for Satellite Imagery

- **4-Channel Multispectral Compression (RGB + NIR)**: Modified the analysis (`AnalysisTransformEX`) and synthesis (`SynthesisTransformEX`) transforms to process 4 spectral bands instead of standard 3-channel RGB images (configurable for additional bands).
- **WorldStrat Dataset Pipeline**: Integrated `SatelliteDataset` (`rasterio` / `tifffile`) and geospatial transforms (`make_transforms_JIF`) supporting both sensor resolutions in WorldStrat:
  - **Low-Resolution (`lr`)**: Sentinel-2 L1C imagery (`*-L1C_data.tiff`), extracting bands `[4, 3, 2, 8]` (RGB + NIR).
  - **High-Resolution (`hr`)**: SPOT 6/7 imagery (`*_rgbn.tiff`), reading 4-band RGB + NIR scenes.
- **4-Band Validation & Bitstream Benchmarking**:
  - Tensor-native PSNR and MS-SSIM evaluation on 4-channel reconstructions during validation without 3-channel PIL conversion constraints.
  - Full ANS entropy coding (`compress` / `decompress`) in `playground/test.py` reporting actual bitstream BPP, PSNR, MS-SSIM, and encoding/decoding latency.
- **Rate-Distortion Sweep Scripts**: Shell utilities in `playground/` for single runs and automated multi-$\lambda$ training sweeps to trace full Rate-Distortion (RD) curves.

---

## Project Structure

```text
elic-satellite/
├── config/
│   ├── args.py                 # CLI arguments for training and testing
│   └── config.py               # ELIC architecture hyperparameters (N=192, M=320, slice_ch, etc.)
├── loss/
│   └── rd_loss.py              # Rate-Distortion loss (MSE / MS-SSIM + BPP)
├── models/
│   └── elic.py                 # ELIC model with checkerboard + unevenly grouped channel context
├── modules/
│   ├── layers/                 # Convolutional layers and ResidualBottleneck blocks
│   └── transform/              # 4-channel Analysis/Synthesis, Hyperprior, Context & Entropy modules
├── playground/
│   ├── train.py                # Main training & validation script
│   ├── test.py                 # Bitstream compression/decompression evaluation script
│   ├── train.sh                # Launch background training run
│   ├── run_training.sh         # Helper training launcher used by experiment sweeps
│   ├── run_experiments.sh      # Grid search across multiple lambda values
│   ├── test.sh                 # Launch background testing on a saved checkpoint
│   └── tensorboard.sh          # Launch TensorBoard on tb_logger/
└── utils/
    ├── datasets.py             # SatelliteDataset & WorldStrat transforms
    ├── datasources.py          # Sensor band mappings and normalization constants (Sentinel-2, SPOT)
    ├── satelliteTransforms.py  # Numpy-to-Tensor satellite helpers
    ├── ckbd.py                 # Checkerboard anchor/non-anchor splitting & merging
    ├── metrics.py              # Multi-channel PSNR and MS-SSIM computation
    ├── training.py             # Single-epoch training loop
    └── testing.py              # Validation loop and bitstream encode/decode evaluation
```

---

## Requirements & Installation

1. Create a Python environment (Python 3.8+ recommended) and install PyTorch with CUDA support.
2. Install the core dependencies:

```bash
pip install torch torchvision compressai pytorch-msssim tensorboard \
            rasterio tifffile kornia numpy pandas Pillow tqdm natsort
```

---

## Dataset Preparation

This project expects the [WorldStrat](https://worldstrat.github.io/) dataset organized by Area of Interest (AOI):

- **Low-Resolution (`--worldstrat lr`)** — Sentinel-2 L1C:
  ```text
  <LR_DATASET_DIR>/
  └── <AOI_NAME>/
      └── L1C/
          └── <AOI_NAME>-...-L1C_data.tiff
  ```
- **High-Resolution (`--worldstrat hr`)** — SPOT 6/7 RGBN:
  ```text
  <HR_DATASET_DIR>/
  └── <AOI_NAME>/
      └── <AOI_NAME>_rgbn.tiff
  ```

> **Note:** Update `LR_DATASET_DIR` and `HR_DATASET_DIR` in `playground/train.sh`, `playground/run_training.sh`, and `playground/test.sh` to match your local dataset paths, or pass `-d /path/to/dataset` directly to `train.py` / `test.py`.

---

## Usage

Run commands from the `playground/` directory (with the repository root on `PYTHONPATH`).

### 1. Training

**Direct Python invocation:**

```bash
cd playground
PYTHONPATH=.. python train.py \
    -exp elic_lr_0004 \
    -d /path/to/worldstrat/lr_dataset_l1c \
    --worldstrat lr \
    --lambda 4e-4 \
    --metrics mse \
    --epochs 200 \
    --batch-size 56 \
    --test-batch-size 48 \
    -lr 1e-4
```

**Using the shell wrapper:**

```bash
cd playground
bash train.sh -e elic_lr_0004 -g 0 -w lr -l 4e-4
```

**Running a Rate-Distortion $\lambda$ sweep:**

`run_experiments.sh` trains models sequentially across $\lambda \in \{4\text{e-}4, 16\text{e-}4, 32\text{e-}4, 64\text{e-}4, 150\text{e-}4, 300\text{e-}4, 483\text{e-}4\}$:

```bash
cd playground
bash run_experiments.sh
```

Checkpoints and logs are saved under `playground/experiments/<experiment_name>/`, and TensorBoard events are written to `playground/tb_logger/<experiment_name>/`.

**Monitoring with TensorBoard:**

```bash
cd playground
bash tensorboard.sh
```

### 2. Testing & Bitstream Evaluation

Evaluate actual entropy-coded compression (`compress` / `decompress`) on a trained checkpoint:

```bash
cd playground
PYTHONPATH=.. python test.py \
    -exp elic_lr_0004_eval \
    -d /path/to/worldstrat/lr_dataset_l1c \
    --worldstrat lr \
    -c experiments/elic_lr_0004/checkpoints/checkpoint_best_loss.pth.tar \
    --test-batch-size 1
```

Or via the helper script:

```bash
cd playground
bash test.sh -e elic_lr_0004_eval -g 0 -w lr -c experiments/elic_lr_0004/checkpoints/checkpoint_best_loss.pth.tar
```

---

## Model Configuration

Default ELIC parameters are defined in `config/config.py`:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `N` | `192` | Number of intermediate feature channels |
| `M` | `320` | Number of latent channels |
| `slice_num` | `5` | Number of uneven channel groups |
| `slice_ch` | `[16, 16, 32, 64, 192]` | Channel allocation per group |
| `context_window` | `5` | Local spatial context kernel size (`5×5`) |
| `quant` | `"ste"` | Quantization mode (`"ste"` or `"noise"`) |

To change the number of spectral bands (currently `4`), update the input convolution in `modules/transform/analysis.py` (`conv(4, N)`) and the output deconvolution in `modules/transform/synthesis.py` (`deconv(N, 4)`).

---

## Acknowledgements & Citations

This repository builds upon [Wei Jiang's unofficial ELIC implementation](https://github.com/JiangWeibeta/ELIC), [CompressAI](https://github.com/InterDigitalInc/CompressAI), and the [WorldStrat dataset](https://worldstrat.github.io/). If you find this code useful, please cite the original works:

```bibtex
@inproceedings{he2022elic,
  title={ELIC: Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding},
  author={He, Dailan and Yang, Ziming and Peng, Weikun and Ma, Rui and Qin, Hongwei and Wang, Yan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={5718--5727},
  year={2022}
}

@misc{jiang2022unofficialelic,
  author={Jiang, Wei},
  title={Unofficial ELIC},
  howpublished={\url{https://github.com/JiangWeibeta/ELIC}},
  year={2022}
}

@article{cornebise2022open,
  title={Open High-Resolution Satellite Imagery: The WorldStrat Dataset -- With Application to Super-Resolution},
  author={Cornebise, Julien and Or{\v{s}}oli{\'c}, Ivan and Kalaitzis, Freddie},
  journal={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={35},
  pages={25979--25991},
  year={2022}
}
```
