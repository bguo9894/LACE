# Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/HuggingFace-Models%20(29)-yellow.svg)](https://huggingface.co/bguo9894/LACE)

Official code and pretrained models for **Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception** (AAAI 2027 Camera-Ready).

**Authors**: Bingrui Guo<sup>1</sup>, Hanwen Liang<sup>2</sup>, Wenxuan Liu<sup>1</sup>, Zhaofei Yu<sup>1,*</sup>, Tiejun Huang<sup>1</sup>  
<sup>1</sup>Peking University &nbsp;&nbsp; <sup>2</sup>Wuhan University of Technology &nbsp;&nbsp; (*Corresponding author)

- **Code**: [https://github.com/bguo9894/LACE](https://github.com/bguo9894/LACE)
- **Models (29 core checkpoints)**: [https://huggingface.co/bguo9894/LACE](https://huggingface.co/bguo9894/LACE)
- **Extended version**: arXiv (link will be added after paper finalization)

---

## Overview

![LACE Architecture](assets/architecture.png)

LACE replaces EVIF's implicit transformer/mutual-information fusion stage with **Bounded Evidence Projection**, **Joint Spatial Gating** (paired spatial gates $R_{\mathrm{evt}}^s, R_{\mathrm{ir}}^s$ with floor $\rho = 0.70$ and bias $2.0$), and **lattice-inspired explicit evidence composition** via shifted Soft Meet (Common Evidence $C^s$) and Soft Join (Reliable Union Evidence $J^s$).

![Qualitative Comparison](assets/qualitative_teaser.png)

## Key Camera-Ready Results (Epoch 80, 3 Seeds, 4,863 Held-Out Frames)

| Condition | Method | CE $\downarrow$ | EN $\uparrow$ | MI $\uparrow$ | AG $\uparrow$ | SSIM $\uparrow$ | $Q_{CB}$ $\uparrow$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | EVIF | 3.4730 ± 0.0460 | **7.2443** ± 0.0075 | 1.8403 ± 0.0016 | **2.8966** ± 0.0190 | 1.0670 ± 0.0052 | 0.3720 ± 0.0024 |
| Clean | **LACE** | **3.3828** ± 0.0944 | **7.2443** ± 0.0019 | **1.8451** ± 0.0232 | 2.8843 ± 0.0219 | **1.0685** ± 0.0089 | **0.3747** ± 0.0016 |
| Event Avg. (3) | EVIF | 3.2382 | 7.1463 | 1.7974 | **2.8760** | 1.0440 | 0.3693 |
| Event Avg. (3) | **LACE** | **3.1336** | **7.1545** | **1.8058** | 2.8687 | **1.0449** | **0.3724** |
| IR Avg. (3) | EVIF | 2.8968 | 6.9647 | 1.7088 | **2.8877** | 1.0967 | 0.3614 |
| IR Avg. (3) | **LACE** | **2.7738** | **6.9849** | **1.7125** | 2.8849 | **1.0993** | **0.3665** |

On an NVIDIA RTX 5090 (FP32, TF32 off, batch size 1, 512×640), LACE uses **129,966 active fusion parameters** (vs. 2,951,276 for EVIF), **11,503.054 GFLOPs** end-to-end (vs. 11,520.954 total), and reduces median inference latency by **37.9%** (550.34 ms vs. 886.22 ms).

---

## 1. Installation

Tested with Python 3.10.20, PyTorch 2.11.0+cu128, and CUDA 12.8 on RTX 5090:

```bash
conda create -n lace python=3.10 -y
conda activate lace
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> Do **not** install PyTorch from an unpinned `requirements.txt`; install the CUDA 12.8 wheels first as shown above.

## 2. Dataset Preparation & Local Config Generation

See [data/README.md](data/README.md) for upstream KAIST-EVIF acquisition instructions and the 25 / 4 / 12 zero-leakage partition (`data/split_audit.json`). Once the KAIST-EVIF HDF5 directories exist under `<DATA_ROOT>`:

```bash
python scripts/prepare_configs.py \
  --data-root /path/to/KAIST_EVIF_data \
  --runs-root ./runs
```

This generates local absolute split lists under `data/splits_local/` and materialized JSON configs under `configs_local/` (`task1/`, `task2/`, and `task3/{train,holdout,development}/`).

## 3. Download Pretrained Checkpoints

All 29 core checkpoints (`stage1/task1_e2vid_ep83.pth`, `stage2/task2_efnet_deblur_ep240_seed123.pth`, and 27 Stage 3 Epoch-80 checkpoints across 9 families × 3 seeds) are hosted at [https://huggingface.co/bguo9894/LACE](https://huggingface.co/bguo9894/LACE) and tracked by `checkpoints/SHA256SUMS`.

```bash
# Download all 29 weights (~3.2 GB) and verify SHA-256 checksums
python scripts/download_checkpoints.py --verify

# Or download only LACE (Stage 1 + Stage 2 + lace_seed{0,1,2}_ep80)
python scripts/download_checkpoints.py --group lace --verify
```

See [checkpoints/README.md](checkpoints/README.md) for the full checkpoint table.

## 4. Quick Start: Evaluate Pretrained Checkpoints

Run single-case evaluation on the full 4,863-frame holdout set (automatically computing shard inference, VIFB metrics, shard merge, and the 1,000-frame slice):

```bash
GPU=0 bash scripts/run_full_eval.sh lace_seed0 clean
```

To evaluate all 142 camera-ready cases and reproduce the 3-seed summary tables:

```bash
GPU=0 bash scripts/run_full_eval.sh
```

Run zero-training inference cost/FLOPs and paired clean-vs-corrupt reliability diagnostics:

```bash
GPU=0 bash scripts/run_all_analyses.sh
```

Individual analysis scripts under `analysis/` also support `flops_counter.py`, `checkpoint_gradients_readonly.py`, `summarize_gradients.py`, `edge_and_smoothing_sweep.py`, and `make_qualitative_grid.py`.

## 5. Full 3-Stage Training From Scratch

1. **Stage 1 (Event Reconstruction)** — requires E2VID initialization weights (`update_reconstruction_model.pth` from [event_cnn_minimal](https://github.com/TimoStoff/event_cnn_minimal)):
   ```bash
   GPU=0 bash scripts/train_stage1.sh configs_local/task1/e2vid.json
   ```
2. **Stage 2 (Event-Guided IR Deblurring, 240 epochs, bf16)**:
   ```bash
   GPU=0 bash scripts/train_stage2.sh configs_local/task2/efnet_deblur.json ./runs/stage2/task2_efnet_deblur
   ```
3. **Stage 3 (Task 3 Fusion Families, 80 epochs, FP32, seeds 0/1/2)**:
   ```bash
   GPU=0 bash scripts/train_stage3.sh lace_seed0
   ```

## 6. Verification & Tests

Run the CPU unit test suite (requires no GPU or KAIST HDF5 data):

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run model instantiation + `strict=True` checkpoint loading preflight:

```bash
python tests/gpu_preflight_check.py --device cuda --checkpoints-dir checkpoints
```

## License & Acknowledgments

Released under the [MIT License](LICENSE). Built on top of EVIF (CVPR 2024), event_cnn_minimal (E2VID), EFNet, SeAFusion, PerceptualSimilarity, VIFB, and KAIST; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions and notices.

## Citation

```bibtex
@inproceedings{guo2027lace,
  title={Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception},
  author={Guo, Bingrui and Liang, Hanwen and Liu, Wenxuan and Yu, Zhaofei and Huang, Tiejun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
