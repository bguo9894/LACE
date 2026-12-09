# Released Checkpoints (29 Core Models)

All 29 core pretrained weights for LACE (AAAI 2027 Camera-Ready) are hosted on Hugging Face Hub:

- **Model Repository**: [https://huggingface.co/bguo9894/LACE](https://huggingface.co/bguo9894/LACE)

## Download & SHA-256 Verification

```bash
# Download all 29 core checkpoints (~3.2 GB) and verify SHA-256 checksums
python scripts/download_checkpoints.py --verify

# Or download only LACE (Stage 1 + Stage 2 + lace_seed{0,1,2}_ep80)
python scripts/download_checkpoints.py --group lace --verify

# Verify already-downloaded checkpoints offline
python scripts/download_checkpoints.py --verify-only
```

## Checkpoint Catalog (`checkpoints/SHA256SUMS`)

| File | Stage | Description |
|---|---|---|
| `stage1/task1_e2vid_ep83.pth` | Stage 1 | Frozen Event-to-Grayscale Reconstruction (`FlowNet`, Epoch 83, trained strictly on the 25 train sequences) |
| `stage2/task2_efnet_deblur_ep240_seed123.pth` | Stage 2 | Frozen Event-Guided IR Deblurring (`Full_deblur_model`, Epoch 240 `model_best.pth`, `bf16`, seed 123) |
| `stage3/evif_seed{0,1,2}_ep80.pth` | Stage 3 | Baseline EVIF (`Full_fusion_model`, Epoch 80, seeds 0/1/2) |
| `stage3/lace_seed{0,1,2}_ep80.pth` | Stage 3 | **Proposed LACE** (`Full_lattice_calibrated_fusion_model`, Epoch 80, seeds 0/1/2) |
| `stage3/concat_seed{0,1,2}_ep80.pth` | Stage 3 | Parameter-matched control: Concat-conv (Epoch 80, seeds 0/1/2) |
| `stage3/spatial_gate_seed{0,1,2}_ep80.pth` | Stage 3 | Parameter-matched control: Spatial gating (Epoch 80, seeds 0/1/2) |
| `stage3/attention_seed{0,1,2}_ep80.pth` | Stage 3 | Parameter-matched control: Reliability-weighted attention (Epoch 80, seeds 0/1/2) |
| `stage3/no_reg_seed{0,1,2}_ep80.pth` | Stage 3 | Ablation: LACE w/o active lattice regularization (Epoch 80, seeds 0/1/2) |
| `stage3/no_reliability_seed{0,1,2}_ep80.pth` | Stage 3 | Ablation: LACE w/o spatial gates (`R=1`) (Epoch 80, seeds 0/1/2) |
| `stage3/no_meet_seed{0,1,2}_ep80.pth` | Stage 3 | Ablation: LACE w/o Soft Meet branch (Epoch 80, seeds 0/1/2) |
| `stage3/no_join_seed{0,1,2}_ep80.pth` | Stage 3 | Ablation: LACE w/o Soft Join branch (Epoch 80, seeds 0/1/2) |

> **Note on optional intermediate & sensitivity runs**: To keep the hosted bundle compact (~3.2 GB), intermediate `lace_seed{0,1,2}` epochs (`1, 20, 40` used in the read-only gradient audit) and the 5 single-seed development sensitivity checkpoints (`configs/task3/sensitivity/`) are not included in this 29-file core bundle. Both can be reproduced deterministically from scratch using `configs/task3/` (`configs/task3/core/lace.json` automatically saves `checkpoint-epoch1.pth` and `save_period=10` epochs).
