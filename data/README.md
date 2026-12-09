# LACE Dataset Splits, Manifests & Upstream Acquisition

> **Important**: We do **not** redistribute raw KAIST Multispectral Pedestrian data or the ~392 GB EVIF synthetic KAIST HDF5 files. You must obtain the dataset directly from the upstream authors and generate local path configs via `scripts/prepare_configs.py`.

## 1. Upstream Data Acquisition

LACE follows the synthetic KAIST-EVIF data pipeline introduced by **EVIF** (Geng et al., *Event-based Visible and Infrared Fusion via Multi-task Collaboration*, CVPR 2024):

1. Obtain the KAIST synthetic HDF5 dataset (`evt_rec_h5_dataset` and `infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy`, ~392 GB total) provided by the **EVIF** (Mengyue Geng et al., CVPR 2024, pp. 26929–26939) authors via their [KAIST synthetic dataset archive](https://pan.baidu.com/s/1-KVYVTu0oxA_RzzwrylmFg?pwd=5rke) (and their [mirror of the original KAIST dataset files](https://pan.baidu.com/s/1GW-dXjXBaubee2-MrPtpsA?pwd=k38d), or the original KAIST Multispectral Pedestrian repository at [rgbt-ped-detection](https://github.com/SoonminHwang/rgbt-ped-detection/tree/master/data)).
2. Keep the original directory names under your chosen `<DATA_ROOT>` (note that `infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy` retains the upstream spelling):

```text
<DATA_ROOT>/
├── evt_rec_h5_dataset/
│   ├── set00/Visible_V000/data.h5
│   └── ...
└── infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy/
    ├── set00/LWIR_V000/data.h5
    └── ...
```

## 2. Zero-Leakage 25 / 4 / 12 Sequence Split

All 41 KAIST-derived sequences are strictly partitioned without sequence overlap (`data/split_audit.json`):

| Split | Sequences | Aligned Frames | Sequence Keys |
|---|---:|---:|---|
| **Train** | 25 | 6,733 | `set00`–`set05` |
| **Development** | 4 | 1,309 | `set07/V002`, `set08/V000`–`V002` |
| **Holdout Test** | 12 | 4,863 | `set06`, `set07/V000`–`V001`, `set09`–`set11` |

`data/split_audit.json` is preserved byte-for-byte with SHA-256 `b964ecb527a6ef8851065de843fa44d34f8f61a21f891fbcf78e20ff5365b344` (matching the Technical Supplement) and is verified automatically by Stage 2/3 training and evaluation scripts.

## 3. Deterministic Evaluation Frame Manifests (`data/manifests/`)

| File | Frames | Purpose |
|---|---:|---|
| `holdout_all.txt` | 4,863 | Full holdout test evaluation (Paper Tables 1–3) |
| `holdout1000_seed123.txt` | 1,000 | Deterministic 1,000-frame random slice (seed 123) |
| `severity120_seed123.txt` | 120 | Multi-severity paired reliability subset |
| `development_all1309.txt` | 1,309 | Full development set (hyperparameter sensitivity) |
| `gradient_development8_seed123.txt` | 8 | Read-only gradient norm audit subset |
| `diagnostic20_seed123.txt` | 20 | Compact qualitative visual inspection subset |

## 4. Controlled Inference-Time Corruptions

Corruptions are applied strictly at evaluation time using per-frame seed `123 + frame_index`:

- **Event Corruptions**: `event_dropout` (`p = 0.30` independent voxel-entry dropout), `event_noise` (Gaussian voxel noise `sigma = 0.03`), `hot_pixels` (`0.3%` spatial hot pixels, noise scale `0.5`).
- **Infrared Corruptions**: `ir_blur` (`7x7` average blur), `low_light` (post-normalization scaling by `0.35`), `overexposure` (clamping values above the 80th percentile to the sample maximum).

## 5. HDF5 Index Cache & Read-Only Rule

Stage 2 and Stage 3 loaders require `start_idx`, `mid_idx`, and `end_idx` attributes on each `blur_images` dataset inside deblur HDF5 files (written automatically if you run a single-worker `'r+'` cache pass once on newly generated HDF5 files; pre-built EVIF HDF5 archives typically already contain them). For all normal multi-worker training and evaluation, HDF5 files are opened strictly in read-only `'r'` mode with `HDF5_USE_FILE_LOCKING=FALSE`.
