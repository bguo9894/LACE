# Third-Party Notices and Attribution

Original LACE modules, evaluation/analysis tooling, and camera-ready experiment scripts in this repository are licensed under the MIT License (`LICENSE`). Several upstream components and benchmarks are incorporated or adapted from third-party works listed below and remain subject to their respective upstream terms and attribution requirements:

## 1. EVIF (CVPR 2024)
- **Reference**: Geng et al., *Event-based Visible and Infrared Fusion via Multi-task Collaboration*, CVPR 2024.
- **Role**: Three-stage task scaffolding (`task1/`, `task2/`, `task3/`), `Full_fusion_model`, training/data-loading skeleton, and KAIST synthetic data preparation pipeline.

## 2. event_cnn_minimal / E2VID & events_contrast_maximization
- **Reference**: Stoffregen et al., *Reducing the Sim-to-Real Gap for Event Cameras*, ECCV 2020; Rebecq et al., *High Speed and High Dynamic Range Video with an Event Camera*, TPAMI 2021.
- **Repository**: [TimoStoff/event_cnn_minimal](https://github.com/TimoStoff/event_cnn_minimal)
- **Role**: Stage 1 recurrent event-to-grayscale reconstruction (`FlowNet` / `E2VIDRecurrent`), PyTorch template training utilities, and `events_contrast_maximization/` voxel conversion helpers.

## 3. EFNet
- **Reference**: Sun et al., *Event-Based Fusion for Motion Deblurring with Cross-modal Attention*, ECCV 2022.
- **Repository**: [AHupuJR/EFNet](https://github.com/AHupuJR/EFNet)
- **Role**: Event-guided infrared deblurring backbone (`task2/model/ref_EFNet_arch.py`, `task3/model/ref_EFNet_arch.py`).

## 4. SeAFusion
- **Reference**: Tang et al., *Image fusion in the loop of high-level vision tasks: A semantic-aware real-time infrared and visible image fusion network*, Information Fusion 2022.
- **Repository**: [Linfeng-Tang/SeAFusion](https://github.com/Linfeng-Tang/SeAFusion)
- **Role**: Stage 3 fusion objective (`task3/model/ref_loss_SeAFusion.py`, `seafusion_loss`).

## 5. PerceptualSimilarity (LPIPS)
- **Reference**: Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018.
- **Locations**: `task1/PerceptualSimilarity/`, `task2/PerceptualSimilarity/`, `task3/PerceptualSimilarity/`
- **Upstream License (BSD 2-Clause)**:

```text
Copyright (c) 2018, Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, Oliver Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## 6. VIFB (Visible and Infrared Image Fusion Benchmark)
- **Reference**: Zhang et al., *VIFB: A Visible and Infrared Image Fusion Benchmark*, CVPRW 2020.
- **Repository**: [xingchenzhang/VIFB](https://github.com/xingchenzhang/VIFB)
- **Role**: Reference MATLAB metric definitions re-implemented in Python in `evaluation/vifb_metrics.py` (`CE`, `EN`, `MI`, `AG`, `SSIM`, Chen-Blum `Q_CB`).

## 7. KAIST Multispectral Pedestrian Dataset
- **Reference**: Hwang et al., *Multispectral Pedestrian Detection: Benchmark Dataset and Baseline*, CVPR 2015.
- **Role**: Underlying visible/LWIR pedestrian sequences from which EVIF's synthetic event/blur HDF5 data were derived. Raw datasets are not redistributed in this repository.
