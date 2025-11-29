# PoseEstimationWithMobileNet Architecture

This document explains the core neural network architecture in `models/with_mobilenet.py` for detecting human body keypoints.

## What It Does (High Level)

The model takes an image as input and outputs:
1. **Heatmaps** (19 channels) - One heat map per body keypoint (nose, eyes, ears, shoulders, etc.) + 1 background
2. **PAFs** (38 channels) - Part Affinity Fields that encode limb connections between keypoints

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    INPUT IMAGE (H×W×3)                              │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│               1. MobileNet BACKBONE (self.model)                    │
│    ┌──────────────────────────────────────────────────────────┐     │
│    │  Conv 3→32 (stride 2)                                    │     │
│    │  DepthwiseConv 32→64                                     │     │
│    │  DepthwiseConv 64→128 (stride 2)                         │     │
│    │  DepthwiseConv 128→128                                   │     │
│    │  DepthwiseConv 128→256 (stride 2)                        │     │
│    │  DepthwiseConv 256→256                                   │     │
│    │  DepthwiseConv 256→512                                   │     │
│    │  DepthwiseConv 512→512 (dilation=2) ← dilated conv       │     │
│    │  DepthwiseConv 512→512 ×4                                │     │
│    └──────────────────────────────────────────────────────────┘     │
│    Output: Feature maps at 1/8 resolution (stride 8)                │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    2. CPM Module (self.cpm)                         │
│    ┌──────────────────────────────────────────────────────────┐     │
│    │  Align: 1×1 conv (512 → 128)                             │     │
│    │  Trunk: 3× DepthwiseConv (residual path)                 │     │
│    │  Output: x + trunk(x)  ← residual connection             │     │
│    └──────────────────────────────────────────────────────────┘     │
│    Reduces channels: 512 → 128                                      │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                3. INITIAL STAGE (self.initial_stage)                │
│    ┌──────────────────────────────────────────────────────────┐     │
│    │  Trunk: 3× Conv layers                                   │     │
│    │           ┌──────────────────┐                           │     │
│    │           ▼                  ▼                           │     │
│    │  Heatmaps Head          PAFs Head                        │     │
│    │  (128→512→19)          (128→512→38)                      │     │
│    └──────────────────────────────────────────────────────────┘     │
│    Output: Initial predictions for 19 keypoints + 38 PAF channels   │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│              4. REFINEMENT STAGES (self.refinement_stages)          │
│    ┌──────────────────────────────────────────────────────────┐     │
│    │  Input: Concat(backbone_features, prev_heatmaps, prev_pafs)    │
│    │         = 128 + 19 + 38 = 185 channels                   │     │
│    │                                                          │     │
│    │  5× RefinementStageBlock (with dilated convolutions)     │     │
│    │           ┌──────────────────┐                           │     │
│    │           ▼                  ▼                           │     │
│    │  Refined Heatmaps     Refined PAFs                       │     │
│    └──────────────────────────────────────────────────────────┘     │
│    Improves predictions using context from previous stage           │
└───────────────────────────┬─────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       OUTPUT                                        │
│    [stage1_heatmaps, stage1_pafs, stage2_heatmaps, stage2_pafs]    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Key Components Explained

### 1. MobileNet Backbone (`self.model`)

```python
self.model = nn.Sequential(
    conv(     3,  32, stride=2, bias=False),
    conv_dw( 32,  64),
    conv_dw( 64, 128, stride=2),
    conv_dw(128, 128),
    conv_dw(128, 256, stride=2),
    conv_dw(256, 256),
    conv_dw(256, 512),  # conv4_2
    conv_dw(512, 512, dilation=2, padding=2),
    conv_dw(512, 512),
    conv_dw(512, 512),
    conv_dw(512, 512),
    conv_dw(512, 512)   # conv5_5
)
```

**Purpose:** Extract visual features from the input image.

**Key features:**
- Uses **depthwise separable convolutions** (`conv_dw`) - much more efficient than standard convolutions
- Reduces spatial resolution by 8× total (3 stride-2 layers)
- One layer uses **dilation=2** for larger receptive field without more parameters

**What is a Depthwise Separable Convolution?**

A standard convolution combines spatial filtering and channel mixing in one step. Depthwise separable convolutions split this into two steps:

1. **Depthwise Conv**: Apply a separate filter to each input channel
2. **Pointwise Conv**: 1×1 convolution to mix channels

This reduces computation by ~8-9× with minimal accuracy loss.

```
Standard Conv:     Depthwise Separable Conv:
                   
Input ──────┐      Input ──────┐
            │                  │
         [Conv]             [DepthwiseConv]  (spatial filtering)
            │                  │
            ▼               [PointwiseConv]  (channel mixing)
         Output                │
                               ▼
                            Output
```

---

### 2. CPM Module (Convolutional Pose Machine)

```python
class Cpm(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.align = conv(in_channels, out_channels, kernel_size=1, padding=0, bn=False)
        self.trunk = nn.Sequential(
            conv_dw_no_bn(out_channels, out_channels),
            conv_dw_no_bn(out_channels, out_channels),
            conv_dw_no_bn(out_channels, out_channels)
        )
        self.conv = conv(out_channels, out_channels, bn=False)

    def forward(self, x):
        x = self.align(x)
        x = self.conv(x + self.trunk(x))  # ← Residual connection!
        return x
```

**Purpose:** Bridge between the backbone and pose estimation heads.

**Key features:**
- **Aligns** features from 512 channels → 128 channels (reduces complexity)
- Uses **residual connection** (`x + trunk(x)`) for better gradient flow
- `conv_dw_no_bn` uses ELU activation instead of ReLU (smoother gradients)

---

### 3. Initial Stage - First Predictions

```python
class InitialStage(nn.Module):
    def __init__(self, num_channels, num_heatmaps, num_pafs):
        super().__init__()
        self.trunk = nn.Sequential(
            conv(num_channels, num_channels, bn=False),
            conv(num_channels, num_channels, bn=False),
            conv(num_channels, num_channels, bn=False)
        )
        self.heatmaps = nn.Sequential(
            conv(num_channels, 512, kernel_size=1, padding=0, bn=False),
            conv(512, num_heatmaps, kernel_size=1, padding=0, bn=False, relu=False)
        )
        self.pafs = nn.Sequential(
            conv(num_channels, 512, kernel_size=1, padding=0, bn=False),
            conv(512, num_pafs, kernel_size=1, padding=0, bn=False, relu=False)
        )

    def forward(self, x):
        trunk_features = self.trunk(x)
        heatmaps = self.heatmaps(trunk_features)  # → 19 channels
        pafs = self.pafs(trunk_features)          # → 38 channels
        return [heatmaps, pafs]
```

**Purpose:** Produce first estimates of keypoint locations and connections.

**Key features:**
- Shared trunk processes features for both outputs
- Two separate heads for heatmaps and PAFs
- No activation on final layer (raw predictions)

---

### 4. Refinement Stages - Iterative Improvement

```python
class RefinementStage(nn.Module):
    def __init__(self, in_channels, out_channels, num_heatmaps, num_pafs):
        super().__init__()
        self.trunk = nn.Sequential(
            RefinementStageBlock(in_channels, out_channels),
            RefinementStageBlock(out_channels, out_channels),
            RefinementStageBlock(out_channels, out_channels),
            RefinementStageBlock(out_channels, out_channels),
            RefinementStageBlock(out_channels, out_channels)
        )
        # ... heatmaps and pafs heads similar to InitialStage
```

**Purpose:** Refine predictions using context from previous stage.

**How it works:**
```python
for refinement_stage in self.refinement_stages:
    stages_output.extend(
        refinement_stage(torch.cat([backbone_features, stages_output[-2], stages_output[-1]], dim=1)))
```

- **Concatenates**: backbone features (128) + previous heatmaps (19) + previous PAFs (38) = 185 channels
- Uses this combined context to **refine** the predictions
- Each `RefinementStageBlock` uses **dilated convolutions** for larger receptive field

**RefinementStageBlock with Residual Connection:**
```python
def forward(self, x):
    initial_features = self.initial(x)
    trunk_features = self.trunk(initial_features)
    return initial_features + trunk_features  # ← Residual!
```

---

## Output Format

The model returns a **list** of tensors:

```python
[heatmaps_stage1, pafs_stage1, heatmaps_stage2, pafs_stage2, ...]
```

| Output | Shape | Description |
|--------|-------|-------------|
| Heatmaps | (B, 19, H/8, W/8) | Probability of each keypoint at each location |
| PAFs | (B, 38, H/8, W/8) | Direction vectors connecting adjacent keypoints |

### Keypoint Heatmaps (19 channels)

Each channel represents the probability of finding a specific body part:

| Index | Keypoint |
|-------|----------|
| 0 | Nose |
| 1 | Neck |
| 2-4 | Right arm (shoulder, elbow, wrist) |
| 5-7 | Left arm (shoulder, elbow, wrist) |
| 8-10 | Right leg (hip, knee, ankle) |
| 11-13 | Left leg (hip, knee, ankle) |
| 14-15 | Eyes (right, left) |
| 16-17 | Ears (right, left) |
| 18 | Background |

### Part Affinity Fields (38 channels)

PAFs encode the direction from one keypoint to an adjacent keypoint (19 limbs × 2 for x,y direction):

```
Limb connections:
Neck → Nose, Neck → RShoulder, Neck → LShoulder,
RShoulder → RElbow, RElbow → RWrist, ...
```

---

## Why This Design?

| Design Choice | Benefit |
|--------------|---------|
| **MobileNet backbone** | Lightweight, efficient feature extraction |
| **Depthwise separable convs** | 8-9× fewer parameters than regular convs |
| **Multi-stage refinement** | Each stage corrects errors from the previous one |
| **Dilated convolutions** | Large receptive field without downsampling |
| **Residual connections** | Better training, prevents vanishing gradients |
| **Stride 8 output** | Good balance between resolution and computation |

---

## Model Size & Complexity

| Component | Parameters | % of Total |
|-----------|------------|------------|
| Backbone (MobileNet) | ~1.3M | ~65% |
| CPM Module | ~0.2M | ~10% |
| Initial Stage | ~0.3M | ~15% |
| Refinement Stage(s) | ~0.2M each | ~10% |
| **Total** | **~2M** | 100% |

This architecture achieves a good balance between **accuracy** and **efficiency**, making it suitable for real-time pose estimation on resource-constrained devices.

---

## Usage Example

```python
from models.with_mobilenet import PoseEstimationWithMobileNet

# Create model with 1 refinement stage
model = PoseEstimationWithMobileNet(num_refinement_stages=1)

# Input: batch of images (B, 3, H, W)
# H, W should be divisible by 8
images = torch.randn(1, 3, 368, 368)

# Forward pass
outputs = model(images)
# outputs = [heatmaps_s1, pafs_s1, heatmaps_s2, pafs_s2]

# Get final predictions (last stage)
final_heatmaps = outputs[-2]  # Shape: (1, 19, 46, 46)
final_pafs = outputs[-1]       # Shape: (1, 38, 46, 46)
```

