<div align="center">

# Med-AGCNet

### Adaptive Global Context Network for Medical Image Classification

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-2563EB?style=for-the-badge)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-7C3AED?style=for-the-badge)
![Medical Imaging](https://img.shields.io/badge/Medical_Imaging-0891B2?style=for-the-badge)
![Explainable AI](https://img.shields.io/badge/Explainable_AI-059669?style=for-the-badge)

![Version](https://img.shields.io/github/v/release/mahmmooudian/Med-AGCNet)
![License](https://img.shields.io/github/license/mahmmooudian/Med-AGCNet)
![Status](https://img.shields.io/badge/Status-Research_Implementation-blue)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)

**Deep Learning | Computer Vision | Medical Imaging |
Adaptive Feature Fusion | Explainable Artificial Intelligence**

A research-oriented deep learning architecture integrating
local convolutional representations, large receptive-field modeling,
global context attention, and adaptive channel-wise feature fusion
within a reproducibility-oriented experimental framework.

[Architecture](#high-level-architecture) ·
[Mathematical Formulation](#adaptive-global-context-block) ·
[Training](#training-architecture) ·
[Evaluation](#evaluation-framework) ·
[Results](#recorded-reference-results) ·
[Explainability](#explainable-ai-with-grad-cam) ·
[Installation](#quick-start) ·
[Citation](#citation)

</div>

---

## Executive Summary

Med-AGCNet is a research-oriented convolutional neural network
designed to investigate complementary spatial and contextual
representations for medical image classification.

The central architectural component is the Adaptive Global
Context Block, referred to as AGCB.

Each block integrates three complementary representation pathways:

1. Local depthwise convolutional feature extraction.
2. Large receptive-field depthwise convolution.
3. Lightweight global context attention.

The resulting feature representations are combined through
a learned, channel-wise adaptive fusion mechanism and
refined through residual feature integration.

The repository provides an executable experimental workflow
covering:

- Dataset structure validation.
- Image preprocessing and augmentation.
- Supervised deep learning.
- Class-imbalance management.
- Validation-based model selection.
- Binary classification-threshold optimization.
- Test-set evaluation.
- Baseline architecture comparisons.
- Component-level ablation studies.
- Grad-CAM-based qualitative interpretation.
- Checkpoint management.
- Numerical and graphical experiment exports.
- Research report generation.

The implementation is designed for local Python execution
and notebook-oriented experimentation.

This repository represents the original Med-AGCNet
research implementation.

It is distinct from the separate
[Med-AGCNet-V2](https://github.com/mahmmooudian/Med-AGCNet-V2)
repository.

Features, experimental results and validation evidence
from the second-generation implementation are not
automatically attributable to this original version.

> Med-AGCNet is intended for research and educational use only.
> It is not a clinically validated diagnostic system or
> certified medical device.

---

## Research Motivation

Medical image classification involves visual information
at different spatial scales.

Fine-grained patterns, broader anatomical structures,
and global image context can contribute differently
to a learned classification representation.

A conventional convolutional architecture generally builds
its effective receptive field through stacked spatial
operations.

Med-AGCNet investigates whether explicit integration
of local, large receptive-field and globally contextual
features provides a useful alternative representation
design.

The architecture is motivated by the following research
questions:

- How can complementary spatial representations be
  integrated within a single convolutional block?

- How can large receptive fields be incorporated without
  using dense large-kernel convolution at every stage?

- How can global contextual information influence
  channel-wise feature representations?

- How can different feature branches be combined
  adaptively rather than through fixed addition alone?

- How can individual architectural components be
  investigated through controlled ablation experiments?

- How can classification behavior be inspected through
  transparent metrics and qualitative explanations?

These questions motivate the architectural design.

They do not, by themselves, establish model superiority,
clinical effectiveness, or generalization to unseen
medical institutions and imaging modalities.

---

## Engineering Problem

| Engineering Challenge | Implemented Response |
|---|---|
| Local visual detail | Depthwise local convolution |
| Wider spatial relationships | Large-kernel depthwise convolution |
| Global feature dependencies | Spatial attention and contextual aggregation |
| Complementary feature streams | Channel-wise adaptive fusion |
| Information preservation | Residual feature integration |
| Hierarchical feature learning | Four representation stages |
| Unequal class distributions | Weighted loss and optional weighted sampling |
| Binary decision sensitivity | Validation-based threshold optimization |
| Model selection | Validation-based checkpoint selection |
| Limited model interpretability | Grad-CAM |
| Architecture assessment | Baseline comparison and ablation |
| Experiment traceability | Saved configurations, metrics and predictions |
| Hardware variability | CPU, CUDA and MPS device selection |
| Reproducibility | Seed management and environment recording |

---

## System Characteristics

| Dimension | Implementation |
|---|---|
| Application type | Deep learning research framework |
| Primary task | Medical image classification |
| Programming language | Python |
| Deep learning framework | PyTorch |
| Architectural family | Convolutional neural network |
| Core architectural unit | Adaptive Global Context Block |
| Spatial modeling | Depthwise convolution |
| Global modeling | Attention-weighted context aggregation |
| Fusion mechanism | Independent sigmoid channel gates |
| Feature refinement | Pointwise convolution and residual addition |
| Default image resolution | 224 × 224 |
| Default input channels | 3 |
| Default output classes | 2 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Objective | Cross-entropy classification loss |
| Default imbalance strategy | Weighted loss |
| Model selection | Validation-based |
| Default selection metric | Balanced accuracy |
| Explainability | Grad-CAM |
| Experiment interface | CLI and Python experiment API |
| Model persistence | PyTorch checkpoints |
| Current package structure | Single-file research implementation |
| Software license | MIT |
| Latest published release | v1.0.1 |

---

## High-Level Architecture

```mermaid
flowchart TB

    subgraph INPUT["01 - Experimental Inputs"]
        NPZ["PneumoniaMNIST NPZ"]
        FOLDER["ImageFolder Dataset"]
        SYNTHETIC["Synthetic Dataset"]
        CONFIG["Experiment Configuration"]
    end

    subgraph DATA["02 - Data Layer"]
        VALIDATE["Dataset Structure Validation"]
        TRANSFORM["Preprocessing and Augmentation"]
        LOADER["Train / Validation / Test Loaders"]
        BALANCE["Class-Imbalance Strategy"]

        VALIDATE --> TRANSFORM
        TRANSFORM --> LOADER
        BALANCE --> LOADER
    end

    subgraph MODEL["03 - Neural Architecture"]
        STEM["Convolutional Stem"]
        STAGES["Four AGCB Stages"]
        POOL["Global Average Pooling"]
        HEAD["Classification Head"]

        STEM --> STAGES --> POOL --> HEAD
    end

    subgraph TRAIN["04 - Experimental Engine"]
        LOSS["Cross-Entropy Loss"]
        OPTIMIZER["AdamW"]
        SCHEDULER["Cosine Annealing"]
        VALIDATION["Validation Evaluation"]
        THRESHOLD["Threshold Search"]
        CHECKPOINT["Best Model State"]

        LOSS --> OPTIMIZER
        SCHEDULER --> OPTIMIZER
        VALIDATION --> THRESHOLD
        THRESHOLD --> CHECKPOINT
    end

    subgraph EVAL["05 - Research Evaluation"]
        TEST["Test Evaluation"]
        METRICS["Classification Metrics"]
        BASELINE["Baseline Comparison"]
        ABLATION["Ablation Study"]
        CAM["Grad-CAM"]
    end

    subgraph OUTPUT["06 - Experiment Artifacts"]
        WEIGHTS["Model Checkpoint"]
        HISTORY["Training History"]
        RESULTS["Metrics and Predictions"]
        FIGURES["Research Figures"]
        REPORT["Markdown Research Report"]
    end

    NPZ --> VALIDATE
    FOLDER --> VALIDATE
    SYNTHETIC --> TRANSFORM
    CONFIG --> LOADER
    CONFIG --> TRAIN

    LOADER --> STEM
    HEAD --> LOSS
    HEAD --> VALIDATION

    CHECKPOINT --> TEST
    CHECKPOINT --> WEIGHTS
    CHECKPOINT --> CAM

    TEST --> METRICS
    TRAIN --> HISTORY
    METRICS --> RESULTS
    BASELINE --> RESULTS
    ABLATION --> RESULTS
    CAM --> FIGURES
    RESULTS --> REPORT
    HISTORY --> REPORT

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef data fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef model fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef train fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef evaluation fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class NPZ,FOLDER,SYNTHETIC,CONFIG input
    class VALIDATE,TRANSFORM,LOADER,BALANCE data
    class STEM,STAGES,POOL,HEAD model
    class LOSS,OPTIMIZER,SCHEDULER,VALIDATION,THRESHOLD,CHECKPOINT train
    class TEST,METRICS,BASELINE,ABLATION,CAM evaluation
    class WEIGHTS,HISTORY,RESULTS,FIGURES,REPORT output
```

The architecture describes logical responsibilities
within the research implementation.

The current repository retains these responsibilities
inside a single executable Python module:

[`med_agcnet_research.py`](med_agcnet_research.py)

The logical component separation should not be confused
with an independently packaged, multi-module software
architecture.

---

## Neural Network Architecture

### 1. Input Representation

The input batch is represented as:

```math
X \in \mathbb{R}^{B \times C \times H \times W}
```

where:

- B denotes the batch size.
- C denotes the number of input channels.
- H denotes image height.
- W denotes image width.

The default input representation uses:

| Parameter | Default |
|---|---:|
| Channels | 3 |
| Height | 224 |
| Width | 224 |
| Batch size | 32 |

Grayscale NPZ images are converted into RGB representations
before image transformation.

The three-channel representation does not introduce new
independent imaging information into grayscale source images.

### 2. Convolutional Stem

The convolutional stem consists of:

- 7 × 7 convolution.
- Stride of 2.
- Padding of 3.
- Batch normalization.
- GELU activation.
- 3 × 3 max pooling with stride 2.

Its primary responsibility is initial spatial feature
extraction and resolution reduction.

### 3. Hierarchical Feature Stages

The default model uses four stages:

| Stage | Channels | AGCB Blocks | Large-RF Kernel |
|---|---:|---:|---:|
| Stage 1 | 32 | 1 | 7 × 7 |
| Stage 2 | 64 | 2 | 7 × 7 |
| Stage 3 | 128 | 2 | 9 × 9 |
| Stage 4 | 256 | 1 | 9 × 9 |

The complete architecture contains six AGCB blocks.

Between consecutive stages, a stride-2 convolution
reduces spatial dimensions while increasing the
feature-channel capacity.

### 4. Tensor Shape Progression

For a default 224 × 224 input:

| Operation | Output Tensor |
|---|---|
| Input | B × 3 × 224 × 224 |
| Stem convolution | B × 32 × 112 × 112 |
| Stem max pooling | B × 32 × 56 × 56 |
| Stage 1 | B × 32 × 56 × 56 |
| Stage 2 | B × 64 × 28 × 28 |
| Stage 3 | B × 128 × 14 × 14 |
| Stage 4 | B × 256 × 7 × 7 |
| Adaptive average pooling | B × 256 × 1 × 1 |
| Flatten | B × 256 |
| Classification head | B × K |

K denotes the number of output classes.

```mermaid
flowchart TD

    A["Input: 3 × 224 × 224"]
    B["Stem Conv: 32 × 112 × 112"]
    C["MaxPool: 32 × 56 × 56"]
    D["Stage 1: 32 × 56 × 56"]
    E["Stage 2: 64 × 28 × 28"]
    F["Stage 3: 128 × 14 × 14"]
    G["Stage 4: 256 × 7 × 7"]
    H["Global Average Pooling"]
    I["256-Dimensional Representation"]
    J["K Class Logits"]

    A --> B --> C --> D --> E --> F --> G
    G --> H --> I --> J

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef stage fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef classifier fill:#14532d,stroke:#4ade80,color:#ffffff

    class A input
    class B,C,D,E,F,G stage
    class H,I,J classifier
```

The source architecture supports configurable stage widths
and block counts through the Python model constructor.

The main research CLI uses the default architecture
configuration.

---

## Adaptive Global Context Block

The Adaptive Global Context Block is the central
architectural component of Med-AGCNet.

It combines spatially local features, wider receptive-field
features and globally conditioned representations.

### Block Architecture

```mermaid
flowchart TD

    X["Input Feature Tensor"]

    subgraph BRANCHES["Parallel Feature Extraction"]
        L["Local Depthwise Conv 3×3"]
        R["Large Depthwise Conv 7×7 or 9×9"]
        G["Global Context Attention"]
    end

    subgraph GATES["Adaptive Fusion Controller"]
        AVG["Global Average Pooling"]
        FC1["1×1 Feature Reduction"]
        ACT["GELU"]
        FC2["1×1 Gate Projection"]
        SIG["Sigmoid Gates"]

        AVG --> FC1 --> ACT --> FC2 --> SIG
    end

    X --> L
    X --> R
    X --> G
    X --> AVG

    L --> F["Channel-wise Weighted Sum"]
    R --> F
    G --> F
    SIG --> F

    F --> P["1×1 Conv + BN + GELU"]
    P --> ADD["Residual Addition"]
    X --> ADD
    ADD --> N["Batch Normalization"]
    N --> Y["Output Feature Tensor"]

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef branch fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef gate fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class X input
    class L,R,G branch
    class AVG,FC1,ACT,FC2,SIG,F gate
    class P,ADD,N,Y output
```

### 1. Local Convolution Branch

The local branch uses a 3 × 3 depthwise convolution
followed by batch normalization and GELU activation.

Its representation can be expressed as:

```math
F_l =
\operatorname{GELU}
\left(
\operatorname{BN}
\left(
\operatorname{DWConv}_{3 \times 3}(X)
\right)
\right)
```

Depthwise convolution applies spatial filtering
independently to individual feature channels.

This branch is intended to preserve fine-grained
spatial and texture-related representations.

### 2. Large Receptive-Field Branch

The large receptive-field branch applies a depthwise
convolution using a stage-specific kernel size.

```math
F_r =
\operatorname{GELU}
\left(
\operatorname{BN}
\left(
\operatorname{DWConv}_{k \times k}(X)
\right)
\right)
```

where:

```math
k \in \{7,9\}
```

The first two stages use 7 × 7 kernels.

The final two stages use 9 × 9 kernels.

The branch expands the direct spatial neighborhood
available to each convolutional operation.

It does not establish a measured effective receptive
field or guarantee improved classification performance.

### 3. Global Context Attention

The global context branch aggregates information across
all spatial positions of the input feature tensor.

A 1 × 1 convolution first generates a spatial attention
score map.

After flattening the spatial dimensions:

```math
s_i = W_a x_i + b_a
```

The attention scores are normalized across spatial
positions using softmax:

```math
a_i =
\frac{\exp(s_i)}
{\sum_{j=1}^{HW}\exp(s_j)}
```

The global context representation is computed as
an attention-weighted sum:

```math
z =
\sum_{i=1}^{HW}a_i x_i
```

where z belongs to the channel-dimensional feature space.

The resulting context vector is transformed through:

- 1 × 1 channel reduction.
- Layer normalization.
- GELU activation.
- 1 × 1 channel expansion.
- Sigmoid activation.

The hidden channel dimension is:

```math
d_g = \max(\lfloor C/8 \rfloor,16)
```

The resulting channel weights can be represented as:

```math
w_g =
\sigma
\left(
W_2
\operatorname{GELU}
\left(
\operatorname{LN}(W_1z+b_1)
\right)
+b_2
\right)
```

The globally conditioned feature tensor is:

```math
F_g = X \odot w_g
```

where the channel weights are broadcast across spatial
positions.

```mermaid
flowchart TD

    A["Feature Tensor: C × H × W"]
    A --> B["1×1 Attention Mask"]
    B --> C["Spatial Softmax"]
    A --> D["Flatten Spatial Features"]
    C --> E["Attention-weighted Aggregation"]
    D --> E
    E --> F["Global Context Vector"]
    F --> G["Channel Reduction"]
    G --> H["LayerNorm + GELU"]
    H --> I["Channel Expansion + Sigmoid"]
    I --> J["Channel-wise Feature Reweighting"]
    A --> J

    classDef context fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class C,E,F,G,H,I context
    class J output
```

This mechanism produces a global contextual summary
without constructing a dense pairwise spatial
self-attention matrix.

It should therefore be distinguished from conventional
full query-key-value self-attention.

### 4. Adaptive Feature Fusion

The fusion mechanism learns a separate channel-wise
gate for each enabled representation branch.

First, the original input is globally average pooled:

```math
q_c =
\frac{1}{HW}
\sum_{i=1}^{H}
\sum_{j=1}^{W}
X_{c,i,j}
```

The fusion hidden dimension is:

```math
d_f =
\max(\lfloor C/4 \rfloor,16)
```

The fusion controller applies two learned projections
with GELU and sigmoid activation:

```math
g =
\sigma
\left(
W_{f2}
\operatorname{GELU}
\left(W_{f1}q+b_{f1}\right)
+b_{f2}
\right)
```

For the complete architecture, the output gate vector
contains three channel-wise weight groups:

```math
g =
[g_l,g_r,g_g]
```

The fused representation is:

```math
F_{\mathrm{fused}} =
g_l \odot F_l
+
g_r \odot F_r
+
g_g \odot F_g
```

The gates are independently generated using sigmoid.

Consequently, their values belong to the interval
from zero to one, but their branch-wise sum is not
constrained to equal one.

In general:

```math
g_{l,c}+g_{r,c}+g_{g,c}
\neq 1
```

This is an independently gated weighted combination,
not a softmax-normalized convex mixture.

### 5. Fixed Fusion Alternative

When adaptive fusion is disabled, the implementation
uses the arithmetic mean of the enabled branches.

For n active branches:

```math
F_{\mathrm{fixed}} =
\frac{1}{n}
\sum_{j=1}^{n}F_j
```

This alternative is used by the no-fusion ablation
variant.

### 6. Residual Refinement

The fused features are projected through a pointwise
convolution, batch normalization and GELU:

```math
P =
\operatorname{GELU}
\left(
\operatorname{BN}
\left(
\operatorname{Conv}_{1 \times 1}
(F_{\mathrm{fused}})
\right)
\right)
```

The residual representation is then combined and
normalized:

```math
Y =
\operatorname{BN}
\left(X+P\right)
```

The block preserves input and output channel dimensions.

The residual connection allows the original representation
to contribute directly to the refined output.

---

## Classification Head

After the hierarchical feature stages, the model applies
adaptive global average pooling.

For feature maps with C channels:

```math
h_c =
\frac{1}{HW}
\sum_{i=1}^{H}
\sum_{j=1}^{W}
F_{c,i,j}
```

The classification head contains:

1. Flatten.
2. Layer normalization.
3. Dropout with probability 0.20.
4. Fully connected classification layer.

Its logits can be represented as:

```math
z =
W_c
\operatorname{Dropout}
\left(
\operatorname{LN}(h)
\right)
+b_c
```

During evaluation, dropout is disabled by evaluation mode.

The class probabilities are obtained through softmax:

```math
p_k =
\frac{\exp(z_k)}
{\sum_{j=1}^{K}\exp(z_j)}
```

The model forward method returns logits.

Softmax is applied in the prediction and evaluation
workflow rather than inside the classification head.

This distinction is important because PyTorch
CrossEntropyLoss expects unnormalized logits.

---

## Architectural Parameter Analysis

The default full architecture uses:

- Three input channels.
- Two output classes.
- Stage widths of 32, 64, 128 and 256.
- Stage block counts of 1, 2, 2 and 1.

Based on the layer definitions in the source code,
the analytically derived trainable parameter counts are:

| Component | Trainable Parameters |
|---|---:|
| Convolutional stem | 4,768 |
| Stage 1 | 6,433 |
| Stage 2, including transition | 48,258 |
| Stage 3, including transition | 174,242 |
| Stage 4, including transition | 469,409 |
| Classification head | 1,026 |
| **Total** | **704,136** |

The calculation includes trainable convolutional weights,
applicable biases, normalization affine parameters
and linear-layer parameters.

Non-trainable normalization buffers are excluded.

These counts are derived from the source architecture.

They are not measured runtime outputs from the recorded
PneumoniaMNIST experiment.

The implementation also provides a `count_parameters`
function for calculating the trainable parameter count
of an instantiated model:

```python
sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)
```

The actual parameter count depends on the selected
variant, input-channel count, output classes,
stage widths and block configuration.

---

## Computational Complexity

Let:

- H and W denote feature-map spatial dimensions.
- C denote the number of input channels.
- k denote the convolutional kernel size.
- M denote the number of output channels.
- n denote the number of active feature branches.

### Standard Convolution

Ignoring bias and normalization operations, the number
of convolutional weight parameters is:

```math
P_{\mathrm{standard}} =
k^2CM
```

Its approximate multiply-accumulate scaling is:

```math
O(HWk^2CM)
```

For simplicity, H and W here denote the output spatial
dimensions of the convolution.

### Depthwise Convolution

For depthwise convolution with one filter per channel:

```math
P_{\mathrm{depthwise}} =
k^2C
```

The corresponding scaling is:

```math
O(HWk^2C)
```

This reduces the channel-mixing cost of the spatial
convolution itself.

### Pointwise Convolution

A C-to-C pointwise convolution contains approximately:

```math
P_{\mathrm{pointwise}} = C^2
```

with computational scaling:

```math
O(HWC^2)
```

### Global Context Aggregation

The spatial mask and context aggregation operate
over HW spatial positions.

Their primary spatial computation scales as:

```math
O(HWC)
```

The additional channel transformation depends on
the configured context bottleneck dimension.

Unlike full spatial self-attention, the implemented
global context block does not require an explicit
HW-by-HW attention matrix.

### Adaptive Fusion

The application combines n enabled feature streams
through broadcast channel-wise multiplication
and addition.

Its spatial fusion scaling is approximately:

```math
O(nHWC)
```

Additional gate-generation cost depends on the
channel-wise fusion network.

### Complexity Summary

| Component | Primary Scaling |
|---|---|
| Local depthwise convolution | O(HWC × 9) |
| Large depthwise convolution | O(HWC × k²) |
| Global context aggregation | O(HWC), excluding channel transforms |
| Adaptive branch combination | O(nHWC) |
| Pointwise projection | O(HWC²) |
| Global average pooling | O(HWC) |

These expressions describe theoretical computational
relationships.

They do not constitute measured FLOP counts, latency,
memory-usage benchmarks, or hardware-specific
efficiency claims.

Formal comparative computational benchmarking
remains future work.

---

## Supported Dataset Formats

The research framework supports two primary
real-dataset representations and a synthetic
software-validation mode.

### 1. PneumoniaMNIST-Style NPZ

The NPZ adapter expects the following arrays:

```text
train_images
train_labels
val_images
val_labels
test_images
test_labels
```

Example:

```text
pneumoniamnist.npz
```

The implementation preserves the supplied
train, validation and test partitions.

It does not automatically regenerate the
official split.

The adapter supports individual image shapes
corresponding to:

- Two-dimensional grayscale images.
- Single-channel images with a trailing channel axis.
- RGB images with three trailing channels.

Grayscale images are converted to RGB.

For an NPZ label set consisting of zero and one,
the current implementation assigns the class names:

```text
0: normal
1: pneumonia
```

This mapping is appropriate only when the supplied
dataset follows the corresponding PneumoniaMNIST
label semantics.

Other binary NPZ datasets require careful review
because this naming convention is applied automatically.

### 2. ImageFolder Dataset

Custom datasets may follow the Torchvision
ImageFolder directory structure.

```text
dataset/
├── train/
│   ├── class_0/
│   └── class_1/
├── val/
│   ├── class_0/
│   └── class_1/
└── test/
    ├── class_0/
    └── class_1/
```

The current implementation checks that class
directory names are consistent across splits.

Torchvision is required for ImageFolder mode.

### 3. Synthetic Dataset

The project includes a deterministic synthetic
dataset implementation for software experimentation.

```python
SimpleFakeData
```

The default synthetic sample counts are:

| Split | Samples |
|---|---:|
| Training | 128 |
| Validation | 32 |
| Test | 32 |

Synthetic images are generated from pseudo-random
pixel values.

Their labels are assigned through a deterministic
class-index pattern.

This mode is intended for checking executable
training and evaluation workflows.

Synthetic numerical performance is not medical
or scientific evidence.

---

## Dataset Validation Architecture

```mermaid
flowchart TD

    A["Dataset Configuration"] --> B{"Dataset Mode"}

    B -->|NPZ| C["Check File and Required Arrays"]
    B -->|ImageFolder| D["Check Split and Class Directories"]
    B -->|Synthetic| E["Generate Deterministic Samples"]

    C --> F["Check Image and Label Counts"]
    F --> G["Inspect Label Values"]

    D --> H["Compare Class Directory Names"]

    G --> I["NPZ Dataset Adapter"]
    H --> J["Torchvision ImageFolder"]
    E --> K["Synthetic Dataset Adapter"]

    I --> L["Preprocessing Pipeline"]
    J --> L
    K --> L

    L --> M["DataLoader Construction"]
```

The current dataset validation provides preliminary
structural checks.

It verifies required array names, image-label
count consistency, and supported class organization.

It does not comprehensively establish:

- Dataset integrity through content hashes.
- Non-empty samples in every split.
- Image readability for every file.
- Supported shape for every NPZ image.
- Integer-valued labels before numeric conversion.
- Patient-level independence between partitions.
- Duplicate or near-duplicate image exclusion.
- Class coverage across every individual split.
- Dataset licensing and research-ethics compliance.

The current NPZ validation converts label observations
to integers while inspecting class values.

Consequently, non-integral numeric labels may not be
rejected by the initial structural check.

Similarly, the folder validator does not independently
establish that every class directory contains readable
images.

These limitations should be addressed before using
the pipeline for more rigorous experimental studies.

---

## Image Preprocessing and Augmentation

The project separates training transformations
from validation and test transformations.

### Training Transformation

| Operation | Configuration |
|---|---|
| Resize | 224 × 224 by default |
| Horizontal flip | Probability 0.5 |
| Random rotation | Up to 10 degrees |
| Brightness jitter | 0.1 |
| Contrast jitter | 0.1 |
| Tensor conversion | Enabled |
| Channel normalization | Enabled |

### Evaluation Transformation

| Operation | Configuration |
|---|---|
| Resize | Configured image size |
| Random augmentation | Disabled |
| Tensor conversion | Enabled |
| Channel normalization | Enabled |

The normalized image representation is:

```math
X'_{c,i,j} =
\frac{X_{c,i,j}-\mu_c}{\sigma_c}
```

The configured channel statistics are:

| Channel | Mean | Standard Deviation |
|---|---:|---:|
| Red | 0.485 | 0.229 |
| Green | 0.456 | 0.224 |
| Blue | 0.406 | 0.225 |

These values correspond to the standard
ImageNet normalization constants used by the code.

They are not estimated from the PneumoniaMNIST
training partition.

```mermaid
flowchart TD

    A["Input Images"] --> B["RGB Conversion"]

    B --> C["Training Partition"]
    B --> D["Validation and Test"]

    C --> E["Resize"]
    E --> F["Random Flip"]
    F --> G["Rotation"]
    G --> H["Brightness and Contrast Jitter"]
    H --> I["Tensor Conversion"]
    I --> J["Normalization"]

    D --> K["Resize"]
    K --> L["Tensor Conversion"]
    L --> M["Normalization"]

    J --> N["Training DataLoader"]
    M --> O["Evaluation DataLoaders"]
```

The clinical and anatomical validity of augmentation
strategies depends on the dataset and imaging modality.

The current transformation choices are experimental
defaults, not universally validated medical-image
augmentation policies.

### Torchvision Fallback

If Torchvision cannot be imported, the source provides
fallback implementations for:

- Transformation composition.
- Image resizing.
- Horizontal flipping.
- Random rotation.
- Brightness and contrast adjustment.
- Tensor conversion.
- Channel normalization.

The fallback supports NPZ and synthetic workflows
without requiring successful Torchvision import.

It is not a fully identical transformation backend.

Torchvision-dependent architectures and ImageFolder
mode still require Torchvision.

---

## Class-Imbalance Handling

Class imbalance can affect model training and
the interpretation of aggregate performance metrics.

The implementation supports four explicit strategies:

| Strategy | Weighted Loss | Weighted Sampler |
|---|---|---|
| `none` | No | No |
| `weighted_loss` | Yes | No |
| `weighted_sampler` | No | Yes |
| `both` | Yes | Yes |

The default strategy is:

```text
weighted_loss
```

### 1. Class Weight Estimation

The implementation calculates class frequencies
from training labels.

For non-empty classes, the weight is:

```math
w_c =
\frac{N}{K n_c}
```

where:

- N denotes the number of training observations.
- K denotes the number of classes.
- n_c denotes the training count for class c.

Zero-count classes are replaced by a count of one
before calculating class weights.

This zero-count fallback avoids division by zero.

It does not create representative observations
for an absent class.

### 2. Weighted Cross-Entropy

For an individual observation:

```math
\ell_i =
-w_{y_i}\log(p_{i,y_i})
```

With the default mean reduction used by
PyTorch CrossEntropyLoss, the weighted batch
objective can be represented as:

```math
\mathcal{L} =
\frac{
-\sum_{i=1}^{B}
w_{y_i}\log(p_{i,y_i})
}{
\sum_{i=1}^{B}w_{y_i}
}
```

For unweighted classification, the expression reduces to:

```math
\mathcal{L} =
-\frac{1}{B}
\sum_{i=1}^{B}
\log(p_{i,y_i})
```

The implementation calculates cross-entropy
directly from model logits.

### 3. Weighted Sampling

WeightedRandomSampler can be enabled to adjust
training-sample selection probabilities.

The nominal sample weight is inversely related to
the frequency of its class:

```math
a_i =
\frac{1}{n_{y_i}}
```

The normalized sampling probability is:

```math
P(i) =
\frac{a_i}{\sum_{j=1}^{N}a_j}
```

Sampling is performed with replacement.

The number of sampled observations per epoch
matches the training dataset length.

Validation and test partitions do not use
weighted sampling.

### 4. Combined Imbalance Strategy

The `both` mode applies weighted cross-entropy
and weighted sampling together.

This option is explicitly supported.

Its relative benefit should be measured because
combining the two mechanisms may amplify
minority-class weighting.

```mermaid
flowchart TD

    A["Training Labels"] --> B["Class Frequency Estimation"]
    B --> C{"Imbalance Strategy"}

    C -->|none| D["Standard Loss and Sampling"]
    C -->|weighted_loss| E["Weighted Cross-Entropy"]
    C -->|weighted_sampler| F["Weighted Random Sampler"]
    C -->|both| G["Weighted Loss and Sampler"]

    D --> H["Training Loop"]
    E --> H
    F --> H
    G --> H
```

---

## Training Architecture

The research framework uses a supervised
classification training loop.

### Default Training Configuration

| Parameter | Default |
|---|---:|
| Model | `med_agcnet_full` |
| Epochs | 20 |
| Comparison epochs | 10 |
| Batch size | 32 |
| Image resolution | 224 |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Number of workers | 0 |
| Random seed | 42 |
| Deterministic mode | True |
| AMP requested | True |
| Imbalance strategy | `weighted_loss` |
| Threshold optimization | True |
| Initial decision threshold | 0.50 |
| Threshold objective | `balanced_accuracy` |
| Monitoring metric | `balanced_accuracy` |
| Early stopping patience | 0 |
| Minimum improvement | 0.0 |
| Gradient clipping norm | 0.0 |

Early stopping and gradient clipping are implemented
but disabled by default.

Automatic mixed precision is activated only for
CUDA execution when enabled.

### Training Data Flow

```mermaid
flowchart TD

    A["Training Batch"] --> B["Move Images and Labels to Device"]
    B --> C["Reset Optimizer Gradients"]
    C --> D["Model Forward Pass"]
    D --> E["Classification Logits"]
    E --> F["Cross-Entropy Loss"]
    F --> G["Backward Differentiation"]
    G --> H{"Gradient Clipping Enabled?"}

    H -->|Yes| I["Clip Gradient Norm"]
    H -->|No| J["Optimizer Update"]
    I --> J

    J --> K["Accumulate Training Statistics"]
    K --> L{"More Batches?"}

    L -->|Yes| A
    L -->|No| M["Validation Evaluation"]

    classDef training fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef decision fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class B,C,D,E,F,G,I,J,K training
    class H,L decision
    class M output
```

The model is placed in training mode during
parameter updates.

Validation and test prediction are performed
with evaluation mode and disabled gradient
tracking.

The default training accuracy recorded by the
training loop uses argmax predictions.

Validation and test metrics may use a tuned
binary decision threshold.

As a result, training and validation accuracy
curves may reflect different decision rules.

---

## Optimization Strategy

### 1. AdamW

The implementation uses AdamW with decoupled
weight decay.

A conventional Adam-family first-moment update is:

```math
m_t =
\beta_1m_{t-1}+
(1-\beta_1)g_t
```

The second-moment update is:

```math
v_t =
\beta_2v_{t-1}+
(1-\beta_2)g_t^2
```

The bias-corrected moment estimates are:

```math
\hat{m}_t =
\frac{m_t}{1-\beta_1^t}
```

```math
\hat{v}_t =
\frac{v_t}{1-\beta_2^t}
```

A conventional AdamW update can be written as:

```math
\theta_t =
(1-\eta_t\lambda)\theta_{t-1}
-
\eta_t
\frac{\hat{m}_t}
{\sqrt{\hat{v}_t}+\epsilon}
```

The project delegates the optimizer implementation
to PyTorch.

The configured learning rate and weight decay
are explicitly recorded in ExperimentConfig.

Other optimizer parameters use the defaults
provided by the installed PyTorch implementation.

### 2. Cosine Annealing Learning Rate

The learning-rate scheduler is:

```python
CosineAnnealingLR(
    optimizer,
    T_max=epochs
)
```

A conceptual cosine annealing schedule is:

```math
\eta_t =
\eta_{\min}
+
\frac{1}{2}
(\eta_{\max}-\eta_{\min})
\left(
1+
\cos\left(\frac{\pi t}{T}\right)
\right)
```

where T corresponds to the configured training
epoch count.

The scheduler is advanced after each completed
epoch and its validation evaluation.

### 3. Automatic Mixed Precision

When CUDA and AMP are enabled, the source uses
automatic casting and gradient scaling.

AMP is intended to improve computational efficiency
on compatible hardware.

The implementation does not publish measured
mixed-precision speedup or memory-reduction
benchmarks.

### 4. Gradient Clipping

Gradient clipping can be enabled programmatically
through `grad_clip_norm`.

For a maximum gradient norm G, the conceptual
clipping operation is:

```math
g' =
g
\min
\left(
1,
\frac{G}{\lVert g\rVert_2}
\right)
```

When AMP is active, gradients are unscaled before
the clipping operation.

The default clipping norm is zero, which disables
this feature.

### 5. Early Stopping

The experiment runner maintains:

- Best monitored validation score.
- Epoch without improvement counter.
- Minimum required improvement.
- Early stopping patience.

Early stopping is applied when a positive patience
value is configured.

The default patience setting is zero.

---

## Experiment Lifecycle

```mermaid
stateDiagram-v2

    [*] --> Configured

    Configured --> DataPrepared: Build datasets
    DataPrepared --> ModelInitialized: Build model
    ModelInitialized --> Training: Start experiment

    Training --> Validation: Complete epoch
    Validation --> CheckpointUpdated: Improved score
    Validation --> Training: Continue training

    CheckpointUpdated --> Training: Next epoch
    CheckpointUpdated --> BestModelRestored: Training complete
    Validation --> BestModelRestored: Training complete or early stop

    BestModelRestored --> TestEvaluation
    TestEvaluation --> ArtifactGeneration
    ArtifactGeneration --> Completed

    Completed --> [*]
```

This diagram represents the logical experiment
lifecycle.

The implementation does not define a separate
formal state-machine subsystem.

---

## Validation and Model Selection

The experiment runner separates model fitting,
validation-based model selection and final
evaluation within an individual training run.

### Validation Stage

At the end of each epoch, the implementation:

1. Evaluates the validation DataLoader.
2. Collects predicted class probabilities.
3. Optionally searches for a binary threshold.
4. Computes validation prediction metrics.
5. Calculates the configured model-selection score.
6. Updates the best model state when the score improves.

Supported monitor metrics include:

| Monitor Metric | Selection Rule |
|---|---|
| `balanced_accuracy` | Maximize |
| `accuracy` | Maximize |
| `val_loss` | Minimize |

The default monitor is balanced accuracy.

### Best Checkpoint Selection

Let S denote the configured validation selection
score.

The best recorded epoch is determined by the
improvement rule:

```math
S_t >
S_{\mathrm{best}}+\delta
```

where the default minimum improvement is:

```math
\delta=0
```

When the selection score improves, the implementation
stores a CPU-cloned copy of the model state dictionary.

It also records the associated validation threshold,
epoch and validation metrics.

After training, the best model state is restored
before evaluating the test partition.

```mermaid
flowchart TD

    A["Completed Training Epoch"] --> B["Validation Forward Pass"]
    B --> C["Validation Probabilities"]
    C --> D["Optional Threshold Optimization"]
    D --> E["Validation Selection Score"]
    E --> F{"Improvement?"}

    F -->|Yes| G["Store Best Model State"]
    F -->|No| H["Retain Previous Best"]

    G --> I["Continue or Stop"]
    H --> I

    I --> J["Restore Best State"]
    J --> K["Evaluate Test Partition"]
```

---

## Classification-Threshold Optimization

Binary classification predictions depend on
the selected positive-class decision threshold.

Instead of always using the default threshold
of 0.50, the current implementation can select
a threshold using validation probabilities.

### Threshold Search Space

The implementation evaluates 181 evenly spaced
threshold values between 0.05 and 0.95.

```math
\mathcal{T} =
\{0.05+0.005j \mid j=0,1,\ldots,180\}
```

For a binary positive-class probability p:

```math
\hat{y}(\tau) =
\begin{cases}
1, & p \geq \tau \\
0, & p < \tau
\end{cases}
```

The selected threshold is determined by:

```math
\tau^* =
\arg\max_{\tau \in \mathcal{T}}
M(y_{\mathrm{val}},
\hat{y}_{\mathrm{val}}(\tau))
```

where M is the selected validation metric.

The supported threshold objectives are:

- Balanced accuracy.
- Binary positive-class F1.

When multiple thresholds produce equivalent
scores under the implemented numerical tolerance,
the threshold closer to 0.50 is preferred.

### Multiclass Prediction

For more than two classes, the prediction uses
the highest-probability class:

```math
\hat{y} =
\arg\max_k p_k
```

The binary threshold-search mechanism
is not applied.

```mermaid
flowchart TD

    A["Validation Probabilities"] --> B{"Binary Classification?"}
    B -->|Yes| C["Evaluate 181 Thresholds"]
    B -->|No| D["Argmax Decision"]

    C --> E["Compute Validation Objective"]
    E --> F["Select Best Threshold"]
    F --> G["Resolve Ties Near 0.50"]

    G --> H["Store Threshold with Best Checkpoint"]
    D --> I["Multiclass Evaluation"]

    H --> J["Apply Fixed Threshold to Test"]
```

### Evaluation Boundary

Within an individual `fit` execution,
threshold selection uses validation data.

The test partition is evaluated after restoring
the selected checkpoint.

However, comparative workflows evaluate the
test partition for each architecture.

Repeatedly choosing models or research claims
after observing these test results may introduce
selection bias.

A rigorous final comparison should establish
the evaluation protocol before inspecting the
final test results.

The current implementation does not enforce
patient-level split independence or a separate
external model-selection protocol.

---

## Evaluation Framework

The project provides aggregate, class-aware
and probability-based classification metrics.

### Metrics Supported

| Metric | Implemented |
|---|---|
| Accuracy | Yes |
| Balanced accuracy | Yes |
| Weighted precision | Yes |
| Weighted recall | Yes |
| Weighted F1 | Yes |
| Macro precision | Yes |
| Macro recall | Yes |
| Macro F1 | Yes |
| Matthews correlation coefficient | Yes |
| Sensitivity | Binary classification |
| Specificity | Binary classification |
| ROC-AUC | Binary classification |
| Average precision | Binary classification |
| Confusion matrix | Yes |
| Classification report | Yes |

The field named `pr_auc` in exported metrics
contains scikit-learn average precision.

It should not be interpreted as a separately
implemented trapezoidal area calculation
over the precision-recall curve.

### 1. Accuracy

For N observations:

```math
\operatorname{Accuracy} =
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}(\hat{y}_i=y_i)
```

For binary classification:

```math
\operatorname{Accuracy} =
\frac{TP+TN}{TP+TN+FP+FN}
```

### 2. Balanced Accuracy

For K classes:

```math
\operatorname{BalancedAccuracy} =
\frac{1}{K}
\sum_{k=1}^{K}
\operatorname{Recall}_k
```

For binary classification with both classes present:

```math
\operatorname{BalancedAccuracy} =
\frac{
\operatorname{Sensitivity}+
\operatorname{Specificity}
}{2}
```

### 3. Precision

```math
\operatorname{Precision} =
\frac{TP}{TP+FP}
```

### 4. Recall

```math
\operatorname{Recall} =
\frac{TP}{TP+FN}
```

### 5. Sensitivity

```math
\operatorname{Sensitivity} =
\frac{TP}{TP+FN}
```

### 6. Specificity

```math
\operatorname{Specificity} =
\frac{TN}{TN+FP}
```

The implementation treats class index one as
the positive class in binary prediction.

For PneumoniaMNIST-style class naming, it also
exports pneumonia sensitivity and normal-class
specificity fields.

### 7. F1-Score

```math
F_1 =
\frac{
2\operatorname{Precision}
\operatorname{Recall}
}{
\operatorname{Precision}
+\operatorname{Recall}
}
```

### 8. Macro F1

```math
F_{1,\mathrm{macro}} =
\frac{1}{K}
\sum_{k=1}^{K}F_{1,k}
```

### 9. Weighted F1

```math
F_{1,\mathrm{weighted}} =
\sum_{k=1}^{K}
\frac{n_k}{N}F_{1,k}
```

where n_k denotes the support of class k.

Weighted F1 and macro F1 answer different
evaluation questions when class frequencies
are unequal.

### 10. Matthews Correlation Coefficient

The binary MCC formulation is:

```math
MCC =
\frac{TP \cdot TN-FP \cdot FN}
{
\sqrt{
(TP+FP)(TP+FN)(TN+FP)(TN+FN)
}
}
```

The implementation delegates MCC computation
and edge-case handling to scikit-learn.

### 11. ROC-AUC

The receiver operating characteristic curve
describes the relationship between true
positive and false positive rates across
decision thresholds.

```math
FPR =
\frac{FP}{FP+TN}
```

A conceptual area-under-curve formulation is:

```math
AUC_{\mathrm{ROC}} =
\int_0^1 TPR(FPR)\,dFPR
```

The source computes ROC-AUC using predicted
positive-class probabilities.

This metric is distinct from threshold-specific
classification accuracy.

### 12. Average Precision

The average precision calculation summarizes
precision across recall changes:

```math
AP =
\sum_n
(R_n-R_{n-1})P_n
```

where P and R denote precision and recall at
successive operating points.

The exported metric key is:

```text
pr_auc
```

Its implemented numerical definition is
average precision.

### 13. Confusion Matrix

For binary classification:

```math
CM =
\begin{bmatrix}
TN & FP \\
FN & TP
\end{bmatrix}
```

Rows correspond to actual classes.

Columns correspond to predicted classes.

The experiment runner exports confusion
matrices as image artifacts and relevant
binary error counts as metrics.

---

## Recorded Reference Results

The repository documentation reports the
following reference Med-AGCNet experiment
on PneumoniaMNIST.

| Metric | Recorded Reference Value |
|---|---:|
| Test accuracy | **92.47%** |
| Balanced accuracy | **90.98%** |
| Weighted F1 | **92.38%** |
| ROC-AUC | **0.9758** |
| Decision threshold | **0.57** |

### Recorded Dataset Configuration

| Split | Samples |
|---|---:|
| Training | 4,708 |
| Validation | 524 |
| Test | 624 |
| **Total** | **5,856** |

```mermaid
pie showData
    title Recorded PneumoniaMNIST Split
    "Training" : 4708
    "Validation" : 524
    "Test" : 624
```

### Recorded Performance Overview

```mermaid
xychart-beta
    title "Recorded Reference Classification Metrics"
    x-axis ["Accuracy", "Balanced Accuracy", "Weighted F1", "ROC-AUC"]
    y-axis "Percentage" 0 --> 100
    bar [92.47, 90.98, 92.38, 97.58]
```

ROC-AUC is multiplied by 100 in the visualization
for presentation on the same numerical scale.

The underlying ROC-AUC reference value remains 0.9758.

### Evidence Boundary

These are historical reference results reported
by the project.

The current repository does not include the complete
original experiment artifacts required for independent
reproduction of those specific figures.

In particular, it does not publish:

- The original trained checkpoint.
- The complete training-history artifact.
- The original test-prediction file.
- The original metrics JSON.
- The full recorded experimental environment.
- A dataset checksum for the reference run.
- Repeated-seed experimental summaries.
- Independent external validation results.

Accordingly, these metrics are presented as
recorded reference results rather than
independently reproduced results.

The values should not be generalized to
unseen datasets, different hospitals,
different acquisition systems, or
clinical populations.

They do not establish clinical diagnostic
effectiveness.

---

## Baseline Comparison

The research framework supports comparisons
against three reference neural architectures
and the proposed full Med-AGCNet architecture.

| Model | Identifier | Role |
|---|---|---|
| SimpleCNN | `simplecnn` | Lightweight convolutional baseline |
| ResNet-18 | `resnet18` | Residual convolutional baseline |
| EfficientNet-B0 | `efficientnet_b0` | Efficient CNN baseline |
| Med-AGCNet | `med_agcnet_full` | Proposed architecture |

### SimpleCNN

The custom SimpleCNN baseline uses a sequential
convolutional architecture with four feature widths:

```text
32 → 64 → 128 → 256
```

The baseline contains:

- Four stride-2 convolutional blocks.
- Batch normalization.
- GELU activation.
- Adaptive average pooling.
- Dropout.
- Linear classification.

### Torchvision Baselines

ResNet-18 and EfficientNet-B0 are instantiated
through Torchvision.

The task-specific classifier layers are replaced
to match the detected class count.

Pretrained baseline weights are optional
and disabled by default.

When enabled, pretrained weights may require
an existing local cache or network access.

The proposed Med-AGCNet architecture is initialized
through its custom PyTorch implementation.

Pretrained and randomly initialized comparisons
should be distinguished when interpreting results.

### Comparative Workflow

```mermaid
flowchart TD

    A["Shared Experiment Configuration"]

    A --> B["SimpleCNN"]
    A --> C["ResNet-18"]
    A --> D["EfficientNet-B0"]
    A --> E["Med-AGCNet"]

    B --> F["Independent Training Run"]
    C --> F
    D --> F
    E --> F

    F --> G["Validation-based Selection"]
    G --> H["Test Metrics"]
    H --> I["Comparison Tables and Figures"]
```

Each comparison run creates a fresh model and
reinitializes the configured random seed.

The comparison framework records:

- Accuracy.
- Balanced accuracy.
- Weighted precision.
- Weighted recall.
- Weighted F1.
- Macro F1.
- ROC-AUC.
- Average precision.
- Trainable parameter count.
- Selected threshold.
- Best epoch.
- Training-loop runtime.

The repository provides the capability to perform
these comparisons.

It does not currently publish the complete baseline
performance table.

No empirical superiority claim is made without
the corresponding comparison evidence.

---

## Ablation Study

Ablation studies investigate the contribution of
individual architectural components.

The implementation supports five Med-AGCNet
architecture configurations.

### Ablation Configuration Matrix

| Variant | Local | Large-RF | Global Context | Adaptive Fusion |
|---|:---:|:---:|:---:|:---:|
| `med_agcnet_full` | Yes | Yes | Yes | Yes |
| `med_agcnet_no_global` | Yes | Yes | No | Yes |
| `med_agcnet_no_large_rf` | Yes | No | Yes | Yes |
| `med_agcnet_no_fusion` | Yes | Yes | Yes | No |
| `med_agcnet_local_only` | Yes | No | No | No |

### Architecture-Level Parameter Counts

For the default binary, three-channel configuration,
the analytically derived trainable parameter counts are:

| Variant | Trainable Parameters |
|---|---:|
| Med-AGCNet Full | 704,136 |
| No Global Context | 644,946 |
| No Large Receptive Field | 625,672 |
| No Adaptive Fusion | 593,400 |
| Local Only | 511,362 |
| SimpleCNN | 389,410 |

These counts follow from the layer definitions.

They are static architecture calculations,
not measured results from a completed
ablation experiment.

```mermaid
xychart-beta
    title "Analytical Trainable Parameter Comparison"
    x-axis ["Full", "No Global", "No Large-RF", "No Fusion", "Local Only", "SimpleCNN"]
    y-axis "Trainable Parameters" 0 --> 800000
    bar [704136, 644946, 625672, 593400, 511362, 389410]
```

### Ablation Workflow

```mermaid
flowchart TD

    A["Complete AGCB Architecture"] --> B["Full Model"]
    A --> C["Remove Global Context"]
    A --> D["Remove Large-RF Branch"]
    A --> E["Replace Adaptive Fusion"]
    A --> F["Retain Local Branch Only"]

    B --> G["Shared Experimental Protocol"]
    C --> G
    D --> G
    E --> G
    F --> G

    G --> H["Independent Model Training"]
    H --> I["Validation Selection"]
    I --> J["Test Evaluation"]
    J --> K["Ablation Results"]
```

Ablation experiments can help estimate the
association between individual components
and observed model behavior under a
specified experimental protocol.

Because variants differ in trainable parameter
counts, an observed performance change may
reflect multiple architectural differences.

The current repository does not contain
published repeated-seed ablation results,
confidence intervals or parameter-matched
control experiments.

---

## Explainable AI with Grad-CAM

The project includes a custom implementation of
Gradient-weighted Class Activation Mapping.

Grad-CAM uses feature activations and gradients
of a selected class score to construct a
qualitative spatial activation map.

### 1. Target Feature Layer

For Med-AGCNet, the target layer is the last
module in the hierarchical feature sequence:

```python
model.features[-1]
```

For SimpleCNN, the final feature module is used.

For ResNet-style architectures, the final
`layer4` block is selected.

For other supported feature-based architectures,
the implementation attempts to use the final
feature module.

### 2. Feature Activation Representation

Let the target feature map be:

```math
A^k \in \mathbb{R}^{H \times W}
```

where k denotes the feature-map channel.

Let y^c denote the selected class logit.

### 3. Gradient-based Channel Importance

The channel weight is calculated from the
spatial average of the score gradients:

```math
\alpha_k^c =
\frac{1}{HW}
\sum_{i=1}^{H}
\sum_{j=1}^{W}
\frac{\partial y^c}
{\partial A_{ij}^k}
```

### 4. Class Activation Map

The Grad-CAM map is:

```math
L_{\mathrm{GradCAM}}^c =
\operatorname{ReLU}
\left(
\sum_k\alpha_k^c A^k
\right)
```

### 5. Spatial Resizing

The resulting activation map is resized
to the input image dimensions through
bilinear interpolation.

### 6. Normalization

The implementation normalizes the
activation map using:

```math
L' =
\frac{L-\min(L)}
{\max(L)-\min(L)+\epsilon}
```

The numerical stabilization constant
used by the source is:

```math
\epsilon=10^{-8}
```

### 7. Heatmap Overlay

The normalized activation map is converted
to a color representation using the
Matplotlib `jet` colormap.

The image and heatmap are blended as:

```math
I_{\mathrm{overlay}} =
(1-\alpha)I+
\alpha H
```

The default overlay coefficient is:

```math
\alpha=0.45
```

The blended representation is clipped
to the valid image-value range.

### Explainability Architecture

```mermaid
flowchart TD

    A["Input Image"] --> B["Trained Neural Network"]

    B --> C["Predicted Class"]
    B --> D["Target Layer Activations"]

    C --> E["Selected Class Logit"]
    E --> F["Backward Differentiation"]

    D --> G["Activation Capture"]
    F --> H["Gradient Capture"]

    H --> I["Spatial Gradient Averaging"]
    G --> J["Weighted Feature Aggregation"]
    I --> J

    J --> K["ReLU"]
    K --> L["Bilinear Upsampling"]
    L --> M["Min-Max Normalization"]
    M --> N["Heatmap Generation"]
    N --> O["Image Overlay"]

    classDef model fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef computation fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef result fill:#14532d,stroke:#4ade80,color:#ffffff

    class B,C,D,E model
    class F,G,H,I,J,K,L,M computation
    class N,O result
```

The implementation uses forward and full
backward hooks to capture target-layer
activations and gradients.

The hooks are removed after the inference
operation through an explicit cleanup method.

### Interpretability Limitations

Grad-CAM provides qualitative information
about features contributing to a model score.

It does not establish:

- Clinically validated lesion localization.
- Causal relationships.
- Correct pathology identification.
- Model attention consistency across institutions.
- Robustness to image artifacts.
- Absence of shortcut learning.

Activation maps should be interpreted alongside
experimental evidence and appropriate domain
expertise.

---

## Single-Image Inference

The inference workflow loads an existing
model checkpoint and processes a supplied image.

```mermaid
sequenceDiagram

    actor Researcher
    participant CLI as Inference API
    participant CKPT as Checkpoint Loader
    participant MODEL as Neural Network
    participant CAM as Grad-CAM
    participant OUT as Artifact Writer

    Researcher->>CLI: Checkpoint and image
    CLI->>CKPT: Load saved state
    CKPT-->>CLI: Model, classes and threshold

    CLI->>CLI: Restore image resolution
    CLI->>CLI: Preprocess image
    CLI->>MODEL: Forward inference
    MODEL-->>CLI: Class logits

    CLI->>CLI: Calculate probabilities
    CLI->>CLI: Apply saved decision rule

    CLI->>CAM: Generate class activation map
    CAM-->>CLI: Normalized feature map

    CLI->>OUT: Save prediction and overlay
    OUT-->>Researcher: JSON and image artifact
```

The generated prediction metadata includes:

| Field | Description |
|---|---|
| Image | Source image path |
| Prediction index | Selected class index |
| Prediction class | Selected class name |
| Confidence | Probability of selected class |
| Probabilities | Probability for each class |
| Decision threshold | Loaded threshold |
| Inference time | Observed timed forward operation |
| Device | Execution device |
| Checkpoint | Source checkpoint path |
| Grad-CAM path | Generated overlay path, when enabled |

The saved confidence represents model-derived
softmax probability for the selected class.

It is not a calibrated probability of clinical
correctness.

Because binary prediction may use a threshold
different from 0.50, the selected class is
not necessarily the class with the highest
softmax probability.

The recorded inference time is not a standardized
end-to-end production latency measurement.

---

## Checkpoint Management

The implementation stores trained model states
as PyTorch checkpoint dictionaries.

### Checkpoint Contents

| Component | Included |
|---|---|
| Model state dictionary | Yes |
| Architecture identifier | Yes |
| Class names | Yes |
| Experiment configuration | Yes |
| Selected epoch | Yes |
| Validation selection score | Yes |
| Decision threshold | Yes |
| Evaluation metrics | Yes |

```mermaid
flowchart TD

    A["Best Validation Model State"] --> F["PyTorch Checkpoint"]
    B["Architecture Identifier"] --> F
    C["Class Names"] --> F
    D["Experiment Configuration"] --> F
    E["Threshold and Metrics"] --> F

    F --> G["Checkpoint Loader"]
    G --> H["Reconstruct Architecture"]
    H --> I["Strict State Dictionary Loading"]
    I --> J["Evaluation or Inference"]
```

Checkpoint restoration reconstructs the model
using the stored architecture identifier,
class names and input-channel configuration.

The state dictionary is loaded with strict
parameter compatibility checking.

The saved decision threshold is restored.

For single-image inference, the saved image
resolution is also used.

For checkpoint evaluation, however, the
dataset transformation uses the active
experiment configuration.

When evaluating a checkpoint trained at a
non-default image resolution, the matching
image-size argument should be supplied.

The current checkpoint evaluation path uses
unweighted cross-entropy.

Its reported test loss may therefore differ
in definition from the test loss recorded
during a weighted-loss training run.

Accuracy and other prediction-based metrics
should be interpreted separately from this
loss inconsistency.

Only trusted checkpoint artifacts should
be loaded.

The published releases currently provide
source-code releases rather than attached
pretrained checkpoint assets.

---

## Runtime Architecture

The project exposes a command-line interface
and a notebook-friendly Python experiment API.

### Logical Runtime Components

| Component | Responsibility |
|---|---|
| `ExperimentConfig` | Shared experimental configuration |
| `ConvBNAct` | Convolution-normalization-activation unit |
| `GlobalContextAttention` | Global contextual aggregation |
| `AdaptiveGlobalContextBlock` | Multi-branch feature integration |
| `MedAGCNet` | Proposed neural architecture |
| `SimpleCNN` | Custom CNN baseline |
| `GradCAM` | Gradient-based explanation |
| `PneumoniaMNISTNPZDataset` | NPZ dataset adapter |
| `SimpleFakeData` | Deterministic synthetic dataset |
| `MedAGCNetExperiment` | Experiment orchestration |
| `build_model` | Architecture factory |
| `build_dataloaders` | DataLoader construction |
| `compute_metrics` | Classification evaluation |
| `tune_binary_threshold` | Threshold search |
| `build_arg_parser` | CLI configuration |

```mermaid
flowchart TD

    A["CLI Arguments or Python Configuration"]
    A --> B["ExperimentConfig"]

    B --> C["MedAGCNetExperiment"]

    C --> D["Dataset and DataLoader Services"]
    C --> E["Model Factory"]
    C --> F["Training and Validation Functions"]
    C --> G["Checkpoint Loader"]
    C --> H["Evaluation and Reporting"]

    E --> I["Med-AGCNet or Baseline"]
    D --> F
    I --> F

    F --> H
    G --> J["Inference and Grad-CAM"]
```

The responsibilities above are represented
through classes and functions within the
single research module.

They are not separate deployable services.

The code does not currently implement a
networked inference API, distributed training
platform, experiment database or production
job scheduler.

---

## Experiment Configuration

The `ExperimentConfig` dataclass provides
the shared configuration for training,
evaluation, inference and comparison.

### Command-Line Options

| Argument | Default | Description |
|---|---|---|
| `--mode` | `train` | Execution workflow |
| `--data` | `./pneumoniamnist.npz` | Dataset path |
| `--output` | `./outputs_med_agcnet` | Experiment output directory |
| `--model` | `med_agcnet_full` | Architecture identifier |
| `--epochs` | 20 | Main training epochs |
| `--comparison-epochs` | 10 | Comparison training epochs |
| `--batch-size` | 32 | Batch size |
| `--image-size` | 224 | Image resolution |
| `--lr` | 0.0001 | Learning rate |
| `--weight-decay` | 0.0001 | Weight decay |
| `--workers` | 0 | DataLoader workers |
| `--seed` | 42 | Random seed |
| `--device` | `auto` | Device selection |
| `--imbalance-strategy` | `weighted_loss` | Imbalance strategy |
| `--fake-data` | Disabled | Synthetic execution |
| `--no-threshold-tuning` | Disabled | Disable threshold search |
| `--no-amp` | Disabled | Disable AMP |
| `--nondeterministic` | Disabled | Disable deterministic preference |
| `--pretrained-baselines` | Disabled | Enable pretrained baseline weights |
| `--checkpoint` | None | Existing model checkpoint |
| `--image` | None | Source inference image |

### Programmatic Configuration

Additional options are exposed through
the Python dataclass rather than through
dedicated CLI arguments.

| Setting | Default |
|---|---|
| `in_channels` | 3 |
| `num_classes` | 2 |
| `decision_threshold` | 0.5 |
| `threshold_objective` | `balanced_accuracy` |
| `monitor_metric` | `balanced_accuracy` |
| `early_stopping_patience` | 0 |
| `min_delta` | 0.0 |
| `grad_clip_norm` | 0.0 |
| `fake_train_size` | 128 |
| `fake_val_size` | 32 |
| `fake_test_size` | 32 |
| `save_every_checkpoint` | False |

For real datasets, the number of model output
classes is derived from the detected class names
during experiment fitting.

The input-channel setting defaults to three.

Non-default channel configurations require
compatible dataset transforms and model choices.

---

## Device Selection

The implementation supports:

```text
auto
cpu
cuda
cuda:0
mps
```

Automatic device resolution follows:

```mermaid
flowchart TD

    A["Requested Device"] --> B{"Automatic Selection?"}

    B -->|Yes| C{"CUDA Available?"}
    C -->|Yes| D["CUDA"]
    C -->|No| E{"MPS Available?"}
    E -->|Yes| F["Apple MPS"]
    E -->|No| G["CPU"]

    B -->|No| H["Requested Device Validation"]

    H --> I{"Requested Backend Available?"}
    I -->|Yes| J["Requested Device"]
    I -->|No| G
```

The implementation provides CPU fallback for
unavailable CUDA and MPS backends.

Individual indexed-device validity and all possible
hardware configurations are not independently
verified by the current repository.

The presence of device-selection code does not
establish that every supported backend has been
tested successfully.

---

## Reproducibility Framework

The implementation treats reproducibility as
part of the experimental workflow.

### Randomness Management

The source sets or records:

- Python random seed.
- NumPy random seed.
- PyTorch random seed.
- CUDA random seeds.
- DataLoader generator seed.
- Worker seeds.
- Deterministic execution preference.

The default random seed is:

```text
42
```

```mermaid
flowchart TD

    A["Experiment Seed"]

    A --> B["Python Random"]
    A --> C["NumPy Random"]
    A --> D["PyTorch Random"]
    A --> E["CUDA Random"]
    A --> F["DataLoader Generator"]

    F --> G["Worker Initialization"]

    B --> H["Controlled Experiment"]
    C --> H
    D --> H
    E --> H
    G --> H
```

### Environment Metadata

The implementation collects:

| Metadata | Recorded |
|---|---|
| Timestamp | Yes |
| Python version | Yes |
| Platform | Yes |
| PyTorch version | Yes |
| Torchvision version | When available |
| NumPy version | Yes |
| Resolved device | Yes |
| CUDA availability | Yes |
| CUDA version | When available |
| cuDNN version | When available |
| GPU name | When available |

The generated environment record is written to:

```text
environment.json
```

### Reproducibility Artifacts

The experimental pipeline exports:

- Configuration.
- Training history.
- Selected checkpoint.
- Validation selection information.
- Decision threshold.
- Numerical metrics.
- Test-set predictions.
- Classification report.
- Confusion matrix.
- Training curves.
- Binary probability-based curves.

### Reproducibility Limitations

The current repository does not provide:

- A pinned dependency specification.
- A complete environment lock file.
- A published container environment.
- Dataset checksums.
- An immutable run manifest.
- Automatic commit-hash association in every artifact.
- The complete original reference experiment outputs.
- Repeated-seed statistical evaluation.

Deterministic algorithm selection is requested
with warning-only behavior where supported.

Consequently, the implementation does not guarantee
bitwise reproducibility across different software
versions, hardware backends or operating systems.

---

## Experiment Artifact Management

The experiment runner creates structured
local output directories.

A completed training and analysis workflow
can generate the following structure.

```text
outputs_med_agcnet/
├── config.json
├── environment.json
│
├── runs/
│   └── med_agcnet_full/
│       ├── config.json
│       ├── best_model.pth
│       ├── metrics.json
│       ├── history.csv
│       ├── history.json
│       ├── test_predictions.csv
│       ├── classification_report.txt
│       ├── confusion_matrix.png
│       ├── loss_curve.png
│       ├── accuracy_curve.png
│       ├── roc_curve.png
│       └── pr_curve.png
│
├── evaluation/
│   ├── metrics.json
│   ├── test_predictions.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── pr_curve.png
│
├── comparisons/
│   ├── baseline/
│   │   ├── baseline_results.csv
│   │   ├── baseline_results.json
│   │   ├── balanced_accuracy.png
│   │   ├── weighted_f1.png
│   │   └── model-specific directories/
│   │
│   └── ablation/
│       ├── ablation_results.csv
│       ├── ablation_results.json
│       ├── balanced_accuracy.png
│       ├── weighted_f1.png
│       └── model-specific directories/
│
├── inference/
│   ├── <image_stem>_prediction.json
│   └── <image_stem>_gradcam.png
│
└── RESEARCH_REPORT.md
```

Not every mode generates every artifact.

ROC and precision-recall figures depend on
binary prediction and successful metric
calculation.

Epoch-specific checkpoints are generated
only when the corresponding programmatic
option is enabled.

Baseline and ablation comparison runs
disable saving their best model checkpoint
by default.

They retain numerical and graphical
evaluation artifacts.

### Artifact Responsibilities

| Artifact | Purpose |
|---|---|
| `config.json` | Experiment settings |
| `environment.json` | Runtime environment |
| `best_model.pth` | Selected trained model |
| `history.csv` | Epoch-level data |
| `history.json` | Structured training history |
| `metrics.json` | Evaluation results |
| `test_predictions.csv` | Per-observation test predictions |
| `classification_report.txt` | Class-specific metrics |
| `confusion_matrix.png` | Classification error distribution |
| `loss_curve.png` | Training and validation loss |
| `accuracy_curve.png` | Recorded learning curves |
| `roc_curve.png` | Binary ROC curve |
| `pr_curve.png` | Binary precision-recall curve |
| `RESEARCH_REPORT.md` | Generated research summary |

Repeated runs using the same output directory
can overwrite existing artifact names.

Unique output directories should be used
when retaining independent experimental runs.

The output system does not currently provide
immutable run identifiers or transactional
artifact persistence.

---

## Research Report Generation

The report generator creates a Markdown
summary using the experimental artifacts
available in the configured output directory.

```mermaid
flowchart TD

    A["Current Configuration"] --> F["Research Report"]
    B["Environment Metadata"] --> F
    C["Existing Main Model Metrics"] --> F
    D["Existing Baseline Results"] --> F
    E["Existing Ablation Results"] --> F

    F --> G["RESEARCH_REPORT.md"]
```

The report can contain:

- Current configuration.
- Runtime environment.
- Architectural description.
- Main model metrics.
- Baseline comparison results.
- Ablation study results.
- Reproducibility guidance.
- Research-use limitations.

The report generator does not automatically
execute missing experiments.

It also does not independently verify that
all discovered artifacts were produced
under the current configuration.

Unique experiment directories and consistent
configuration management are important for
avoiding accidental mixing of results.

---

## Software Validation Status

The original repository currently provides
the executable research implementation,
but does not contain a dedicated automated
test suite or GitHub Actions workflow.

| Validation Capability | Repository Status |
|---|---|
| Dataset structure validation | Implemented |
| Configuration validation | Implemented |
| Synthetic dataset mode | Implemented |
| Metric computation | Implemented |
| Model parameter counting | Implemented |
| Strict checkpoint loading | Implemented |
| Dedicated unit-test suite | Not included |
| Automated integration tests | Not included |
| Continuous integration | Not included |
| Published reproducible benchmark artifacts | Not included |

The presence of a validation function or
synthetic execution mode is not equivalent
to independently verified automated test
coverage.

### Suggested Syntax Validation

```bash
python -m py_compile med_agcnet_research.py
```

### Suggested CLI Validation

```bash
python med_agcnet_research.py --help
```

### Suggested Synthetic Workflow Check

```bash
python med_agcnet_research.py --mode train --fake-data --epochs 1 --image-size 32 --batch-size 8 --device cpu --output outputs_med_agcnet_smoke
```

This reduced-size configuration is intended
for checking the software workflow without
using medical images.

It is not the reference research configuration.

The commands above are reproducible validation
suggestions, not claims that a dedicated test
suite or continuous integration system exists.

---

## Engineering Trade-offs

| Engineering Decision | Benefit | Limitation |
|---|---|---|
| Single-file research implementation | Straightforward experimental entry point | Limited package-level isolation |
| Depthwise spatial convolution | Reduced spatial filtering parameter cost | Independent channel filtering before projection |
| Large spatial kernels | Wider direct receptive fields | Additional spatial computation |
| Global context aggregation | Global conditioning without dense pairwise attention | Compressed spatial summary |
| Sigmoid fusion gates | Flexible channel-wise branch combination | Branch weights are not normalized |
| Residual refinement | Direct feature information path | Does not guarantee optimization stability |
| Independent class weighting | Explicit imbalance management | Requires representative class counts |
| Validation threshold tuning | Metric-aware binary decisions | Potential validation overfitting |
| Multiple thresholds per epoch | Flexible checkpoint selection | Increased model-selection degrees of freedom |
| Weighted sampling | Changes training sample exposure | Repeated observations |
| Grad-CAM | Qualitative inspection of model behavior | Not causal or clinically validated |
| Local checkpoints | Reusable experimental model state | Trusted artifact handling required |
| Configurable device selection | Supports different execution environments | Backend compatibility is not fully validated |
| Optional AMP | Hardware-dependent training efficiency | No measured speedup guarantee |
| Synthetic datasets | Accessible software experimentation | No medical or scientific validity |
| Local artifact exports | Inspectable experimental records | Output paths can be overwritten |

---

## Security and Trust Boundaries

```mermaid
flowchart LR

    subgraph INPUT["Research Inputs"]
        DATA["Authorized Dataset"]
        IMAGE["Authorized Image"]
        CKPT["Trusted Checkpoint"]
    end

    subgraph LOCAL["Local Research Runtime"]
        VALIDATE["Input Preparation"]
        MODEL["Neural Network"]
        EVAL["Evaluation"]
        CAM["Explainability"]

        VALIDATE --> MODEL
        MODEL --> EVAL
        MODEL --> CAM
    end

    subgraph OUT["Local Artifacts"]
        METRICS["Metrics"]
        PRED["Predictions"]
        FIGURES["Figures"]
        WEIGHTS["Saved Model"]
    end

    DATA --> VALIDATE
    IMAGE --> VALIDATE
    CKPT --> MODEL

    EVAL --> METRICS
    EVAL --> PRED
    CAM --> FIGURES
    MODEL --> WEIGHTS
```

The current implementation performs local
model training and inference.

It does not require a hosted language-model
service.

However, the use of optional pretrained
Torchvision weights may require a network
download when the requested weights are
not already available locally.

Medical images and associated metadata may
contain sensitive information.

Only appropriately authorized datasets and
image files should be processed.

The current software does not implement:

- Authentication.
- User-level authorization.
- Multi-tenant isolation.
- Medical data anonymization.
- Encryption of stored experiment artifacts.
- Signed checkpoint verification.
- Clinical audit infrastructure.
- Privacy-preserving distributed training.

Inference metadata contains source image
and checkpoint paths.

These outputs should be reviewed before
being published or shared.

The current repository does not include
a dedicated `.gitignore` file.

Users should avoid accidentally committing
private datasets, model checkpoints,
environment credentials or sensitive
experiment artifacts.

The MIT software license does not grant
rights to independent third-party datasets.

Dataset-specific licensing and research
usage conditions must be reviewed separately.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming language | Python |
| Neural networks | PyTorch |
| Computer vision | Torchvision |
| Image processing | Pillow |
| Numerical computation | NumPy |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib |
| Optimization | AdamW |
| Learning-rate scheduling | CosineAnnealingLR |
| Mixed precision | PyTorch AMP |
| Explainability | Custom Grad-CAM |
| Configuration | Python dataclasses |
| Command-line interface | argparse |
| Serialization | PyTorch checkpoints |
| Structured outputs | JSON and CSV |
| Documentation | Markdown, Mermaid and LaTeX |
| Source control | Git and GitHub |
| Software citation | Citation File Format |

---

## Repository Structure

The current version of the repository contains:

```text
Med-AGCNet/
├── med_agcnet_research.py
├── README.md
├── CITATION.cff
└── LICENSE
```

### Source Code Responsibilities

The main Python file contains nine primary
logical sections:

```text
med_agcnet_research.py
│
├── Configuration and reproducibility
│
├── Neural network architecture
│   ├── ConvBNAct
│   ├── GlobalContextAttention
│   ├── AdaptiveGlobalContextBlock
│   ├── MedAGCNet
│   └── SimpleCNN
│
├── Grad-CAM explainability
│
├── Image transforms and datasets
│
├── Training and evaluation metrics
│
├── Plotting and artifact exports
│
├── Experiment API
│
├── Command-line configuration
│
└── Main application entry point
```

This structure represents logical organization
within the source module.

The corresponding components have not been
separated into independently installed
Python packages.

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/mahmmooudian/Med-AGCNet.git
cd Med-AGCNet
```

### 2. Create a Virtual Environment

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Alternatively, the virtual environment Python
executable can be used without activation:

```powershell
.\.venv\Scripts\python.exe -m pip --version
```

#### Windows Command Prompt

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

#### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy matplotlib pillow scikit-learn
```

The current repository does not pin exact
dependency versions.

The appropriate PyTorch installation
depends on the operating system and
target computational backend.

See the official PyTorch installation
guidance when selecting a CPU or GPU build.

### 4. Validate the Dataset

Place an authorized PneumoniaMNIST-style
NPZ dataset in the expected local path.

```bash
python med_agcnet_research.py --mode validate --data pneumoniamnist.npz
```

The repository does not distribute
the dataset itself.

### 5. Train the Full Architecture

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --model med_agcnet_full --epochs 20 --batch-size 32 --lr 0.0001
```

### 6. Run CPU Training

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --device cpu
```

CPU execution is supported by the device
configuration.

Runtime and suitable batch sizes depend
on the available processing resources.

### 7. Validate Python Syntax

```bash
python -m py_compile med_agcnet_research.py
```

### 8. Inspect Available CLI Options

```bash
python med_agcnet_research.py --help
```

---

## Usage

The main execution interface is:

```bash
python med_agcnet_research.py --mode MODE [OPTIONS]
```

### Supported Modes

| Mode | Responsibility |
|---|---|
| `validate` | Dataset structure validation |
| `train` | Train and evaluate selected model |
| `evaluate` | Evaluate existing checkpoint |
| `baseline` | Run baseline comparison |
| `ablation` | Run architecture ablation study |
| `infer` | Single-image inference and Grad-CAM |
| `report` | Generate research report from existing artifacts |
| `all` | Train, baseline comparison, ablation and report |

### Dataset Validation

```bash
python med_agcnet_research.py --mode validate --data pneumoniamnist.npz
```

### Custom ImageFolder Dataset

```bash
python med_agcnet_research.py --mode train --data ./dataset --model med_agcnet_full
```

### Train with CUDA

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --device cuda
```

### Train with Apple MPS

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --device mps
```

### Train with Automatic Device Selection

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --device auto
```

### Evaluate a Saved Model

```bash
python med_agcnet_research.py --mode evaluate --data pneumoniamnist.npz --checkpoint outputs_med_agcnet/runs/med_agcnet_full/best_model.pth
```

For a checkpoint trained with a non-default
image size, supply the matching image size.

For example, if it was trained at 128 × 128:

```bash
python med_agcnet_research.py --mode evaluate --data pneumoniamnist.npz --image-size 128 --checkpoint outputs_med_agcnet/runs/med_agcnet_full/best_model.pth
```

### Run Baseline Comparison

```bash
python med_agcnet_research.py --mode baseline --data pneumoniamnist.npz --comparison-epochs 10
```

### Run Baseline Comparison with Pretrained Weights

```bash
python med_agcnet_research.py --mode baseline --data pneumoniamnist.npz --comparison-epochs 10 --pretrained-baselines
```

Pretrained weights apply to the supported
Torchvision baseline architectures.

### Run Ablation Study

```bash
python med_agcnet_research.py --mode ablation --data pneumoniamnist.npz --comparison-epochs 10
```

### Train a Specific Ablation

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --model med_agcnet_no_global
```

### Enable Weighted Sampling

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --imbalance-strategy weighted_sampler
```

### Disable Threshold Optimization

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --no-threshold-tuning
```

### Disable Mixed Precision

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --no-amp
```

### Single-Image Inference

```bash
python med_agcnet_research.py --mode infer --checkpoint outputs_med_agcnet/runs/med_agcnet_full/best_model.pth --image sample_image.png
```

The CLI inference workflow generates prediction
metadata and a Grad-CAM overlay.

Its default visualization behavior may open
a Matplotlib display.

### Synthetic Training Mode

```bash
python med_agcnet_research.py --mode train --fake-data --epochs 1 --image-size 32 --batch-size 8 --device cpu --output outputs_med_agcnet_smoke
```

Synthetic-data performance is intended only
for software experimentation.

### Generate a Research Report

```bash
python med_agcnet_research.py --mode report
```

The generated report is written to:

```text
outputs_med_agcnet/RESEARCH_REPORT.md
```

### Use a Separate Output Directory

```bash
python med_agcnet_research.py --mode train --data pneumoniamnist.npz --seed 42 --output experiments/run_seed_42
```

Using a unique output directory helps preserve
separate experimental artifacts.

---

## Complete Experimental Workflow

The main combined workflow is:

```bash
python med_agcnet_research.py --mode all --data pneumoniamnist.npz
```

Its implemented execution sequence is:

```mermaid
flowchart TD

    A["Experiment Configuration"]
    A --> B["Train Main Model"]
    B --> C["Main Model Validation and Test"]
    C --> D["Run Baseline Comparison"]
    D --> E["Run Ablation Study"]
    E --> F["Generate Research Report"]
    F --> G["Saved Experimental Artifacts"]
```

The `all` mode invokes:

```text
train
baseline
ablation
report
```

Each model fitting operation performs its
own validation and test evaluation.

The combined mode does not automatically
run single-image inference or Grad-CAM.

Those operations require a separate
`infer` execution or a Python API invocation.

The complete workflow can be computationally
expensive because several neural architectures
are trained independently.

---

## Python Experiment API

The research runner is also accessible
through direct Python imports.

### Programmatic Model Training

```python
from med_agcnet_research import (
    ExperimentConfig,
    MedAGCNetExperiment,
)

config = ExperimentConfig(
    data_path="./pneumoniamnist.npz",
    output_dir="./experiments/med_agcnet_run",
    model_name="med_agcnet_full",
    image_size=224,
    batch_size=32,
    epochs=20,
    learning_rate=1e-4,
    weight_decay=1e-4,
    seed=42,
    device="auto",
    imbalance_strategy="weighted_loss",
)

experiment = MedAGCNetExperiment(config)

metrics = experiment.train()

print(metrics)
```

### Enable Early Stopping and Gradient Clipping

```python
from med_agcnet_research import (
    ExperimentConfig,
    MedAGCNetExperiment,
)

config = ExperimentConfig(
    data_path="./pneumoniamnist.npz",
    output_dir="./experiments/controlled_training",
    epochs=20,
    early_stopping_patience=5,
    min_delta=0.001,
    grad_clip_norm=1.0,
    monitor_metric="balanced_accuracy",
)

experiment = MedAGCNetExperiment(config)
metrics = experiment.train()
```

The example values are configuration
illustrations.

They are not empirically established
optimal hyperparameters.

### Instantiate the Neural Architecture

```python
import torch

from med_agcnet_research import (
    MedAGCNet,
    count_parameters,
)

model = MedAGCNet(
    num_classes=2,
    in_channels=3,
)

model.eval()

sample = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    logits = model(sample)

print("Output shape:", logits.shape)
print("Trainable parameters:", count_parameters(model))
```

### Inference Without Displaying a Plot

```python
from med_agcnet_research import (
    ExperimentConfig,
    MedAGCNetExperiment,
)

experiment = MedAGCNetExperiment(
    ExperimentConfig(
        device="cpu",
    )
)

result = experiment.predict_image(
    checkpoint_path=(
        "outputs_med_agcnet/runs/"
        "med_agcnet_full/best_model.pth"
    ),
    image_path="sample_image.png",
    save_gradcam=True,
    show=False,
)

print(result)
```

The API is intended for local experimentation
and notebook integration.

It is not a production medical inference SDK.

---

## Engineering and Research Principles

### Explicit Architecture Design

Represent local, large receptive-field
and global context mechanisms as identifiable
architectural components.

### Controlled Experiment Configuration

Record important experimental settings
through a shared configuration object.

### Validation-Based Selection

Choose model states and binary decision
thresholds using validation observations
within individual training runs.

### Transparent Evaluation

Expose multiple complementary classification
metrics rather than relying exclusively
on overall accuracy.

### Class-Imbalance Awareness

Support explicit weighting and sampling
strategies with identifiable configuration.

### Explainable Model Inspection

Provide qualitative Grad-CAM visualizations
while distinguishing interpretation from
verified medical localization.

### Comparative Research

Support baseline comparison and controlled
architectural ablation.

### Reproducibility-Oriented Artifacts

Save model settings, histories, probabilities,
checkpoints and experimental metrics.

### Evidence Over Unverified Claims

Distinguish source-level capabilities,
recorded reference results, theoretical
calculations and independently reproduced
experimental evidence.

### Responsible Medical AI Research

Treat model predictions as research outputs
rather than autonomous medical decisions.

---

## Current Limitations

### Scientific Limitations

- Recorded performance is dataset-specific.
- Original reference experiment artifacts are not published.
- External clinical validation is not established.
- Prospective clinical evaluation is not established.
- Repeated-seed reference statistics are not published.
- Confidence intervals are not published.
- Cross-institutional generalization is not established.
- Probability calibration is not evaluated.
- Parameter-matched architecture comparisons are not established.
- Clinical annotation validity of Grad-CAM is not established.

### Experimental Limitations

- Threshold selection is repeated across training epochs.
- Comparison workflows evaluate the test set for each model.
- Patient-level split independence is not enforced.
- Dataset content and duplicate checks are incomplete.
- Training and evaluation loss definitions may differ.
- Checkpoint evaluation requires matching preprocessing settings.
- Augmentation validity is dataset-dependent.
- Exact reference experiment reproduction is not guaranteed.

### Software Engineering Limitations

- The implementation remains a single Python module.
- Dependency versions are not pinned.
- The repository does not contain automated unit tests.
- Automated integration tests are not included.
- Continuous integration is not configured.
- Output files can be overwritten by repeated experiments.
- Dataset and checkpoint provenance are incomplete.
- Formal hardware and latency benchmarking is not published.
- Production deployment infrastructure is not implemented.
- Pretrained model checkpoints are not attached to releases.

### Medical AI Limitations

- The software is not a certified medical device.
- Clinical reliability has not been established.
- Predictions should not be treated as diagnostic decisions.
- Grad-CAM does not establish clinically reliable localization.
- Reported experimental metrics are not evidence of clinical safety.

These limitations identify the current
research and engineering boundaries.

They should remain explicit when presenting
or extending the original implementation.

---

## Research and Engineering Roadmap

```mermaid
flowchart TD

    A["Original Research Architecture"]
    A --> B["Dependency Specification"]
    B --> C["Automated Unit and Integration Tests"]
    C --> D["Continuous Integration"]
    D --> E["Modular Research Package"]
    E --> F["Dataset Integrity and Provenance"]
    F --> G["Reproducible Experiment Benchmarks"]
    G --> H["Repeated-Run Statistical Evaluation"]
    H --> I["Calibration and Robustness Analysis"]
    I --> J["External Research Validation"]

    classDef current fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef future fill:#334155,stroke:#94a3b8,color:#ffffff

    class A current
    class B,C,D,E,F,G,H,I,J future
```

The roadmap below applies to this original
Med-AGCNet repository.

It does not describe the implementation
status of the separate Med-AGCNet-V2
project.

### Implemented Research Foundation

- [x] Custom Med-AGCNet neural architecture.
- [x] Adaptive Global Context Blocks.
- [x] Depthwise local convolution.
- [x] Large receptive-field convolution.
- [x] Global context attention.
- [x] Channel-wise adaptive fusion.
- [x] Residual feature refinement.
- [x] Hierarchical feature learning.
- [x] NPZ dataset adapter.
- [x] ImageFolder dataset support.
- [x] Synthetic dataset mode.
- [x] Image augmentation.
- [x] Weighted classification loss.
- [x] Weighted sampling.
- [x] AdamW optimization.
- [x] Cosine annealing.
- [x] Optional automatic mixed precision.
- [x] Optional gradient clipping.
- [x] Optional early stopping.
- [x] Validation-based checkpoint selection.
- [x] Binary threshold optimization.
- [x] Classification evaluation metrics.
- [x] Baseline comparison framework.
- [x] Architecture ablation framework.
- [x] Grad-CAM explanation generation.
- [x] Single-image inference.
- [x] Model checkpoint persistence.
- [x] Experiment artifact exports.
- [x] Environment metadata recording.
- [x] Research report generation.
- [x] Software citation metadata.
- [x] MIT software license.
- [x] Published GitHub releases.

### Future Engineering Work

- [ ] Add explicit dependency specification.
- [ ] Add reproducible dependency locking.
- [ ] Add data and artifact ignore rules.
- [ ] Add automated architecture tests.
- [ ] Add preprocessing and dataset tests.
- [ ] Add threshold-selection tests.
- [ ] Add classification-metric tests.
- [ ] Add checkpoint round-trip tests.
- [ ] Add Grad-CAM integration tests.
- [ ] Add end-to-end synthetic smoke tests.
- [ ] Configure GitHub Actions.
- [ ] Separate domain modules without losing capabilities.
- [ ] Improve dataset content and label validation.
- [ ] Add dataset integrity and duplicate checks.
- [ ] Improve checkpoint preprocessing consistency.
- [ ] Standardize loss definitions across evaluation paths.
- [ ] Introduce immutable experiment identifiers.
- [ ] Associate artifacts with source commit identifiers.
- [ ] Publish reproducible experiment configurations.
- [ ] Publish verified reference experiment artifacts.
- [ ] Evaluate additional medical-imaging datasets.
- [ ] Perform repeated-seed statistical analysis.
- [ ] Establish parameter-matched comparison protocols.
- [ ] Expand architecture ablation analysis.
- [ ] Perform model calibration analysis.
- [ ] Investigate robustness and domain shift.
- [ ] Benchmark inference latency and memory usage.
- [ ] Evaluate additional explainability methods.
- [ ] Publish appropriately reviewed pretrained checkpoints.
- [ ] Explore a packaged research inference interface.
- [ ] Investigate independent external research validation.

---

## Release History

| Release | Description |
|---|---|
| [v1.0.0](https://github.com/mahmmooudian/Med-AGCNet/releases/tag/v1.0.0) | Initial public research implementation |
| [v1.0.1](https://github.com/mahmmooudian/Med-AGCNet/releases/tag/v1.0.1) | Updated citation metadata and research release documentation |

The original repository preserves the
first-generation research implementation.

For separate subsequent research development,
see:

[Med-AGCNet-V2](https://github.com/mahmmooudian/Med-AGCNet-V2)

---

## Citation

If Med-AGCNet is used in academic research,
please cite the software using its
repository citation metadata.

The authoritative software citation file is:

[`CITATION.cff`](CITATION.cff)

### Software Citation

Mahmoudian, Amir Mohammad. (2026).
*Med-AGCNet: Adaptive Global Context Network
for Medical Image Classification*.
Version 1.0.1. GitHub.

### BibTeX

```bibtex
@misc{mahmoudian2026medagcnet,
  author       = {Mahmoudian, Amir Mohammad},
  title        = {Med-AGCNet: Adaptive Global Context Network
                  for Medical Image Classification},
  year         = {2026},
  version      = {1.0.1},
  howpublished = {GitHub software repository},
  url          = {https://github.com/mahmmooudian/Med-AGCNet},
  note         = {Research software}
}
```

This entry represents a software citation.

It does not claim that a corresponding
journal paper has been formally published.

Formal publication details should be added
when independently available.

---

## Disclaimer

Med-AGCNet is intended exclusively for
research and educational purposes.

The implementation is not a certified
medical device and has not established
clinical safety or effectiveness.

It must not be used as an independent
system for:

- Clinical diagnosis.
- Treatment selection.
- Patient management.
- Clinical triage.
- Screening decisions.
- Autonomous medical decision-making.

The recorded classification metrics
describe experimental performance
under a specific research context.

They do not establish performance
in real-world clinical deployment.

Medical data processing and clinical
research require appropriate authorization,
ethical review where applicable, domain
expertise and compliance with relevant
requirements.

---

## Author

**Amir Mohammad Mahmoudian**

AI Engineer and researcher focused on:

- Deep learning.
- Computer vision.
- Medical image analysis.
- Explainable artificial intelligence.
- Neural network architecture design.
- Applied machine learning.
- Intelligent systems engineering.
- Reproducible AI research.

[GitHub](https://github.com/mahmmooudian) ·
[LinkedIn](https://www.linkedin.com/in/amirmohmmadmahmoudian/) ·
[Portfolio](https://mahmmooudian.github.io/)

---

## License

This software is released under the MIT License.

See the [LICENSE](LICENSE) file for
software usage, modification and
distribution terms.

Third-party datasets, pretrained weights
and other external resources may be
subject to separate licensing conditions.

---

<div align="center">

### Learn. Contextualize. Explain. Validate.

**Deep Learning × Adaptive Context × Explainable Artificial Intelligence**

Building transparent, inspectable and reproducibility-oriented
intelligent systems for medical imaging research.

If this repository supports your research,
consider giving it a star.

</div>
