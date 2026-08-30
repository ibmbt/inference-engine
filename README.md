# Vulkan Modular Transformer Inference Engine

A lightweight, architecture-independent transformer inference engine written in C and Vulkan Compute shaders. It provides high-performance kernel implementations for CPU (accelerated with BLIS and OpenMP) and GPU (accelerated via Vulkan SPIR-V compute pipelines), targeting architectures such as LLaMA and GPT-2.

## Table of Contents

- [Directory Structure](#directory-structure)
- [Prerequisites & Installation](#prerequisites--installation)
  - [Fedora](#fedora)
  - [Ubuntu](#ubuntu)
  - [Debian (ARM / Embedded)](#debian-arm--embedded)
  - [Building BLIS from Source](#building-blis-from-source-optional--recommended)
- [Build System & Commands](#build-system--commands)
- [Running the Engine](#running-the-engine)
  - [Interactive Kernel Test Suite](#1-interactive-kernel-test-suite)
  - [End-to-End Inference](#2-end-to-end-inference)
- [Implemented Kernels & Design Choices](#implemented-kernels--design-choices)
- [Testing & Verification](#testing--verification)

## Directory Structure

```text
.
├── architectures
│   ├── gpt-2.pdf
│   └── Llama.pdf
├── arm-debian-requirements.txt
├── fedora-requirements.txt
├── inc
│   ├── backend
│   │   ├── vk_core.h
│   │   ├── vk_mem.h
│   │   └── vk_ops.h
│   └── kernals/
├── inference.c
├── Makefile
├── README.md
├── src
│   ├── backend
│   │   └── vulkan
│   │       ├── context.c
│   │       ├── memory.c
│   │       ├── pipeline.c
│   │       └── tensor_ops.c
│   ├── kernals/
│   └── shaders/
├── tests/
│   ├── requirements.txt
│   ├── run_tests.py
│   └── unit/
├── ubuntu-requirements.txt
└── vulkantest.c
```


## Prerequisites & Installation

Install dependencies using your distribution's package manager:

### Fedora

Direct package install:

```bash
sudo dnf install vulkan-loader vulkan-loader-devel vulkan-tools vulkan-validation-layers vulkan-validation-layers-devel mesa-vulkan-drivers mesa-vulkan-drivers.i686 glslc glm-devel glfw-devel blis-openmp blis-openmp-devel
```

Or install via requirements file:

```bash
sudo dnf install $(cat fedora-requirements.txt)
```

### Ubuntu

```bash
sudo dpkg --add-architecture i386
sudo apt update
sudo apt install $(cat ubuntu-requirements.txt)
```

### Debian (ARM / Embedded)

For Debian Bookworm on ARM platforms (e.g., Mali GPUs running Panfrost/PanVK):

```bash
# 1. Add the Debian Backports repository safely
echo "deb http://deb.debian.org/debian bookworm-backports main contrib non-free non-free-firmware" | sudo tee /etc/apt/sources.list.d/backports.list

# 2. Update the package cache
sudo apt update

# 3. Install standard build tools and dependencies from main repository
xargs -a arm-debian-requirements.txt sudo apt install -y

# 4. Install modern Vulkan drivers from Backports
sudo apt install -t bookworm-backports mesa-vulkan-drivers -y
```

### Building BLIS from Source (Optional / Recommended)

To ensure const-correct headers and maximum optimization for your CPU architecture:

```bash
git clone https://github.com/flame/blis.git
cd blis
./configure auto
make -j$(nproc)
sudo make install
```

## Build System & Commands

The project uses `make` to compile kernels, SPIR-V shaders, shared libraries, and test executables.

| **Target**             | **Command**          | **Description**                                                            |
| ---------------------- | -------------------- | -------------------------------------------------------------------------- |
| **Build Library**      | `make` or `make build` | Compiles CPU kernels and Vulkan backend into `build/libkernels.so`         |
| **Compile Shaders**    | `make shaders`       | Compiles all GLSL compute shaders (`.comp`) to SPIR-V (`.spv`) via `glslc` |
| **Vulkan Test Suite**  | `make engine`        | Compiles shaders and builds the interactive hardware test harness (`./engine`) |
| **Inference Pipeline** | `make inference`     | Compiles shaders and builds the end-to-end inference binary (`./inference`) |
| **Unit Tests**         | `make test`          | Builds shared library and runs PyTorch validation suite (`tests/run_tests.py`) |
| **Clean All**          | `make clean`         | Removes `build/`, `engine`, `inference`, and generated binary files        |


## Running the Engine

### 1. Interactive Kernel Test Suite

Tests every individual kernel against CPU reference implementations:

```bash
./engine
```

For ARM Mali / Panfrost environments where the driver is non-conformant:

```bash
export PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/panfrost_icd.json
./engine
```

### 2. End-to-End Inference

Runs the full model inference loop:

```bash
./inference
```


## Implemented Kernels & Design Choices

All kernels are implemented with custom forward passes in C and matched in Vulkan GLSL compute shaders.

### 1. Softmax

- Combines `bli_dinvscalv` vector scaling with loop reduction for numerical stability (subtracting maximum value before exponentiation).

### 2. Self Attention

- Includes an optional masking flag for causal language modeling.
- Fully branchless implementation without `if` conditions in the inner compute loops, preventing thread divergence and branch mispredictions.

### 3. Multi-Head Attention & Grouped Query Attention (GQA)

- Unified, generic kernel supporting both standard Multi-Head Attention (MHA) and Grouped Query Attention (GQA).
- Configured using `q_h` (Query heads) and `kv_h` (Key/Value heads):
  - When `q_h == kv_h`: Executes standard Multi-Head Attention.
  - When `q_h != kv_h`: Executes Grouped Query Attention with broadcasted KV heads.
- Implemented using purely mathematical index calculations without dynamic branching.

### 4. Layer Normalization (LayerNorm)

- Evaluated both BLIS BLAS routines and direct C loop implementations.
- Direct looping approach benchmarked at **~3x faster** than standard BLIS calls due to low tensor reduction overhead, and was chosen as the default.

### 5. Root Mean Square Normalization (RMSNorm)

- Evaluated BLIS vector operations versus direct C implementation.
- Direct loop accumulation benchmarked at **~2x faster** than BLIS calls for target sequence lengths and embedding dimensions.

### 6. GELU (Gaussian Error Linear Unit)

- Constants for the approximation formula are pre-computed outside the loop.
- Computes standard continuous approximation per element across contiguous memory.

### 7. SiLU / Swish

- Direct loop computation applying `x * sigmoid(x)` per element.

### 8. ReLU

- Implemented using bitmasking and branchless selection to avoid conditional jump overhead on CPU and GPU pipelines.

### 9. Sigmoid

- Vectorized single-pass exponential calculation over input tensors.

### 10. Linear Algebra (MatMul, Add, Scale)

- **MatMul:** High-performance GEMM backed by BLIS `bli_sgemm` on CPU and tiled workgroup compute shaders on GPU.
- **Add / Scale:** Element-wise tensor addition and constant scalar multiplication.


## Testing & Verification

The test harness uses Python and PyTorch (`tests/run_tests.py`) to verify every C and Vulkan kernel:

1. Dynamically loads `build/libkernels.so` via `ctypes`.
2. Runs **1,000 randomized test iterations** per kernel with varying shapes, sequence lengths, and values.
3. Compares outputs against PyTorch standard operations (`torch.nn.functional` / native tensor ops) using strict floating-point tolerance checks (`rtol=1e-4`, `atol=1e-4`).

To run the verification suite:

```bash
pip install -r tests/requirements.txt
make test
```