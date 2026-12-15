# Vulkan Transformer Inference Engine

A from-scratch transformer inference engine written in **C** with **Vulkan compute shaders**, targeting transformer architectures such as GPT-2 and LLaMA on any device with a Vulkan driver: discrete and integrated desktop GPUs as well as ARM boards (Mali / Panfrost). A **BLIS**-accelerated CPU path serves as both the reference implementation and the fallback.

The transformer building blocks (matmul, normalization, activations, softmax, attention, MHA/GQA) are implemented and validated against PyTorch (CPU) and against the CPU reference (Vulkan).

---

## Table of Contents

- [What's implemented](#whats-implemented)
- [Architecture](#architecture)
- [GPU partitions and kernel lookup table](#gpu-partitions-and-kernel-lookup-table)
- [Directory structure](#directory-structure)
- [Prerequisites & installation](#prerequisites--installation)
- [Building](#building)
- [Running](#running)
- [Using the kernels from C](#using-the-kernels-from-c)
- [Testing & verification](#testing--verification)

---

## What's implemented

### Kernels

| Op | CPU (C / BLIS) | Vulkan (GLSL → SPIR-V) | Validated against |
|---|:-:|:-:|---|
| **MatMul** `C = A·B` | Yes (`bli_sgemm`) | Yes | CPU ↔ GPU (`./engine`) |
| **Add** (element-wise) | Yes | Yes | CPU ↔ GPU |
| **Scale** (in-place `x *= α`) | Yes | Yes | CPU ↔ GPU |
| **ReLU** | Yes | Yes | PyTorch + CPU ↔ GPU |
| **SiLU / Swish** | Yes | Yes | PyTorch + CPU ↔ GPU |
| **GELU** (tanh approx.) | Yes | Yes | PyTorch + CPU ↔ GPU |
| **Sigmoid** | Yes | Shader only | PyTorch |
| **Softmax** (row-wise, numerically stable) | Yes | Yes | PyTorch + CPU ↔ GPU |
| **RMSNorm** | Yes | Yes (shared-memory reduction) | PyTorch + CPU ↔ GPU |
| **LayerNorm** | Yes | Yes (shared-memory reduction) | PyTorch + CPU ↔ GPU |
| **Scaled dot-product attention** (optional causal mask) | Yes | No (causal-mask shader only) | PyTorch `scaled_dot_product_attention` |
| **Multi-Head Attention (MHA)** | Yes | No | PyTorch `nn.MultiheadAttention` |
| **Grouped-Query Attention (GQA)** | Yes | No | PyTorch SDPA `enable_gqa=True` |

### Vulkan backend

- **Automatic device selection.** It scores every physical device (discrete > integrated > CPU/software) and prefers a **dedicated compute queue** (async compute) over a graphics+compute queue.
- **Push descriptors** (`VK_KHR_push_descriptor`) with **one universal pipeline layout**: 6 storage-buffer bindings plus a 24-byte push-constant block, shared by every shader. No descriptor pools or sets to manage.
- **Universal push constants** (`PushParams { batch, M, N, K, eps, flags }`), so every kernel uses the same ABI.
- **Readable error reporting.** `vk_check()` prints the failing call, the `VkResult` name and code, and hints for device-lost or out-of-memory errors.
- **Command-recording helpers** (`vk_cmd_dispatch`, `vk_cmd_barrier`) for recording dispatches and compute-to-compute barriers into a caller-owned command buffer.

### GPU partitions and kernel lookup table

- **Kernel lookup table** (`src/kernals/lookup.c`). Each kernel has a number ID that maps to its name, its shader, and a CPU reference function pointer. Every shader in the table is compiled once at startup (`kernel_table_init`).
- **GPU partitions** (`src/backend/vulkan/partition.c`). The size of the GPU's memory is queried. Space for the data is reserved first, and the remaining memory is divided into N equal partitions. Each partition holds one loaded shader.
- **Config arrays.** A config is an array of kernel IDs, such as `{ KERNEL_RELU, KERNEL_GELU, KERNEL_SCALE }`. The first N kernels are loaded into the N partitions. Every kernel reads and writes the same reserved data region, so nothing is copied between partitions. All partitions are queued on the GPU at once. When the GPU signals that a kernel has finished, its `done` flag is set, the partition is unloaded, and the next kernel in the array is loaded into it and queued. The other partitions keep the GPU busy in the meantime.

### Validation programs

- **`./partition`** runs two config arrays through 3 GPU partitions and compares the result with the same kernels run on the CPU.
- **`./inference`** runs a small transformer-style FFN block (RMSNorm → MatMul → bias → GELU/SiLU/ReLU mix → MatMul → bias → residual → LayerNorm → classifier → Softmax). It runs the block on both CPU and Vulkan and compares all 13 intermediate tensors step by step.
- **`./engine`** is an interactive harness that runs each Vulkan kernel on large tensors (up to 4M elements, 1024³ matmul) against the CPU reference and reports MatMul throughput.
- **`make test`** runs the PyTorch reference suite: 9 test scripts, with 100–1000 randomised cases each, for the CPU kernels.

---

## Architecture

```
            ┌──────────────────────────────────────────────┐
            │  inference.c / vulkantest.c / Python (ctypes)│
            └───────────────┬──────────────────────────────┘
                            │  kernel_<op>_{cpu,vulkan}_f32_forward(...)
            ┌───────────────┴──────────────────────────────┐
            │            src/kernals/*.c                   │
            │  CPU path: plain C / BLIS                    │
            │  GPU path: upload → dispatch → download      │
            └───────┬───────────────────────────┬──────────┘
                    │                           │
      ┌─────────────┴───────────┐   ┌───────────┴──────────────────┐
      │ BLIS (sgemm, scalv, …)  │   │ src/backend/vulkan/          │
      └─────────────────────────┘   │  context.c  – instance/device│
                                    │  memory.c   – tensor buffers │
                                    │  pipeline.c – SPIR-V/layouts │
                                    │  tensor_ops.c – dispatch     │
                                    └───────────┬──────────────────┘
                                                │
                                    ┌───────────┴──────────────────┐
                                    │ src/shaders/*.comp → *.spv   │
                                    └──────────────────────────────┘
```

Every op has the same naming scheme: `kernel_<op>_cpu_f32_forward(...)` and `kernel_<op>_vulkan_f32_forward(VkContext*, ...)`. Both take and return **host pointers**. Each Vulkan call allocates GPU buffers, uploads the data, dispatches, waits, and downloads the result.

---

## GPU partitions and kernel lookup table

### Kernel lookup table

| ID | Kernel | Shader | CPU reference |
|---|---|---|---|
| 1 | `KERNEL_RELU` | `relu.spv` | `kernel_relu_cpu_f32_forward` |
| 2 | `KERNEL_GELU` | `gelu.spv` | `kernel_gelu_cpu_f32_forward` |
| 3 | `KERNEL_SILU` | `silu.spv` | `kernel_silu_cpu_f32_forward` |
| 4 | `KERNEL_SCALE` | `scale.spv` (alpha 0.5) | `kernel_scale_cpu_f32` |

```c
kernel_table_init(&ctx);                             // compile every shader once, after vk_init
const KernelEntry* k = kernel_lookup(KERNEL_GELU);   // k->name, k->spv_path, k->cpu
VkPipeline p = kernel_pipeline(KERNEL_GELU);         // the compiled shader
kernel_table_cleanup(&ctx);                          // before vk_cleanup
```

To add a kernel, add an ID to the enum in `inc/kernals/lookup.h` and a row to `KERNEL_TABLE` in `src/kernals/lookup.c`.

### Running a config through the partitions

```c
static const uint32_t CONFIG[] = { KERNEL_RELU, KERNEL_GELU, KERNEL_SCALE, KERNEL_SILU };

PartitionTable table;
vk_partitions_init(&ctx, &table, 3, len * sizeof(float)); // reserve data, split the rest in 3
vk_partitions_run(&ctx, &table, CONFIG, 4, data, len);  // data in, result out
vk_partitions_cleanup(&ctx, &table);
```

GPU memory is laid out as `[ data | partition 0 | partition 1 | partition 2 ]`. With 3 partitions, the run goes like this:

1. The input is copied into the data region. Kernels 1 to 3 of the config are loaded into partitions 0 to 2, and all three are queued on the GPU. Loading only assigns a shader that `kernel_table_init` already compiled.
2. The GPU runs them in order. Each partition starts with a barrier, so it waits for the one before it to finish writing the data region.
3. When kernel 1 finishes, the GPU signals partition 0's fence, which sets its `done` flag. Partition 0 is unloaded, kernel 4 of the config is loaded into it, and it is queued. Meanwhile the GPU is already running kernels 2 and 3.
4. This repeats until the last kernel. The data region is then copied back to the CPU.

Each partition has its own command buffer and fence (`VkFence`). The fence is how the GPU sets the `done` flag.

---

## Directory structure

```text
.
├── architectures/            # Reference papers (GPT-2, LLaMA)
├── inc/
│   ├── backend/
│   │   ├── vk_core.h         # VkContext, vk_init/cleanup, vk_check, pipeline creation
│   │   ├── vk_mem.h          # VkTensorBuffer, allocate/free
│   │   ├── vk_ops.h          # PushParams, vk_dispatch, vk_cmd_dispatch, vk_cmd_barrier
│   │   └── vk_partition.h    # GPU partitions: init, load, unload, run a config
│   └── kernals/              # One header per op (CPU + Vulkan prototypes), lookup.h
├── src/
│   ├── backend/vulkan/       # context.c, memory.c, pipeline.c, tensor_ops.c, partition.c
│   ├── kernals/              # One .c per op, lookup.c (kernel lookup table)
│   └── shaders/              # GLSL compute shaders (.comp) + compiled SPIR-V (.spv)
├── tests/
│   ├── run_tests.py          # Runs every unit test script
│   ├── requirements.txt      # torch, numpy
│   └── unit/                 # PyTorch reference tests (ctypes → build/libkernels.so)
├── partitiontest.c           # Runs config arrays through GPU partitions vs CPU
├── inference.c               # End-to-end CPU vs Vulkan FFN-block validation
├── vulkantest.c              # Interactive per-kernel Vulkan test harness
├── Makefile
└── *-requirements.txt        # System packages per distro
```

---

## Prerequisites & installation

You need: a C compiler (GCC or Clang), the Vulkan loader and headers, `glslc` (shaderc), a Vulkan driver for your GPU, BLIS, and Python 3 with PyTorch for the test suite.

### Fedora

```bash
sudo dnf install $(cat fedora-requirements.txt)
```

### Ubuntu

```bash
sudo dpkg --add-architecture i386
sudo apt update
sudo apt install $(cat ubuntu-requirements.txt)
```

### Debian (ARM / embedded, e.g. Mali GPUs on Panfrost/PanVK)

```bash
# 1. Enable backports (for a recent Mesa with PanVK)
echo "deb http://deb.debian.org/debian bookworm-backports main contrib non-free non-free-firmware" \
  | sudo tee /etc/apt/sources.list.d/backports.list
sudo apt update

# 2. Build tools and dependencies
xargs -a arm-debian-requirements.txt sudo apt install -y

# 3. Recent Vulkan drivers from backports
sudo apt install -t bookworm-backports mesa-vulkan-drivers -y
```

### BLIS from source (recommended)

The Makefile links against `/usr/local/lib/libblis`. Building BLIS yourself gives const-correct headers and kernels tuned for your CPU:

```bash
git clone https://github.com/flame/blis.git
cd blis
./configure auto
make -j$(nproc)
sudo make install
```

### Check your Vulkan setup

```bash
vulkaninfo --summary     # should list at least one GPU
```

### Python test dependencies

```bash
pip install -r tests/requirements.txt
```

---

## Building

| Target                | Command               | Output                                                             |
| --------------------- | --------------------- | ------------------------------------------------------------------ |
| Kernel shared library | `make` / `make build` | `build/libkernels.so` (CPU + Vulkan kernels, used by Python tests) |
| Compile shaders       | `make shaders`        | `src/shaders/*.spv` from `*.comp` via `glslc`                      |
| Vulkan test harness   | `make engine`         | `./engine`                                                         |
| End-to-end demo       | `make inference`      | `./inference`                                                      |
| Partition test        | `make partition`      | `./partition`                                                      |
| PyTorch test suite    | `make test`           | builds the library, runs `tests/run_tests.py`                      |
| Clean                 | `make clean`          | removes `build/`, `engine`, `inference`, `partition`               |

> Precompiled `.spv` files are committed, so `glslc` is only needed if you change a shader.
> The default flags are `-O3 -march=native -ffast-math`. Binaries are tuned for **the machine they are built on** and may not run on a different CPU.

---

## Running

> **Run every binary from the repository root.** Shaders are loaded from the relative path `src/shaders/*.spv`.

### GPU partition test

```bash
make partition
./partition
```

For each config, the output shows the GPU memory and partition size, every load, done and unload event, and `Status: SUCCESS` when the GPU result matches the CPU.

### End-to-end validation

```bash
make inference
./inference
```

Expected output: the selected GPU, then a `[CHECK] … PASS` line for each of the 13 pipeline steps, and finally `Inference engine validation: ALL STEPS PASSED`.

### Per-kernel Vulkan harness

```bash
make engine
./engine          # interactive menu: 1–9 to test a kernel, 0 to exit
```

To run every test non-interactively:

```bash
printf '1\n2\n3\n4\n5\n6\n7\n8\n9\n0\n' | ./engine
```

### ARM Mali / Panfrost

PanVK is not yet marked conformant, so it has to be enabled explicitly:

```bash
export PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/panfrost_icd.json
./engine
```

### Enabling Vulkan validation layers (debugging)

In `src/backend/vulkan/context.c`, uncomment the `VK_LAYER_KHRONOS_validation` lines in `vk_init()` and rebuild.

---

## Using the kernels from C

```c
#include "inc/backend/vk_core.h"
#include "inc/kernals/matmul.h"
#include "inc/kernals/rmsnorm.h"
#include "inc/kernals/softmax.h"

int main(void) {
    VkContext ctx = {0};
    if (!vk_init(&ctx)) return 1;           // picks the best GPU automatically

    enum { M = 4, K = 8, N = 16 };
    float x[M * K], w[K * N], y[M * N], norm_w[K], xn[M * K];
    /* ... fill x, w, norm_w ... */

    // RMSNorm over each of the M rows (row-major [M, K])
    kernel_rmsnorm_vulkan_f32_forward(&ctx, x, norm_w, xn, M, K, 1e-5f);

    // y[M,N] = xn[M,K] · w[K,N]   (row-major; last arg = optional timing out-param)
    kernel_matmul_vulkan_f32_forward(&ctx, xn, w, y, M, N, K, NULL);

    // Row-wise softmax over y
    kernel_softmax_vulkan_f32_forward(&ctx, y, y, M, N);

    // The same ops on the CPU: kernel_<op>_cpu_f32_forward(...) with the same
    // arguments, minus ctx.
    vk_cleanup(&ctx);
    return 0;
}
```

Build it like the demo:

```bash
gcc -O3 -Iinc -I/usr/local/include -o myprog myprog.c src/kernals/*.c src/backend/vulkan/*.c \
    -L/usr/local/lib -lblis -lm -lvulkan
```

**Conventions**

- All tensors are `float32`. They are **row-major** unless stated otherwise.
- Exception: `kernel_attention_cpu_f32_forward` takes and returns **column-major** (Fortran-order) `Q, K, V, out` of shape `[n, d]`. `kernel_multiattention_cpu_f32_forward` takes row-major `X [n, d]` and `W_Q [d, d]`, `W_K`/`W_V` `[d, kv_h·d/q_h]`, `W_O [d, d]`, handles the layout internally, and writes a row-major `out [n, d]`.
- MHA vs GQA: pass `q_h == kv_h` for MHA and `q_h > kv_h` for GQA. `d` must be divisible by `q_h`, and `q_h` must be divisible by `kv_h`.

---

## Testing & verification

There are four layers of verification:

1. **PyTorch reference tests** (`make test`). These load `build/libkernels.so` through `ctypes` and compare each CPU kernel against `torch` / `torch.nn.functional`:

   | Suite | Cases | Shapes | Tolerance |
   |---|---|---|---|
   | LayerNorm, RMSNorm | 100 | dim ∈ {512…4096}, seq 1–511, input scales ×100 / ×0.01 | 1e-5 (max abs error ≤ 1e-4) |
   | Softmax | 1000 | 1 × (1–511) | rtol 1e-5, atol 1e-6 |
   | Attention (masked / unmasked) | 1000 each | L, D ∈ 1–63 | rtol 1e-5, atol 1e-6 |
   | MHA / GQA (masked / unmasked) | 1000 each | L=3, D=8, 2 heads / 4q:2kv heads | rtol 1e-3, atol 1e-4 |
   | GELU | 1000 | 1–999 | 1e-6 |
   | ReLU, SiLU, Sigmoid | 1000 | 100 | rtol 1e-3, atol 1e-4 |

2. **CPU ↔ Vulkan equivalence** (`./engine`). Each GPU kernel is compared element-by-element against the CPU path on large tensors.

3. **Pipeline equivalence** (`./inference`). All intermediate activations of a multi-op block are compared between CPU and GPU.

4. **Partition equivalence** (`./partition`). Two config arrays are run through 3 GPU partitions, and the result is compared element by element with the same kernels run on the CPU.

Current results on an AMD Radeon (RADV Renoir) iGPU: all 9 PyTorch suites pass, all 9 Vulkan kernels match the CPU, all 13 pipeline steps pass, and both partition configs match the CPU on all 1,048,576 elements.
