<div align="center">

<img src="assets/banner.svg" width="100%" alt="KLT FEATURE TRACKER"/>

</div>

---

<div align="center"><sub>— TABLE OF CONTENTS —</sub></div>

&nbsp;[Overview](#overview) &nbsp;·&nbsp; [Versions](#versions) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Project Structure](#project-structure) &nbsp;·&nbsp; [Prerequisites](#prerequisites) &nbsp;·&nbsp; [Build & Run](#build--run) &nbsp;·&nbsp; [Profiling](#profiling) &nbsp;·&nbsp; [Troubleshooting](#troubleshooting) &nbsp;·&nbsp; [Team](#team)

---

## Overview

GPU-accelerated implementation of the **Kanade-Lucas-Tomasi (KLT) feature tracking algorithm** — a foundational computer vision technique for detecting and tracking salient image features across frames. This project benchmarks four progressively optimized implementations: a CPU baseline, a naive GPU port, an optimized CUDA version with memory pools and streams, and an OpenACC directive-based version.

Built on **Ubuntu** using **C, CUDA, and OpenACC** as part of a GPU Computing course at **FAST NUCES Islamabad**. The goal: measure real-world speedup at both standard (320×240) and 4K (3840×2160) resolutions.

---

## Versions

### V1 — CPU Baseline (D1)
Sequential C implementation. Single-threaded. Establishes the performance baseline that all GPU versions are measured against.

- Pure C — `gcc` compiled
- Gaussian pyramid construction on CPU
- Convolution and feature selection fully sequential
- **Time at 320×240: ~0.107s**

### V2 — Naive GPU (D2)
Direct port of the CPU code to CUDA without any GPU-specific optimizations. Demonstrates that naively moving code to GPU is not enough — memory transfer overhead dominates.

- Kernels launched per operation with no overlap
- Global memory only — no shared memory
- `cudaMalloc`/`cudaFree` called per iteration
- **Time at 320×240: ~2.340s — 22× slower than CPU**
- This version exists to show what not to do

### V3 — Optimized CUDA GPU (D3)
Production-grade CUDA implementation with multiple optimization layers applied simultaneously.

**Optimizations:**
1. **GPU Memory Pool** (`gpu_memory_pool.cu`) — pre-allocated GPU memory block; eliminates per-iteration `cudaMalloc`/`cudaFree` overhead
2. **Pinned Memory** — page-locked host memory for faster DMA transfers between CPU and GPU
3. **CUDA Streams** — 3 async streams overlap computation with memory transfers
4. **Shared Memory** — on-chip cache used in convolution kernels (`convolve_gpu_shared.cu`)
5. **Optimized Launch Config** — thread block sizes tuned for occupancy on RTX 40xx (sm_86/sm_89)
6. **Separable Convolution** (`convolve_separable_gpu.cu`) — 2D Gaussian separated into two 1D passes

- **Time at 320×240: ~0.072s — 1.48× faster than CPU**
- **Time at 4K: ~94.75s — 5.0× faster than CPU**
- **Pure kernel speedup: up to 270× over CPU**

### V4 — OpenACC (D4)
Compiler-directive approach using NVIDIA's `nvc` compiler. Adds `#pragma acc` annotations to existing C code — no CUDA kernels written manually.

- `convolve_openacc.c`, `pyramid_openacc.c`, `feature_ops_openacc.c`
- Compiled with `nvc -acc=gpu -gpu=cc86`
- Simpler to write than CUDA but less control over memory layout
- **Time at 320×240: ~0.242s — 0.44× (slower than CPU at small res)**
- **Time at 4K: ~56.85s — 8.33× faster than CPU** — outperforms CUDA at scale due to better memory access patterns from the compiler

---

## Results

### Standard Resolution (320×240)

| Version | Time | Speedup | Notes |
|---------|------|---------|-------|
| V1 — CPU | 0.107s | 1.0× | Baseline |
| V2 — Naive GPU | 2.340s | 0.04× | Transfer overhead dominates |
| V3 — Optimized CUDA | 0.072s | **1.48×** | Memory pools + streams + shared mem |
| V4 — OpenACC | 0.242s | 0.44× | Compiler directives, overhead at small res |

### 4K Resolution (3840×2160)

| Version | Time | Speedup |
|---------|------|---------|
| V1 — CPU | 473.74s | 1.0× |
| V3 — Optimized CUDA | 94.75s | **5.0×** |
| V4 — OpenACC | 56.85s | **8.33×** |

### Benchmark Statistics (10 iterations, 320×240)

```
Iteration | CPU Time | CUDA Wall | CUDA Kern | ACC Wall | ACC Kern
----------|----------|-----------|-----------|----------|----------
        1 |   0.1067 |    0.0719 |    0.0019 |   0.2418 |   0.0134
        2 |   0.1065 |    0.0721 |    0.0019 |   0.2415 |   0.0135
       ...

STATISTICS:
  CPU Time:      Avg=0.1066s  StdDev=0.0001s
  CUDA Wall:     Avg=0.0720s  StdDev=0.0002s
  CUDA Kernel:   Avg=0.0019s  StdDev=0.0000s
  OpenACC Wall:  Avg=0.2416s  StdDev=0.0002s

Average Speedups:
  CUDA:    56.2× (computational kernel only)
  OpenACC: 7.9× (computational kernel only)
```

### Key Takeaways

- **270× kernel speedup** — but only **5× end-to-end** at standard res; the gap is memory transfer overhead
- **V2 → V3 improvement: 78×** — most of this comes from eliminating repeated `cudaMalloc`/`cudaFree`
- **OpenACC wins at 4K** — better at large data where computation outweighs transfer cost
- **CUDA wins overall control** — explicit memory management allows tighter optimization

---

## Project Structure

```
KLT-Feature-Tracker-Acceleration-on-GPUs/
│
├── assets/
│   └── banner.svg
│
├── D4/                              # Main source directory
│   ├── Makefile                     # Full build system for all versions
│   │
│   ├── CPU Sources (shared by V1, V3, V4):
│   ├── klt.c / klt.h                # Core KLT algorithm
│   ├── klt_util.c / klt_util.h      # Utility functions
│   ├── convolve.c / convolve.h      # CPU Gaussian convolution
│   ├── pyramid.c / pyramid.h        # CPU pyramid construction
│   ├── pyramid_wrapper.c            # Pyramid dispatch (CPU/GPU)
│   ├── selectGoodFeatures.c         # Feature point selection
│   ├── selectgoodfeatures_modified.c
│   ├── trackFeatures.c              # Feature tracking
│   ├── trackFeature_condensed.c
│   ├── storeFeatures.c              # Feature storage
│   ├── writeFeatures.c              # Feature output
│   ├── error.c / error.h            # Error handling
│   ├── pnmio.c / pnmio.h            # PGM image I/O
│   ├── base.h                       # Shared definitions
│   │
│   ├── V2/V3 CUDA Sources:
│   ├── gpu_memory_pool.cu/.h        # Pre-allocated GPU memory pool
│   ├── gpu_stats.h                  # GPU stats structures
│   ├── gpu_stats_unified.c/.cu      # Unified stats collection
│   ├── convolve_gpu.cu              # GPU convolution (global mem)
│   ├── convolve_gpu_shared.cu       # GPU convolution (shared mem)
│   ├── convolve_separable_gpu.cu    # Separable Gaussian convolution
│   ├── convolve_wrapper.c           # Dispatch CPU/GPU convolution
│   ├── pyramid_gpu.cu               # GPU pyramid construction
│   ├── pyramid_wrapper.c            # Dispatch CPU/GPU pyramid
│   ├── feature_ops_gpu.cu           # GPU feature ops
│   ├── feature_ops_wrapper.c/.h     # Feature ops dispatch
│   ├── test_streams.c               # CUDA streams test harness
│   │
│   ├── V4 OpenACC Sources:
│   ├── convolve_openacc.c           # OpenACC convolution
│   ├── pyramid_openacc.c            # OpenACC pyramid
│   ├── feature_ops_openacc.c        # OpenACC feature ops
│   │
│   ├── Examples:
│   ├── example1.c                   # Basic feature detection
│   ├── example2.c                   # Feature tracking demo
│   ├── example3.c                   # Main benchmark test
│   ├── example4.c                   # Read saved features
│   ├── example5.c                   # Extended tracking
│   │
│   └── Analysis Scripts:
│       ├── speedup.py               # Speedup visualization
│       ├── speedup_calculator.py    # Statistical speedup calc
│       ├── batch_benchmark.py       # Multi-run benchmarking
│       ├── compare_features.py      # Feature output comparison
│       ├── gpu_cpu_fair_compare.py  # Fair CPU vs GPU comparison
│       ├── hybrid_perf_analysis.py  # Hybrid performance analysis
│       ├── performance_report.py    # Full performance report
│       └── graph_generator.py       # Graph generation
│
└── Dataset/
    ├── img0.pgm ... img9.pgm        # 10 PGM test images (320×240)
    └── readme                       # Dataset description
```

---

## Prerequisites

```bash
# NVIDIA GPU (compute capability 8.6+ for RTX 40xx)
# Ubuntu 20.04 / 22.04

# CUDA Toolkit 12.4+
sudo apt install nvidia-cuda-toolkit

# NVIDIA HPC SDK (for OpenACC / nvc compiler)
# Download from: https://developer.nvidia.com/hpc-sdk

# GCC
sudo apt install gcc

# Python (for analysis scripts)
sudo apt install python3 python3-pip
pip3 install matplotlib numpy pandas
```

Verify GPU:
```bash
nvidia-smi
nvcc --version
nvc --version
```

---

## Build & Run

> All commands run from the `D4/` directory. Copy images from `Dataset/` into `D4/` before running.

```bash
cd D4
cp ../Dataset/*.pgm .
```

### Build all versions

```bash
make build_all
```

### Run quick comparison (no rebuild)

```bash
make compare_fast
```

### Run full benchmark (10 iterations each)

```bash
make benchmark_all
```

---

### Build individual versions

```bash
make build_cpu       # V1 — CPU only
make build_gpu       # V3 — Optimized CUDA
make build_openacc   # V4 — OpenACC
```

### Run individual versions

```bash
make run_only_cpu
make run_only_gpu
make run_only_openacc
```

---

### Run specific examples

```bash
# Default is example3 (main benchmark)
make EXAMPLE=example3 compare

# Other examples
make EXAMPLE=example1 compare
make EXAMPLE=example2 compare
make EXAMPLE=example4 compare   # Requires example3 features.txt first
make EXAMPLE=example5 compare
```

---

### GPU architecture — edit Makefile line 17 for your GPU

```makefile
# RTX 4050 / 40xx series (default)
NVCCFLAGS = ... -arch=compute_86 -code=sm_86,sm_89

# RTX 3090 / 30xx series
NVCCFLAGS = ... -arch=compute_86 -code=sm_86

# RTX 2080 / 20xx series
NVCCFLAGS = ... -arch=compute_75 -code=sm_75
```

And for OpenACC (Makefile line 13):
```makefile
# RTX 40xx
ACCFLAGS = -O3 -acc=gpu -gpu=cc86 -Minfo=accel -g

# RTX 30xx
ACCFLAGS = -O3 -acc=gpu -gpu=cc80 -Minfo=accel -g
```

---

## Profiling

### NVIDIA Nsight Systems

```bash
make profile_nsys           # Profile V3 (CUDA)
make profile_v4_nsys        # Profile V4 (OpenACC)
make open_nsys              # Open Nsight GUI
make view_nsys              # Print nsys stats to terminal
```

### View output

```bash
make view_nsys
make view_nvprof
```

### Profile a specific example

```bash
make EXAMPLE=example3 profile_nsys
```

---

### Output files

Results saved to `out/`:

```
out/
├── example3_cpu/
│   ├── output.txt
│   └── features.txt
├── example3_gpu/
│   ├── output.txt
│   └── features.txt
└── example3_openacc/
    ├── output.txt
    └── features.txt
```

---

### Clean

```bash
make clean          # Remove build artifacts
make clean_outputs  # Remove out/ directories
make clean_all      # Full deep clean
```

---

## Troubleshooting

**GPU not detected:**
```bash
nvidia-smi
```

**Wrong architecture error:**
Edit `NVCCFLAGS` in Makefile line 17 to match your GPU's compute capability.

**OpenACC build fails:**
Ensure `nvc` is in PATH — it comes with NVIDIA HPC SDK, not the standard CUDA Toolkit.

**Build fails after changes:**
```bash
make clean_all
make build_all
```

**example4/example5 fails:**
These depend on `features.txt` generated by example3. Run example3 first:
```bash
make EXAMPLE=example3 compare
make EXAMPLE=example4 compare
```

---

## Team

<div align="center">

| | Name | Roll No. |
|--|------|----------|
| `>` | **Muhammad Rafique** | 23i-0747 |
| `>` | **Ruhan Kamran** | 23i-0062 |

**GPU Computing · FAST NUCES Islamabad**

</div>

---

<div align="center">
<sub>github.com/ruhank-dev</sub>
</div>
