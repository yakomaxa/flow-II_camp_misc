# Flow-II GPU Mini-Camp: PyMOL CUDA Development
## Overview

This repository contains environment inspection scripts, dependency lists, build scripts, smoke tests, and image regression tests for the PyMOL CUDA development project at the Flow-II GPU Mini-Camp, Nagoya University.

The primary objective is to port the existing PyMOL CPU ray tracer to CUDA while preserving its rendering behavior and maintaining CPU-only build compatibility.

The modified PyMOL source code is maintained in a separate repository. This repository provides supporting tools for reproducible development, testing, and benchmarking across different computing environments.

## Project Goals

- Implement a CUDA backend for the existing PyMOL ray tracer.
- Preserve the rendering behavior of the CPU implementation.
- Accelerate rendering of large molecular structures and high-resolution images.
- Maintain CUDA as an optional build-time feature.
- Use CPU-generated images as the correctness reference.
- Explore AI-agent-assisted GPU porting and performance optimization.

The proposed target command is:

```text
ray 4000, 3000, gpu=1
```

This interface is not yet implemented.

## Source Code Repository

The modified PyMOL source code is maintained in a separate fork of `pymol-open-source`.

- Development branch: `Flow-II_mini-camp`
- Original CPU baseline commit: `5c448d743291f79599b9570cd7dbd7d1f9c12bec`

Optional CUDA build support and the `cuda_test` command have already been implemented and validated on the local development machine.

The original CPU ray tracer has not been modified.

## Repository Structure

```text
flow-II_camp_misc/
├── README.md
├── apt_list.txt
├── conf.sh
├── pip_dependency.sh
├── build_pymol_cpu.sh
├── build_pymol_a6000.sh
├── cuda_test.py
├── test_image.py
├── pymol_cpu_test.png
└── smoke_test/
    ├── build.sh
    └── cuda_smoke.cu
```

| File | Description |
|---|---|
| `apt_list.txt` | Ubuntu system dependency list |
| `conf.sh` | System and development environment information |
| `pip_dependency.sh` | Python dependency installation |
| `build_pymol_cpu.sh` | CPU-only PyMOL build |
| `build_pymol_a6000.sh` | CUDA-enabled PyMOL build targeting RTX A6000 |
| `cuda_test.py` | PyMOL CUDA integration smoke test |
| `test_image.py` | CPU ray rendering and image comparison |
| `pymol_cpu_test.png` | CPU-generated reference image |
| `smoke_test/build.sh` | Standalone CUDA smoke test build script |
| `smoke_test/cuda_smoke.cu` | Standalone CUDA smoke test source |

## Development Environment

### Local Development Machine

The following environment has been successfully tested.

| Component | Specification |
|---|---|
| Operating system | Ubuntu 24.04.5 LTS |
| CPU architecture | x86_64 |
| GPU | NVIDIA RTX A6000 |
| GPU memory | 48 GB |
| Compute capability | 8.6 |
| NVIDIA driver | 580.178.04 |
| CUDA driver API version | 13.0 |
| CUDA Toolkit | 13.2 |
| CUDA compiler | nvcc 13.2.51 |
| GCC / G++ | 13.3.0 |
| CMake | 3.28.3 |
| Python | 3.13.12 |
| NumPy | 2.5.5 |
| PyMOL | 3.2.0a0 |

Both the standalone CUDA smoke test and the PyMOL CUDA integration test pass with this driver and toolkit combination.

### Target Supercomputer

The target environment for the mini-camp is Flow-II Type II at Nagoya University.

| Component | Specification |
|---|---|
| GPU | NVIDIA GB200 |
| GPU architecture | Blackwell |
| Compute capability | 10.0 |
| Planned CUDA architecture | `100-real` |
| Validation status | Pending |

The actual software environment, available modules, compiler versions, CPU architecture, and job submission procedures must be confirmed on Flow-II.

## Directory Layout

The current build and dependency installation scripts assume the following directory layout:

```text
~/pymol-open-source-cuda/
├── venv/
└── pymol-open-source_my/
    ├── setup.py
    ├── CMakeLists.txt
    ├── pyproject.toml
    └── ...
```

- `venv/` is the dedicated Python virtual environment.
- `pymol-open-source_my/` is the modified PyMOL source repository, checked out on the `Flow-II_mini-camp` branch.

The `flow-II_camp_misc` repository can be located separately.

The current scripts contain hard-coded paths for the local development machine. These paths must be adjusted when using a different directory layout or computing environment.

## Environment Inspection

Run the following command to inspect the current development environment:

```bash
bash conf.sh
```

This script reports:

- CPU architecture
- Operating system information
- NVIDIA GPU and driver information
- CUDA compiler version and location
- CMake version
- GCC and G++ versions
- Python version

Activate the intended Python environment before running the script if its Python version should be included in the report.

## Environment Setup

### System Dependencies

See `apt_list.txt` for the maintained list of Ubuntu system dependencies.

The required development packages include:

```bash
sudo apt install \
    build-essential \
    cmake \
    libgl-dev \
    libglew-dev \
    libglm-dev \
    libpng-dev \
    libfreetype-dev \
    libxml2-dev
```

VMD molfile plugins are disabled in the current build configuration. NetCDF development libraries are therefore not required for this configuration.

These commands are intended for the local Ubuntu development machine. On Flow-II, use the available environment modules or user-space installations instead.

### Python Environment

Create the Python virtual environment if it does not already exist:

```bash
mkdir -p ~/pymol-open-source-cuda
cd ~/pymol-open-source-cuda

python -m venv venv
source venv/bin/activate
```

Ensure that the modified PyMOL source repository is available at:

```text
~/pymol-open-source-cuda/pymol-open-source_my
```

Then, from the misc repository, install the Python dependencies:

```bash
bash pip_dependency.sh
```

The script activates the virtual environment and installs or updates:

- pip
- setuptools
- wheel
- NumPy (>= 2.0)
- Pillow
- pytest

The installed NumPy version is printed at the end.

Note that this script does not pin exact dependency versions.

## Standalone CUDA Smoke Test

Before building PyMOL with CUDA support, verify that the CUDA compiler, driver, runtime, and GPU are working correctly.

From the root of this repository:

```bash
cd smoke_test
bash build.sh
cd ..
```

The test performs GPU identification, device memory allocation, kernel execution, synchronization, device-to-host memory transfer, and memory deallocation.

Verified output on the RTX A6000:

```text
Driver API version: 13000
Runtime version: 13020
GPU: NVIDIA RTX A6000
Compute capability: 8.6
Result: 42
CUDA smoke test: PASS
```

This test is independent of PyMOL.

## Building PyMOL

### CPU-Only Build

From the root of this repository:

```bash
bash build_pymol_cpu.sh
```

The script activates the Python virtual environment, enters the PyMOL source directory, and executes:

```bash
python -m pip install -v . \
    -C vmd-plugins=no
```

CUDA support is disabled by default.

The build log is saved to:

```text
~/pymol-open-source-cuda/build_cpu.log
```

### CUDA Build for RTX A6000

From the root of this repository:

```bash
bash build_pymol_a6000.sh
```

The script executes:

```bash
python -m pip install -v . \
    -C vmd-plugins=no \
    -C use-cuda=yes \
    -C cuda-architectures=86-real
```

The build log is saved to:

```text
~/pymol-open-source-cuda/build_cuda.log
```

The `86-real` architecture setting generates native GPU machine code for the RTX A6000 (`sm_86`) without relying on PTX JIT compilation.

### CUDA Build for GB200 (Planned)

The planned build command for Flow-II Type II is:

```bash
python -m pip install -v . \
    -C vmd-plugins=no \
    -C use-cuda=yes \
    -C cuda-architectures=100-real
```

Run this command from the PyMOL source directory with the appropriate Python and CUDA environments configured.

This configuration has not yet been validated on Flow-II.

### Build Options

| Option | Description |
|---|---|
| `use-cuda=yes` | Enable CUDA support |
| `use-cuda=no` | Explicitly disable CUDA support |
| `cuda-architectures=86-real` | Native code for RTX A6000 |
| `cuda-architectures=100-real` | Native code for GB200 |
| `vmd-plugins=no` | Disable VMD molfile plugins |

CUDA support is enabled only for the `pymol._cmd` extension. The `chempy.champ._champ` extension remains CPU-only.

The CPU and CUDA build scripts install PyMOL into the same virtual environment. Running either script replaces the previously installed build.

## Running Tests

Run the following tests from the root of the `flow-II_camp_misc` repository.

Activate the Python environment first:

```bash
source ~/pymol-open-source-cuda/venv/bin/activate
```

### PyMOL CUDA Integration Test

```bash
python cuda_test.py
```

The test calls the CUDA backend through the PyMOL Python extension:

```python
from pymol import _cmd

result = _cmd.cuda_test()

print("CUDA result:", result)

assert result == 42

print("PyMOL CUDA smoke test: PASS")
```

Expected output:

```text
CUDA result: 42
PyMOL CUDA smoke test: PASS
```

The test fails if the returned value is not 42 or if the CUDA backend raises an exception.

### PyMOL Command Interface Test

The CUDA smoke test is also registered as a standard PyMOL command.

```bash
pymol -cq -d "cuda_test; quit"
```

Expected output:

```text
PyMOL>cuda_test; quit
CUDA result: 42
```

### GPU Unavailability Test

Run the CUDA test while hiding the GPU:

```bash
CUDA_VISIBLE_DEVICES="" python cuda_test.py
```

Expected exception:

```text
RuntimeError: cudaMalloc: no CUDA-capable device is detected
```

The script is expected to terminate with a nonzero exit status in this case.

CUDA errors are propagated as Python exceptions instead of directly terminating the application from within the CUDA backend.

### CPU-Only Build Test

After installing the CPU-only build, execute:

```bash
python cuda_test.py
```

Expected exception:

```text
NotImplementedError: PyMOL was built without CUDA support
```

Verify that the installed PyMOL extension has no dynamic CUDA Runtime dependency:

```bash
SO=$(python -c 'from pymol import _cmd; print(_cmd.__file__)')

ldd "$SO" | grep libcudart
```

No output is expected for a CPU-only build.

### CPU Ray Tracing Regression Test

```bash
python test_image.py
```

The script:

1. Creates an independent PyMOL instance using `pymol2`.
2. Generates an alanine fragment.
3. Displays the molecule using the sphere representation.
4. Orients the molecular structure.
5. Executes the CPU ray tracer at 512 × 512 pixels.
6. Reports the ray tracing execution time.
7. Saves the rendered image to `/tmp/pymol_cuda_build_cpu_ray.png`.
8. Loads the reference image `pymol_cpu_test.png`.
9. Compares the two images using NumPy.

Verified output:

```text
CPU ray: 0.016 sec
CPU ray regression test: PASS
Pixel exact match: True
```

The reference image was generated using the original CPU-only PyMOL build before CUDA integration.

The current test performs exact pixel comparison using:

```python
np.array_equal(a, b)
```

**Current limitations:**

- The script must be executed from a directory containing `pymol_cpu_test.png`.
- The output image is written to a fixed path under `/tmp`.
- Pixel comparison results are printed but are not currently enforced using an assertion.
- The `CPU ray regression test: PASS` message indicates successful completion of rendering and image saving, not necessarily pixel equality.
- The reported execution time is a single measurement, not a statistically robust benchmark.

Exact pixel equality has been verified on the local development machine. Cross-platform and future GPU comparisons may require tolerance-based image metrics.

## Current CUDA Integration

The initial CUDA integration modifies seven files in the PyMOL source repository:

```text
setup.py
CMakeLists.txt
layer1/CudaTest.h
layer1/CudaTest.cu
layer4/Cmd.cpp
modules/pymol/cmd.py
modules/pymol/keywords.py
```

The execution path is:

```text
PyMOL command parser
        |
        v
Python command wrapper
        |
        v
Python C API binding
        |
        v
CUDA host interface
        |
        v
CUDA kernel execution
        |
        v
Result returned to Python
```

The existing CPU ray tracer remains unchanged.

## Validation Status

### Milestone 0: Optional CUDA Integration

| Test | Status |
|---|---|
| Standalone CUDA compilation | PASS |
| Standalone CUDA kernel execution | PASS |
| CPU-only PyMOL build | PASS |
| CUDA-enabled PyMOL build | PASS |
| Python extension loading | PASS |
| CUDA Runtime linking | PASS |
| CUDA execution through Python API | PASS |
| CUDA execution through PyMOL command | PASS |
| GPU unavailability handling | PASS |
| CPU ray tracing in CUDA-enabled build | PASS |
| Exact pixel comparison against CPU reference | PASS |
| Switching back to CPU-only build | PASS |
| CPU-only CUDA exception handling | PASS |
| Removal of dynamic CUDA Runtime dependency | PASS |
| CPU ray tracing after switching back | PASS |
| Switching back to CUDA-enabled build | PASS |
| GB200 build and execution | Pending |
| CUDA ray tracer implementation | Pending |

All completed tests were performed on the local RTX A6000 development machine.

The following build transition was successfully verified:

```text
CPU-only build
    -> CUDA-enabled build
    -> CPU-only build
    -> CUDA-enabled build
```

The tested CPU ray tracing output remained pixel-identical to the original reference image.

## Development Roadmap

### Phase 0: CUDA Integration

Completed on RTX A6000.

- Optional CUDA build support.
- CUDA kernel compilation and linking.
- Python and PyMOL command interfaces.
- CUDA error handling.
- CPU rendering regression testing.

### Phase 1: Benchmark and Test Preparation

- Establish CPU ray tracing performance baselines.
- Prepare representative molecular structures.
- Generate reference images for different representations.
- Implement quantitative image comparison tools.
- Prepare development instructions for AI coding agents.

### Phase 2: CUDA Ray Tracer Implementation

- Analyze the existing CPU ray tracing implementation.
- Design GPU-compatible scene data structures.
- Port primitive intersection routines.
- Port spatial traversal and candidate selection.
- Port shading, shadowing, transparency, and compositing.
- Integrate the CUDA backend with the existing ray command.
- Validate rendering results against the CPU reference.

### Phase 3: Performance Optimization

- Profile CUDA kernels.
- Optimize GPU memory access patterns.
- Reduce unnecessary data transfers.
- Optimize thread organization and workload distribution.
- Investigate GPU-resident scene data.
- Benchmark rendering performance on RTX A6000 and GB200.

### Future Work

An independent OptiX-based rendering backend may be investigated after the initial CUDA implementation is established.

OptiX integration, physically based rendering, and major rendering algorithm redesigns are outside the scope of the initial CUDA port.

## Development Principles

- Keep CUDA support optional.
- Preserve CPU-only build compatibility.
- Treat the CPU implementation as the correctness reference.
- Prefer small, independently testable changes.
- Preserve rendering semantics.
- Avoid approximate algorithms and fast-math optimizations until correctness is established.
- Propagate CUDA errors without directly terminating PyMOL.
- Separate correctness testing from performance optimization.
- Document assumptions, limitations, and experimental results.
- Keep machine-specific configurations separate from the core PyMOL source code.

The initial CUDA integration is already complete. AI-assisted development should build upon this foundation rather than reimplementing the build infrastructure.

**Correctness first, performance second.**