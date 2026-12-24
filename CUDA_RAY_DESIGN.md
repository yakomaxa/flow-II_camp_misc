# PyMOL CUDA Ray Tracer

## 1. Project Overview

The objective is to implement a CUDA-accelerated version of the existing PyMOL built-in CPU ray tracer.

The initial implementation should reproduce the existing rendering algorithm as faithfully as possible, rather than introducing a new rendering algorithm or replacing the renderer with an external library.

The intended user-facing interface is:

```python
ray 4000, 3000
ray 4000, 3000, gpu=1
```

The first command should retain the existing CPU implementation. The second should explicitly request CUDA acceleration.

The exact command interface may be adjusted after inspecting the existing Python and C++ command infrastructure.

### Primary objectives

- Accelerate the existing PyMOL ray tracer using CUDA.
- Preserve existing rendering behavior and visual appearance.
- Enable rendering of very large molecular structures.
- Enable rendering at very high image resolutions.
- Preserve the existing CPU implementation as a reference.
- Establish an automated development and regression testing workflow suitable for agentic software development.

### Secondary objectives

- Establish a foundation for a future OptiX backend.
- Enable future GPU-resident scene data.
- Enable future batch rendering of multiple scenes and camera configurations.
- Avoid architectural decisions that unnecessarily restrict future optimization.

### Non-objectives for the initial implementation

- Physically based rendering (PBR).
- Path tracing.
- OptiX integration.
- Replacement of the existing spatial acceleration algorithm.
- Multi-GPU rendering.
- Extensive refactoring of the existing CPU renderer.
- Premature optimization.

---

## 2. Development Philosophy

**Faithful port first. Optimization second. Architectural expansion third.**

The existing CPU renderer is the reference implementation and should serve as the correctness oracle.

Do not assume that a theoretically superior rendering algorithm will reproduce the existing PyMOL appearance.

Preserve the existing:

- Geometric primitives.
- Intersection algorithms.
- Clipping behavior.
- Lighting and shading calculations.
- Shadow semantics.
- Transparency and compositing behavior.
- Color interpolation.
- Numerical thresholds and special cases.
- Rendering settings.

Changes to the existing CPU implementation should be minimized.

The CUDA implementation should be independently selectable and should not change the behavior of ordinary CPU rendering.

---

## 3. Target Platforms

### Local development environment

An existing Linux workstation or server with an NVIDIA GPU will be used for initial development and testing.

The local GPU architecture, CUDA Toolkit version, driver version, and host compiler version must be determined before implementation.

### Primary target environment

Nagoya University supercomputer Flow Type II (不老・弐 Type II):

- NVIDIA GB200.
- NVIDIA Blackwell GPU architecture.
- Grace ARM64 host CPU.
- CUDA compute capability 10.0 (`sm_100`).

The source code must be portable between the local development machine and the GB200 environment.

Do not assume that the local machine and the target machine use the same CPU architecture, GPU architecture, compiler, or CUDA Toolkit version.

Build from source on each target platform.

The CUDA Toolkit and environment module configuration on the supercomputer must be verified separately.

---

## 4. Existing Source Code

The following source files have been identified as the primary starting points.

| File | Responsibility |
|---|---|
| `Ray.cpp` | Ray rendering orchestration, coordinate transformations, pixel rendering, shading and image processing |
| `Ray.h` | Renderer state and public interfaces |
| `Basis.cpp` | Primitive intersection, spatial traversal and geometric calculations |
| `Basis.h` | Primitive, basis, ray and intersection data structures |
| `Map.cpp` | Spatial hash construction, neighbor lists and cache operations |
| `Map.h` | Spatial hash data structures and interfaces |

Additional dependencies to investigate include:

- `Vector.h` and associated implementations.
- `SceneRay.cpp`.
- `Setting.h` and the rendering settings infrastructure.
- `Character.h` and character rendering.
- Python command bindings.
- Build system and existing test infrastructure.

The current source revision must be recorded before implementation.

---

## 5. Existing Rendering Architecture

The following functions are important entry points for further investigation:

```cpp
RayRender()
RayExpandPrimitives()
RayTransformFirst()
RayComputeBox()
RayHashThread()
RayTraceThread()
RayAntiThread()
```

The main intersection interfaces are:

```cpp
int BasisHitPerspective(BasisCallRec* BC);
int BasisHitOrthoscopic(BasisCallRec* BC);
int BasisHitShadow(BasisCallRec* BC);
```

The spatial acceleration structure is constructed through:

```cpp
BasisMakeMap()
```

The working model of the existing rendering pipeline is:

```text
PyMOL molecular representations
            |
            v
     CPrimitive array
            |
            v
    RayExpandPrimitives
            |
            v
  Coordinate transformations
            |
            v
    Basis / Map construction
            |
            v
      RayTraceThread
            |
            +-- Primary ray generation
            |
            +-- BasisHitPerspective
            |   or BasisHitOrthoscopic
            |
            +-- Surface normal calculation
            |
            +-- Lighting and shading
            |
            +-- BasisHitShadow
            |
            +-- Transparency / compositing
            |
            v
       Image buffers
            |
            v
     Image postprocessing
```

This is a conceptual pipeline. The agent must verify the actual call graph, execution order, and data dependencies against the checked-out source.

---

## 6. Important Existing Data Structures

### 6.1 CRay

`CRay` represents the overall renderer state.

Important members include:

- `PyMOLGlobals* G`
- `CPrimitive* Primitive`
- `int NPrimitive`
- `CBasis* Basis`
- `int NBasis`
- `std::vector<int> Vert2Prim`
- Model-view and projection matrices.
- Camera position and field of view.
- Image dimensions.
- Rendering volume.
- Random number table.
- Wobble parameters.
- Background image data.

`CRay` is not directly transferable to the GPU.

It contains host pointers, STL containers, global PyMOL state, and shared ownership objects.

A GPU-compatible representation containing only the required rendering data should be constructed explicitly.

### 6.2 CPrimitive

`CPrimitive` is particularly promising for the initial CUDA implementation.

It contains fixed-size arrays and scalar fields representing:

- Vertex coordinates.
- Surface normals.
- Colors.
- Interior colors.
- Transparency.
- Radii and lengths.
- Primitive type.
- Cylinder cap types.
- Lighting and texture-related flags.
- Character identifiers.

The existing primitive types are:

| Primitive | Identifier |
|---|---|
| Sphere | `cPrimSphere` |
| Cylinder | `cPrimCylinder` |
| Triangle | `cPrimTriangle` |
| Sausage | `cPrimSausage` |
| Character | `cPrimCharacter` |
| Ellipsoid | `cPrimEllipsoid` |
| Cone | `cPrimCone` |

The existing structure contains no pointer members.

Initially, consider retaining the existing array-of-structures (AoS) representation and transferring the primitive array directly.

Verify structure layout, alignment, trivial copyability, and host/device ABI compatibility.

Do not rely on historical comments describing the size of the structure. Measure `sizeof(CPrimitive)` in the actual build.

SoA conversion should be considered only when profiling demonstrates a benefit.

### 6.3 CBasis

`CBasis` contains expanded and precomputed geometric information:

- `Vertex`
- `Normal`
- `Precomp`
- `Radius`
- `Radius2`
- `Vert2Normal`
- `NVertex`
- `NNormal`
- `MaxRadius`
- `MinVoxel`
- Light direction and color.
- Transformation matrix.
- `MapType* Map`

The existing source describes multiple coordinate bases:

- Basis 0: untransformed vertices.
- Basis 1: transformed vertices.
- Basis 2: transformed vertices for shadow calculations.

Additional light-related bases may exist and must be investigated.

A GPU-compatible `DeviceBasis` or equivalent view should contain device pointers to the required arrays and copies of the required scalar parameters.

The initial CUDA implementation should preserve the existing coordinate transformations and basis construction.

### 6.4 RayInfo

`RayInfo` contains per-ray working state:

- Ray origin and direction.
- Intersection distance.
- Intersection point.
- Surface normal.
- Primitive pointer.
- Triangle interpolation coordinates.
- Auxiliary sphere position.
- Reflection vector.
- Transparency.
- Additional intermediate values.

This is a useful starting point for GPU-local ray state.

The `CPrimitive*` member must either refer to valid device memory or be replaced with a primitive index.

Primitive indices are preferable for future backend independence.

### 6.5 BasisCallRec

`BasisCallRec` represents the input, output, and working state of the existing intersection routines.

Important members include:

- Basis and ray references.
- Primitive exclusion indices.
- Vertex-to-primitive mapping.
- Front and back clipping distances.
- Shadow-related parameters.
- Transparency-related parameters.
- Interior detection.
- Numerical tolerances.
- `MapCacheType`.
- Intersection result state.

This structure provides a useful starting point for identifying the interface between rendering logic and spatial traversal.

It should not be copied directly to the GPU because it contains host pointers and dynamically allocated cache state.

---

## 7. Existing Spatial Acceleration Structure

The existing renderer uses a spatial hash based on a three-dimensional regular grid rather than a BVH.

`MapType` contains:

```cpp
float Div;
float recipDiv;

Vector3i Dim;
int D1D2;
Vector3i iMin, iMax;

std::vector<int> Head;
std::vector<int> Link;
std::vector<int> EHead;
std::vector<int> EList;
std::vector<int> EMask;
```

The spatial hash uses integer-indexed arrays.

The express tables (`EHead` and `EList`) contain precomputed candidate lists for spatial cells.

Relevant functions include:

```cpp
MapSetupExpress()
MapSetupExpressXY()
MapSetupExpressXYVert()
MapSetupExpressPerp()
MapInsideXY()
MapLocus()
```

The existing implementation includes optimizations for ray tracing, including XY masks and restricted candidate expansion.

### Initial CUDA strategy

Construct the existing spatial acceleration structures on the CPU.

Transfer the required arrays and metadata to the GPU without changing their semantics.

A conceptual device representation is:

```cpp
struct DeviceMap {
    float recipDiv;

    int dim[3];
    int iMin[3];
    int iMax[3];
    int D1D2;

    float min[3];

    const int* eHead;
    const int* eList;
    const int* eMask;
};
```

This structure is illustrative, not a finalized implementation.

Determine the exact required fields by inspecting all three `BasisHit` implementations.

Preserve:

- Candidate ordering.
- Sentinel values.
- Signed offsets.
- Boundary behavior.
- Primitive exclusion rules.
- Early termination conditions.

Do not replace the spatial hash with a BVH during the initial port.

---

## 8. Major Technical Risk: MapCacheType

The existing implementation uses:

```cpp
struct MapCacheType {
    std::vector<int> Cache;
    std::vector<int> CacheLink;
    int CacheStart = -1;
};
```

Both arrays are allocated according to `map.NVert`.

The cache records previously visited indices and allows efficient resetting of touched entries.

This is reasonable for a small number of CPU worker threads, but it cannot be naively replicated for every CUDA thread.

For a map containing one million vertices:

```text
Cache:      4 MB
CacheLink:  4 MB
Total:      8 MB per cache
```

Allocating this amount of memory per GPU thread is infeasible.

### Required investigation

Before porting the intersection routines, determine:

1. Exactly what the cache prevents.
2. Whether it affects correctness or only performance.
3. Whether repeated primitive evaluation changes intersection results.
4. Whether repeated evaluation changes shadow or transparency calculations.
5. Whether cache behavior influences tie-breaking or traversal termination.
6. How often the cache is reset and which state survives between calls.

### Candidate solutions

- Disable caching if proven semantically safe.
- Use a small thread-local exact cache.
- Use a bounded cache with a correctness-preserving overflow mechanism.
- Use a different duplicate-elimination strategy.
- Restructure candidate lists if necessary.

Do not introduce approximate duplicate detection that can silently discard valid intersections.

This is one of the highest-priority technical investigations.

---

## 9. Proposed CUDA Execution Model

The initial execution model should be straightforward:

**One CUDA thread per output pixel or supersampling pixel.**

Each CUDA thread should independently execute the existing rendering logic as closely as possible.

```cpp
__global__ void render_kernel(
    DeviceScene scene,
    RenderParams params,
    uint32_t* image)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= params.width || y >= params.height)
        return;

    size_t pixel =
        static_cast<size_t>(y) * params.width + x;

    image[pixel] = trace_pixel(scene, params, x, y);
}
```

This is conceptual pseudocode.

The actual implementation may require additional output buffers for depth, edging, transparency, or other existing rendering features.

### CPU responsibilities in the initial implementation

- Molecular representation generation.
- Primitive generation.
- Primitive expansion.
- Coordinate transformations.
- Spatial hash construction.
- Rendering settings extraction.
- GPU memory allocation and transfer.
- CUDA kernel launch.
- Result retrieval.
- Existing image postprocessing where practical.

### GPU responsibilities

- Primary ray generation.
- Spatial traversal.
- Primitive intersection.
- Surface normal calculation.
- Lighting and shading.
- Shadow queries.
- Transparency and compositing.
- Pixel output.

Avoid transferring intermediate per-ray data between the CPU and GPU.

The entire per-pixel rendering operation should execute on the GPU whenever possible.

---

## 10. GPU Data Management

Separate data ownership from device-side data access.

Conceptual components:

```text
Host scene extraction
        |
        v
GPU memory owner
        |
        v
DeviceScene / DeviceBasis / DeviceMap
        |
        v
CUDA rendering kernel
```

Host-side objects should manage CUDA allocations using RAII where practical.

Device-side structures should contain only:

- Scalar values.
- Fixed-size arrays.
- Valid device pointers.
- Explicit array lengths.
- GPU-compatible data types.

Do not access the following directly from device code:

- `PyMOLGlobals`.
- Host-side settings APIs.
- Host pointers.
- `std::vector` storage metadata.
- `std::shared_ptr`.
- Python APIs.
- Host logging infrastructure.

Extract all required rendering settings before launching the CUDA kernel.

Use immutable scene data wherever possible.

Keep mutable per-ray state separate from shared scene data.

---

## 11. Future OptiX Compatibility

OptiX integration is explicitly outside the scope of the initial CUDA implementation.

However, the architecture should avoid unnecessary coupling between:

1. Scene geometry.
2. Acceleration structures.
3. Ray traversal.
4. Primitive intersection.
5. Shading.
6. Image generation.

The existing `BasisHit*` interfaces suggest a natural boundary for investigating this separation.

### Conceptual architecture

```text
         PyMOL Scene
              |
              v
      Primitive / Scene Data
              |
       +------+------+
       |             |
       v             v
  CUDA backend   OptiX backend
       |             |
  Spatial hash      BVH
       |             |
  CUDA traversal  OptiX traversal
       |             |
       +------+------+
              |
    Compatible hit information
              |
       Shared shading logic
              |
         Image output
```

The actual OptiX execution model will differ from ordinary CUDA kernels.

Do not assume that CUDA traversal functions can simply be replaced by an ordinary function call to OptiX.

### Potentially reusable components

- Scene extraction.
- Primitive representation.
- Rendering parameters.
- Camera calculations.
- Vector mathematics.
- Analytic intersection calculations.
- Surface normal calculations.
- Shading calculations.
- Image output.
- Regression tests.

### Components likely to be replaced

- Spatial hash construction.
- Spatial hash traversal.
- Map cache management.
- Backend-specific ray dispatch.

Preserve analytic primitives where practical.

Do not unnecessarily tessellate spheres, cylinders, cones, or ellipsoids into triangle meshes.

Future OptiX implementations may use built-in primitive support or custom intersection programs as appropriate.

The exact compatibility of OptiX with the GB200 environment has not yet been verified.

### Design rule

Do not implement hypothetical OptiX abstractions at the expense of the initial CUDA port.

Future compatibility is a design constraint, not an immediate implementation requirement.

---

## 12. Future GPU-Resident Scenes and Batch Rendering

A longer-term objective is to avoid repeatedly transferring complete scene data for small rendering changes.

Potentially independent categories of data include:

- Geometry.
- Materials and colors.
- Camera.
- Lighting.
- Rendering settings.
- Output buffers.
- Acceleration structures.

A future implementation could retain geometry and acceleration structures in GPU memory and update only the changed parameters.

For example:

```python
scene view1, store
scene view2, store
scene view3, store

ray_batch scenes=view1 view2 view3, gpu=1
```

This is a hypothetical future interface.

The existing renderer uses transformed coordinate bases, including light-related coordinate systems.

Consequently, changing the camera or lighting may currently require rebuilding transformed geometry or spatial acceleration structures.

Do not assume that camera changes can be handled by updating a matrix alone.

A future world-space geometry representation may be useful, especially for OptiX, but should not be introduced prematurely.

---

## 13. Build System Integration

CUDA support should be optional.

Required properties:

- CPU-only builds must remain supported.
- CPU-only builds must not require the CUDA Toolkit.
- CUDA architecture must be configurable.
- CUDA source files should be compiled using `nvcc`.
- Existing C++ source files should continue using the existing host compiler.
- CUDA runtime linkage must be handled correctly.
- CUDA failures must be reported clearly.
- An explicit GPU request must not silently fall back to CPU rendering.

The exact integration mechanism must follow the build system used by the selected PyMOL revision.

### Preliminary file organization

```text
layer1/
├── Ray.cpp
├── Ray.h
├── Basis.cpp
├── Basis.h
└── raygpu/
    ├── SceneData.h
    ├── RenderParams.h
    ├── RayTypes.h
    ├── RayMath.cuh
    ├── Intersection.cuh
    ├── Shading.cuh
    └── cuda/
        ├── RayCUDA.h
        ├── RayCUDA.cu
        └── Traversal.cuh
```

This is a proposed organization.

Adapt it to the existing source tree and coding conventions.

Do not create empty abstractions or speculative files solely to match this layout.

---

## 14. Numerical Correctness

The CPU implementation is the reference.

Initially:

- Preserve existing floating-point types.
- Preserve existing operation ordering where practical.
- Preserve numerical constants and tolerances.
- Do not enable `--use_fast_math`.
- Investigate differences caused by fused multiply-add.
- Preserve clipping and intersection boundary behavior.
- Preserve primitive ordering and tie-breaking where observable.
- Investigate random number generation and reproducibility.

Bitwise-identical images are desirable but may not always be achievable across CPU and GPU architectures.

Do not assume that every numerical difference is acceptable.

Any tolerance used by regression tests must be documented and justified.

---

## 15. Automated Regression Testing

The project is particularly suitable for agentic development because the existing CPU implementation provides a reference output.

The development loop should be:

```text
Modify implementation
        |
        v
       Build
        |
        v
 Render CPU reference
        |
        v
   Render CUDA image
        |
        v
   Compare results
        |
        v
 Diagnose differences
        |
        +----> Modify implementation
```

All tests should run without GUI interaction.

Test data should be stored locally and should not require network access.

### Suggested test cases

| Category | Cases |
|---|---|
| Basic geometry | Single sphere, multiple spheres |
| Cylinder geometry | Flat, round and open caps |
| Other primitives | Sausages, cones, ellipsoids |
| Triangles | Interpolated colors and normals |
| Molecular representations | Spheres, sticks, cartoon, surface |
| Projection | Orthographic and perspective |
| Lighting | Single and multiple lights |
| Shadows | Enabled, disabled, transparent shadows |
| Transparency | Single and overlapping transparent objects |
| Clipping | Front and back clipping planes |
| Interior rendering | Clipped primitive interiors |
| Background | Solid, gradient, transparent, image |
| Special effects | Wobble, textures, ray rendering modes |
| Text | Character and label rendering |
| Antialiasing | Multiple supported levels |

Start with small synthetic scenes before testing realistic molecular structures.

### Image comparison metrics

- Exact pixel equality.
- Number and fraction of differing pixels.
- Maximum absolute channel error.
- Mean absolute error.
- RMSE.
- SSIM.
- Alpha channel differences.
- Difference images.

Where possible, compare intermediate values such as primitive IDs, intersection distances, normals, shadow results, and depth buffers.

Intermediate comparisons will help distinguish traversal errors from shading errors.

### Agent restrictions

The agent must not:

- Modify the CPU reference to match incorrect GPU output.
- Relax test tolerances simply to make tests pass.
- Silently disable unsupported rendering features.
- Silently fall back to CPU rendering.
- Remove failing tests without justification.
- Claim correctness based only on visual inspection.

---

## 16. Performance Evaluation

Performance must be measured against the existing multithreaded CPU renderer.

Use both synthetic scenes and realistic molecular structures.

### Suggested benchmark dimensions

| Parameter | Values |
|---|---|
| Image resolution | 1920×1080, 4K, 8K, 16384×16384 |
| Molecular size | Small proteins through large molecular assemblies |
| Atom count | Approximately 1K to 10M, where feasible |
| Primitive count | Record actual generated primitive count |
| Representations | Spheres, sticks, cartoon, surface |
| Projection | Orthographic and perspective |
| Shadows | Enabled and disabled |
| Transparency | Opaque and transparent scenes |

### Timing breakdown

Measure separately:

1. Primitive generation.
2. Primitive expansion and transformations.
3. Spatial hash construction.
4. GPU allocation.
5. Host-to-device transfer.
6. CUDA kernel execution.
7. Device-to-host transfer.
8. Image postprocessing.
9. Total end-to-end rendering time.

Report CPU thread count, GPU model, CUDA version, compiler options, and peak memory consumption.

Use CUDA events for GPU timing and a suitable host timer for end-to-end timing.

Do not report kernel-only speedup as total application speedup.

### Large-scale rendering considerations

A 16384×16384 RGBA8 image requires 1 GiB for the color buffer alone.

Depth buffers, supersampling, intermediate buffers, and geometry can substantially increase memory requirements.

Investigate:

- Integer overflow in image dimensions and buffer size calculations.
- GPU allocation limits.
- Host memory consumption.
- Spatial hash memory consumption.
- Primitive count limits.
- Supersampling memory requirements.
- Potential tiled rendering for very large images.

GPU acceleration alone does not eliminate existing CPU-side memory or indexing limitations.

---

## 17. Development Environment Preparation

Before the GPU mini-camp, establish a minimal working CUDA development environment.

### Environment inspection

```bash
nvidia-smi
nvcc --version
gcc --version
g++ --version
cmake --version
python3 --version

nvidia-smi \
  --query-gpu=name,compute_cap,memory.total,driver_version \
  --format=csv
```

### Development tools

Verify availability of:

```bash
compute-sanitizer --version
nsys --version
ncu --version
```

### Required smoke tests

- Compile a standalone CUDA program.
- Allocate GPU memory.
- Transfer data to the GPU.
- Execute a simple CUDA kernel.
- Retrieve and validate results.
- Run Compute Sanitizer.
- Verify profiling tools where permissions allow.
- Build the existing PyMOL CPU implementation.
- Integrate and call a dummy CUDA kernel from PyMOL.
- Verify headless rendering and PNG output.

### Suggested automation scripts

```text
scripts/
├── build-cpu.sh
├── build-cuda.sh
├── test-cpu.sh
├── test-cuda.sh
├── compare.sh
└── benchmark.sh
```

These scripts should provide reproducible commands for the coding agent.

Adapt their implementation to the actual build system.

Suggested Python testing dependencies:

```bash
pip install numpy pillow pytest scikit-image
```

No OptiX, cuBLAS, cuDNN, or MPI dependency is required for the initial CUDA renderer.

---

## 18. Implementation Roadmap

### Phase 0: Preparation and source analysis

- Pin the source revision.
- Establish reproducible CPU and CUDA builds.
- Analyze the actual rendering call graph.
- Identify all dependencies reachable from `RayTraceThread()`.
- Identify required rendering settings.
- Analyze `MapCacheType` semantics.
- Establish CPU reference tests.
- Measure baseline CPU performance.

### Phase 1: CUDA integration

- Introduce optional CUDA build support.
- Implement a minimal CUDA entry point.
- Call a dummy CUDA kernel from PyMOL.
- Implement GPU memory ownership and error handling.
- Establish the GPU-compatible scene representation.

### Phase 2: Minimal renderer

- Transfer sphere geometry.
- Transfer or construct the required spatial map.
- Implement orthographic primary ray generation.
- Implement sphere intersection.
- Implement basic opaque shading.
- Compare against CPU output.

### Phase 3: Faithful rendering

- Add perspective projection.
- Add cylinders and sausages.
- Add triangles.
- Add cones and ellipsoids.
- Add shadows.
- Add transparency.
- Add clipping and interior rendering.
- Add remaining rendering features.

### Phase 4: Performance and scale

- Benchmark end-to-end performance.
- Profile with Nsight Systems and Nsight Compute.
- Investigate memory access patterns.
- Investigate warp divergence.
- Optimize traversal and cache handling.
- Test large molecular assemblies.
- Test very high image resolutions.

### Phase 5: Future extensions

- GPU-resident geometry.
- Incremental scene updates.
- Batch rendering.
- Asynchronous transfers and CUDA streams.
- OptiX backend.
- Physically based rendering.
- Path tracing.
- Multi-GPU rendering.

---

## 19. GPU Mini-Camp Success Criteria

The GPU mini-camp is a three-day development opportunity, not a requirement to complete the entire roadmap.

### Minimum success

- PyMOL builds with optional CUDA support.
- PyMOL can execute a CUDA rendering kernel.
- A simple molecular scene can be rendered on the GPU.
- CPU and GPU outputs can be compared automatically.

### Target success

- Common molecular representations are supported.
- CPU and GPU images agree within justified numerical tolerances.
- CUDA rendering is faster than the existing CPU renderer for representative scenes.
- The implementation runs on the GB200 target system.

### Stretch goals

- Render very large molecular assemblies.
- Render 8K or 16K images.
- Demonstrate substantial end-to-end acceleration.
- Identify the dominant remaining performance bottlenecks.
- Establish a clear path toward an OptiX backend.

---

## 20. Instructions for the Coding Agent

Before implementing substantial changes:

1. Read the existing source code.
2. Verify the assumptions in this document.
3. Construct the actual rendering call graph.
4. Identify host-only dependencies.
5. Analyze the spatial map and cache semantics.
6. Propose a minimal implementation plan.
7. Establish reference tests.
8. Implement in small, independently testable steps.

Maintain a record of:

- Verified findings.
- Architectural decisions.
- Unresolved questions.
- Unsupported features.
- Numerical discrepancies.
- Performance measurements.
- Changes to the implementation plan.

Prefer evidence from the actual source code, tests, and profiling over speculative optimization.

Do not expand the project scope without explicit approval.

The primary goal remains:

**A faithful, correct, and fast CUDA implementation of the existing PyMOL ray tracer.**
