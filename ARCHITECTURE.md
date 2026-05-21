
# CUDA Wavefront Path Tracer — Architecture Overview

## 1. Project Summary

This document provides a comprehensive architectural overview of a **wavefront path tracer** with **ReSTIR DI (Reservoir-based Spatio-Temporal Importance Resampling)** and a **CNN denoiser**, targeting the **NVIDIA T1200 Laptop GPU** (Turing TU117, sm_75, 4 GB VRAM). The renderer is structured as a pipeline of isolated CUDA kernels — a *wavefront* design — that separates ray generation, intersection, shading, and denoising into distinct GPU dispatches. This avoids the register pressure and thread-divergence penalties of a monolithic megakernel, a pattern drawn from the Karpathy vault's software raytracer framework (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md`).

The system produces a 720p (1280×720) final image by accumulating multiple samples per pixel (spb), then denoising the result through a tiny 2-layer CNN that runs entirely in custom CUDA convolution kernels — no Tensor Cores, no cuDNN, no external dependencies.

## 2. Hardware Target & Constraints

### 2.1 NVIDIA T1200 (TU117, sm_75)

| Property | Value | Implication |
|---|---|---|
| Architecture | Turing (TU117) | No RT cores, no Tensor Cores |
| VRAM | 4 GB GDDR5 | Strict memory budget for all buffers |
| Compute Capability | 7.5 | Supports `__shfl_sync`, `__ballot_sync`, unified memory |
| Shared Memory | 64 KB per SM | Limits convolution tile sizes |
| No cp.async / TMA | — | Global→shared copies use standard LD/ST |
| FP8 / MMA | Not available | CNN uses FP32 multiply-add only |

The absence of hardware ray-tracing cores means **all BVH traversal and ray-triangle intersection is implemented in software** on CUDA SIMT cores. The absence of Tensor Cores means the CNN denoiser must use standard FP32 convolution kernels with shared memory caching. The 4 GB VRAM ceiling requires careful budgeting of every buffer.

### 2.2 Memory Budget (4 GB)

At 1280×720 resolution:

| Buffer | Format | Size |
|---|---|---|
| Accumulation buffer (RGB float) | 1280×720×12 B | ~11 MB |
| G-Buffer: Normal + Albedo (FP16) | 1280×720×24 B | ~22 MB |
| ReSTIR Reservoirs (2× ping-pong) | 1280×720×32 B×2 | ~56 MB |
| Ray Queue (SOA, max 2M rays) | ~80 MB | ~80 MB |
| Hit Queue | ~40 MB | ~40 MB |
| BVH Nodes + Triangles (Cornell Box) | ~5 MB | ~5 MB |
| CNN Weights (2 layers) | ~2 KB | negligible |
| Ping-pong denoiser buffers (16-ch) | 1280×720×64 B×2 | ~113 MB |
| Velocity buffer | 1280×720×8 B | ~7 MB |
| **Total estimated** | | **~334 MB** |

This leaves ample headroom for the OS, driver, and potential scene complexity increases.

## 3. Wavefront Pipeline Architecture

The wavefront design decomposes the ray tracing pipeline into **isolated kernel dispatches** connected by **device-side queues** in SOA (Structure-of-Arrays) layout. This approach maximizes memory coalescing and minimizes per-thread register usage.

### 3.1 Pipeline Diagram
flowchart TD
    A[CPU: Scene Load & BVH Build] --> B[GPU: RayGen Kernel]
    B --> C[GPU: Intersect Kernel]
    C --> D[GPU: ReSTIR Initial]
    D --> E[GPU: ReSTIR Spatial]
    E --> F[GPU: ReSTIR Temporal]
    F --> G[GPU: Shade Kernel]
    G --> H{Max Depth Reached?}
    H -- No --> C
    H -- Yes --> I[GPU: Accumulate]
    I --> J{All spp done?}
    J -- No --> B
    J -- Yes --> K[GPU: Tone Map]
    K --> L[GPU: Denoiser L1 Conv]
    L --> M[GPU: Denoiser L2 Conv + Skip]
    M --> N[CPU: Display / Save PNG]
### 3.2 Kernel Dispatch Loop (Per Frame)
sequenceDiagram
    participant CPU as Host (CPU)
    participant RG as RayGen
    participant IS as Intersect
    participant RI as ReSTIR Initial
    participant RS as ReSTIR Spatial
    participant RT as ReSTIR Temporal
    participant SH as Shade
    participant DN as Denoiser

    loop for each sample per pixel (spp)
        CPU->>RG: Dispatch k_raygen
        RG->>IS: Write ray queue
        CPU->>IS: Dispatch k_intersect
        IS->>RI: Write hit queue
        CPU->>RI: Dispatch k_restir_initial
        CPU->>RS: Dispatch k_restir_spatial
        CPU->>RT: Dispatch k_restir_temporal
        CPU->>SH: Dispatch k_shade
        SH->>IS: Extension rays → ray queue
        Note over SH,IS: Loop until max depth
        SH->>CPU: Radiance → accumulation buffer
    end
    CPU->>DN: Dispatch k_denoise_l1, k_denoise_l2
    DN->>CPU: Final denoised frame
## 4. Kernel-by-Kernel Breakdown

### 4.1 RayGen (`raygen.cu`)

The RayGen kernel generates primary rays from the camera. Each thread handles one pixel. The camera model uses a **LookAt view matrix** constructed from eye position, target, and up vectors (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to construct a LookAt view matrix from eye target and up vectors.md`). Affine transforms compose into a single matrix that the GPU multiplies once per vertex (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/40_Concepts/Affine transforms compose into a single matrix that the GPU multiplies once per vertex.md`).

Each thread:
1. Computes normalized device coordinates (NDC) from pixel index.
2. Applies inverse projection and inverse view transforms to get a world-space ray.
3. Writes the ray origin, direction, pixel index, and initial throughput (1,1,1) into the SOA ray queue.
4. Uses a PCG32 RNG seeded per-pixel (frame_number × width × height + pixelIndex) to apply sub-pixel jitter for anti-aliasing.

### 4.2 Intersect (`intersect.cu`)

This kernel performs **software BVH traversal** and **ray-triangle intersection**. Each thread processes one ray from the ray queue.

**BVH Traversal (Stackless):**
To avoid the thread-divergence penalty of recursive or deep-stack traversal on the T1200 (which has no hardware RT cores), we implement a **stackless ordered traversal** using a fixed-size traversal stack (max depth 32 for a well-balanced BVH) or a parent-pointer-based approach. The BVH node structure is:
struct BVHNode {
    float3 aabbMin;          // AABB minimum corner
    int leftChildOrTriOffset; // Left child index (internal) or triangle offset (leaf)
    float3 aabbMax;          // AABB maximum corner
    int triCount;            // 0 = internal node, >0 = leaf with triCount triangles
};
**Ray-AABB Test:** Uses the slab method — compute t_enter and t_exit for each axis, take the max of enters and min of exits.

**Ray-Triangle Test:** Uses the Möller–Trumbore algorithm, which computes the barycentric coordinates and t-parameter of the intersection. The triangle face normal is computed from three vertices (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a triangle face normal from its three vertices.md`). For non-triangle polygons, the polygon normal is computed from three vertices (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a polygon normal from three vertices.md`). For sphere primitives, the algebraic ray-sphere solver is used (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute ray sphere intersection.md`).

The closest hit result (t, normal, material ID, UV) is written to the hit queue.

### 4.3 ReSTIR Initial (`restir_initial.cu`)

For each hit point, this kernel:
1. Samples `M` candidate light sources uniformly (or with a light-stratified scheme).
2. Evaluates the **target function** `f(y)` = BRDF × light radiance × geometry term / PDF(y).
3. Builds an initial **Reservoir** using the RIS (Reservoir Sampling) algorithm.

The reservoir structure:
struct Reservoir {
    int lightIndex;   // Selected light sample index
    float weightSum;  // Sum of weights for all candidates seen
    float W;          // Unbiased contribution weight = weightSum / (M × p_hat)
    int M;            // Number of candidates seen
};
The PDF `p_hat` is evaluated at the selected sample. The weight for each candidate is `f(y) / PDF(y)`.

### 4.4 ReSTIR Spatial (`restir_spatial.cu`)

This kernel improves light sampling by **sharing reservoirs with neighboring pixels**. For each pixel:
1. Reads the current pixel's reservoir.
2. Samples `k` random neighbors within a spatial radius (e.g., 30 pixels).
3. For each neighbor, computes a **visibility correction** (is the neighbor's selected light visible from this pixel's hit point?).
4. Combines the neighbor's reservoir into the current pixel using the MIS (Multiple Importance Sampling) weight.

The spatial radius and neighbor count are tuned to balance noise reduction against over-blurring. The G-buffer (normals, albedo) is used to reject neighbors with dissimilar surface properties.

### 4.5 ReSTIR Temporal (`restir_temporal.cu`)

This kernel reuses information from the **previous frame**:
1. Reprojects each pixel's hit point to the previous frame using the **velocity buffer** (motion vectors).
2. Reads the previous frame's reservoir at the reprojected location.
3. Combines the temporal reservoir with the current reservoir, clamping `M` to a maximum (e.g., 20) to prevent stale data from dominating.

Temporal reprojection handles camera motion and object motion. Disocclusion detection prevents ghosting by checking depth and normal consistency.

### 4.6 Shade (`shade.cu`)

The Shade kernel evaluates the **Disney BRDF** for each hit:
1. Retrieves the selected light from the final ReSTIR reservoir.
2. Evaluates the full Disney diffuse + specular BRDF.
3. Computes direct lighting contribution.
4. Generates an **extension ray** (bounce ray) by sampling the BRDF.
5. Writes the extension ray to the output ray queue for the next bounce iteration.
6. Accumulates the radiance contribution to the accumulation buffer.

The Disney BRDF must be **energy-conserving** (integrates to ≤ 1.0) to ensure physical correctness. The BRDF evaluation uses many intermediate variables, so we apply `__launch_bounds__` or `-maxrregcount` to prevent register spilling on the T1200.

### 4.7 Denoiser (`denoiser.cu`)

The denoiser runs **once per frame** after all spp are accumulated. It implements a 2-layer CNN:

**Input:** 9 channels — Noisy RGB (3) + World Normal (3) + Albedo (3), all at 1280×720.

**Layer 1:** Conv2D(9→16, 3×3, stride 1, padding 1) → ReLU
- Each thread block processes a 16×16 tile.
- Input patches (including 1-pixel halo) are loaded into shared memory.
- 16 output channels are computed per pixel.

**Layer 2:** Conv2D(16→3, 3×3, stride 1, padding 1) → Sigmoid
- Same tiling strategy.
- Output is the denoised RGB.

**Skip Connection:** The raw noisy RGB is added back via a learned blend weight to preserve high-frequency detail.

The ping-pong pattern (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md`, `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/patterns/Ping-pong between two textures to chain GPU image-processing passes.md`) is used between the two convolution layers: the intermediate 16-channel buffer is written by Layer 1 and read by Layer 2.

## 5. Data Layout & Memory Strategy

### 5.1 SOA Ray Queues

The ray queue uses Structure-of-Arrays layout for coalesced global memory access:
struct RayQueue {
    float3* origin;      // Aligned array of ray origins
    float3* direction;   // Aligned array of ray directions
    int* pixelIndex;     // Which pixel this ray belongs to
    float3* throughput;  // Path throughput (multiplicative)
    int activeCount;     // Atomic counter for queue size
};
When the Shade kernel writes extension rays, it atomically increments `activeCount`. The Intersect kernel reads `activeCount` to determine how many rays to process.

### 5.2 BVH Memory Layout

The BVH is built on the CPU using SAH (Surface Area Heuristic) and uploaded to GPU memory as a flat array of `BVHNode` structs. The linear layout ensures cache-friendly traversal. Leaf nodes store a contiguous range of triangle indices, and triangles are stored in a separate flat array.

### 5.3 Ping-Pong Denoiser Buffers

Two CUDA surfaces (or textures) are allocated for the intermediate 16-channel feature buffer. Layer 1 reads from the input features and writes to buffer A. Layer 2 reads from buffer A and writes to buffer B (or the final output). This ping-pong pattern avoids read-write hazards.

## 6. Render Loop (Host Side)

The host renderer (`renderer.cpp`) orchestrates the frame loop:
stateDiagram-v2
    [*] --> Init: Load scene, build BVH, alloc buffers
    Init --> FrameLoop
    FrameLoop --> RayGen: Dispatch
    RayGen --> Intersect: Dispatch
    Intersect --> ReSTIR: Dispatch (Initial→Spatial→Temporal)
    ReSTIR --> Shade: Dispatch
    Shade --> BounceCheck
    BounceCheck --> Intersect: Extension rays exist
    BounceCheck --> SppCheck: All rays terminated
    SppCheck --> FrameLoop: More spp needed
    SppCheck --> Denoise: All spp complete
    Denoise --> Display: Tone map + CNN
    Display --> FrameLoop: Next frame
    Display --> [*]: Quit
## 7. Build System

The project uses **CMake** with MSVC and NVCC on Windows:
mkdir build && cd build
cmake -G "Visual Studio 17 2022" -A x64 -T cuda ..
cmake --build . --config Release
.\Release\pathtrace.exe --scene cornell --spp 8
The CMake configuration compiles `.cu` files with `nvcc -arch=sm_75` and `.cpp` files with MSVC. The CNN weights are either embedded as compile-time constants (for the fixed 2-layer network) or loaded from a binary weight file at startup.

## 8. Correctness Criteria

1. **Energy Conservation:** Disney BRDF integrates to ≤ 1.0 — no object appears brighter than its light source unless it is itself emissive.
2. **ReSTIR Unbiasedness:** E[W × f(y)] equals the exact direct illumination integral over many samples.
3. **Denoiser PSNR:** Denoised 8-spp output achieves ≥ 30 PSNR against a 1024-spp Cornell Box ground truth.
4. **Skip Connection Fidelity:** High-contrast edges from albedo/normal inputs are preserved in the denoised output.

## 9. Risk Mitigations Summary

| Risk | Mitigation |
|---|---|
| BVH thread divergence | Stackless traversal, fixed iteration depth |
| Shared memory OOM in conv | 16×16 tiles with halo, static allocation check |
| VRAM exhaustion | Max depth 3–4, stream compaction, SOA packing |
| Register spilling in BRDF | `__launch_bounds__`, extract invariants |
| Slow RNG | PCG32 instead of cuRAND, per-pixel seed |

This architecture delivers a physically-based, real-time-capable path tracer within the strict constraints of the NVIDIA T1200, leveraging wavefront scheduling and ReSTIR DI to achieve high-quality rendering with very few samples per pixel, followed by a lightweight CNN denoiser to reach production-quality output at 720p.
