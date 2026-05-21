# CUDA Wavefront Path Tracer with ReSTIR DI & CNN Denoiser
## Architectural Design & Constraints

### 1. Hardware Constraints & Implications
**Target Device:** NVIDIA T1200 Laptop GPU (4 GB, Turing TU117, sm_75)
- **No Hardware Ray Tracing Cores:** BVH traversal and ray-triangle intersection must be implemented purely in software (CUDA SIMT). To mitigate divergent execution paths in warp threads, we will employ a **stackless** or shallow-stack ordered BVH traversal algorithm.
- **No Tensor Cores / MMA / FP8:** The CNN denoiser cannot rely on hardware-accelerated matrix multiplication primitives. We will implement the tiny 2-layer CNN as standard CUDA convolution kernels leveraging shared memory caching where possible.
- **No cp.async / TMA:** Memory copies from global to shared memory will use standard LD/ST instructions without asynchronous memory transfer pipelines.
- **4 GB VRAM Limit:** The BVH, texture atlases, ping-pong framebuffers, ReSTIR reservoirs, and ray queues must all fit within a strict 4 GB budget. Memory layouts will be tightly packed (e.g., SOA layout for ray queues).

### 2. Algorithm Derivation & Vault Citations
- **Wavefront Path Tracing:** Ray lifecycle is divided into isolated kernels (RayGen, Intersect, Shade, ReSTIR) to avoid the register pressure and divergence of a monolithic megakernel (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md`).
- **Intersection Math:** Uses algebraic ray-triangle and ray-sphere solvers (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute ray sphere intersection.md`, `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a triangle face normal from its three vertices.md`, `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a polygon normal from three vertices.md`).
- **Coordinate Systems & Transforms:** (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to construct a LookAt view matrix from eye target and up vectors.md`, `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/40_Concepts/Affine transforms compose into a single matrix that the GPU multiplies once per vertex.md`).
- **Post-Processing / Denoising:** The 2-layer CNN pass evaluates over the output image, relying on double-buffered render targets (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md`, `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/patterns/Ping-pong between two textures to chain GPU image-processing passes.md`).
- **Math Fallbacks:** Secondary references like (`E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Math/40_Concepts/Bresenham line algorithm replaces floating point with integer arithmetic.md`) for discrete logic.

### 3. Execution Pipeline & Wavefront Stages
The renderer executes a loop for each sample per pixel (spp):
1. **RayGen:** Generate primary rays from the camera. Populate the active ray queue.
2. **Intersect (BVH Traversal):** Process the ray queue against the linear BVH. Write closest hit results to the hit queue.
3. **ReSTIR Initial:** For each hit, sample the dynamic light sources. Generate an initial reservoir.
4. **ReSTIR Spatial:** Read neighboring pixel reservoirs to improve light sampling candidate quality.
5. **ReSTIR Temporal:** Reproject the current hit to the previous frame and combine reservoirs.
6. **Shade (Disney BRDF):** Evaluate lighting and material properties using the final ReSTIR selected light. Compute final radiance. Generate extension rays, append to ray queue, loop back to Intersect until max depth.
7. **Accumulate:** Write sample radiance to the accumulation buffer.
8. **Denoiser:** (Once per frame) Run the 2-layer CNN on the accumulated, tone-mapped output buffer to produce the final 720p presentation frame.

### 4. Data Structures

#### 4.1 BVH Layout
```cpp
struct BVHNode {
    float3 aabbMin;
    int leftChildOrTriOffset;
    float3 aabbMax;
    int triCount; // 0 means internal node
};
```

#### 4.2 ReSTIR Reservoir
```cpp
struct Reservoir {
    int lightIndex;
    float weightSum;
    float W; // Unbiased contribution weight
    int M;   // Number of candidates seen
};
```

#### 4.3 Wavefront Queues (SOA for coalesced access)
```cpp
struct RayQueue {
    float3* origin;
    float3* direction;
    int* pixelIndex;
    float3* throughput;
    int activeCount;
};
```

### 5. Denoiser Architecture
- **Input:** 720p Noisy RGB + Normal + Albedo (9 channels total).
- **Layer 1:** Conv2D(in=9, out=16, kernel=3x3, stride=1, padding=1) -> ReLU
- **Layer 2:** Conv2D(in=16, out=3, kernel=3x3, stride=1, padding=1) -> Sigmoid
- **Skip Connection:** Raw noisy RGB mixed with the final output.
- **Execution:** Custom CUDA kernels implementing direct convolution over the 1280x720 2D grids, ping-ponging the intermediate 16-channel buffer.

### 6. File-By-File Project Tree
```text
C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/
├── ARCHITECTURE.md
├── RESTIR_MATH.md
├── index.html
├── path_lifecycle.html
├── lead/
│   ├── DESIGN.md
│   └── file-plan.md
├── worker-kernels/
│   ├── raygen.cu
│   ├── intersect.cu
│   ├── shade.cu
│   ├── restir_initial.cu
│   ├── restir_spatial.cu
│   ├── restir_temporal.cu
│   └── denoiser.cu
├── worker-host/
│   ├── CMakeLists.txt
│   ├── src/
│   │   ├── scene.cpp
│   │   ├── bvh.cpp
│   │   ├── renderer.cpp
│   │   └── window.cpp
│   └── python/
│       └── train_denoiser.py
├── worker-bench/
│   ├── bench_fps.py
│   ├── quality_vs_spp.py
│   ├── denoiser_ablation.py
│   └── results.md
├── synth/
│   └── decision.json
├── validator/
│   └── scorecard.json
└── README.md
```

### 7. Public API Signatures (Kernels & Host)

**Host Renderer (renderer.h):**
```cpp
class Renderer {
public:
    void init(int width, int height, const Scene& scene);
    void renderFrame(int spp, float* d_out_rgba);
    void runDenoiser(float* d_in_rgb, float* d_out_rgb);
};
```

**Kernels (kernels.cuh):**
```cpp
__global__ void k_raygen(RayQueue queue, Camera cam, int width, int height);
__global__ void k_intersect(RayQueue queue, HitQueue hits, BVHNode* bvh, Triangle* tris);
__global__ void k_restir_initial(HitQueue hits, Reservoir* reservoirs, Light* lights, int lightCount, unsigned int seed);
__global__ void k_restir_spatial(HitQueue hits, Reservoir* src, Reservoir* dst, float* gbuffer);
__global__ void k_restir_temporal(HitQueue hits, Reservoir* curr, Reservoir* prev, float* velocityBuffer);
__global__ void k_shade(RayQueue queue_in, RayQueue queue_out, HitQueue hits, Reservoir* reservoirs, float3* accum);
__global__ void k_denoise_l1(float* in_features, float* hidden, float* weights, float* biases, int width, int height);
__global__ void k_denoise_l2(float* hidden, float* in_rgb, float* out_rgb, float* weights, float* biases, int width, int height);
```

### 8. Numerical Correctness Criteria
1. **Energy Conservation:** The Disney BRDF must strictly integrate to <= 1.0 (no glowing objects except light sources).
2. **ReSTIR Unbiasedness:** The expectation of `W * f(y)` must equal the exact analytical integration of the direct illumination term over many samples.
3. **Denoiser Skip Integration:** Output pixels with high variance in the raw render should be aggressively smoothed, whereas the skip connection should retain sharp high-contrast edges from the albedo/normal inputs.
4. **PSNR:** Denoised 8 spp must achieve >= 30 PSNR relative to a 1024 spp ground truth on the Cornell Box test scene.

### 9. Build Commands (Windows + MSVC + nvcc)
```powershell
mkdir build
cd build
cmake -G "Visual Studio 17 2022" -A x64 -T cuda ..
cmake --build . --config Release
# Run the built binary
.\Release\pathtrace.exe --scene cornell --spp 8
```

### 10. Risk Register & Mitigations (T1200 sm_75 Specific)
1. **Thread Divergence in BVH:** Software BVH traversal can severely stall warps if rays diverge.
   *Mitigation:* Implement stackless traversal with a fixed step iteration to keep warp execution as coherent as possible.
2. **Shared Memory OOM in Convolution:** The denoiser needs local patches for convolutions, which might exceed the 64KB/SM limit if tile size is too large.
   *Mitigation:* Use small 16x16 tiled blocks with a halo for `denoiser.cu`, strictly asserting shared memory allocations fit.
3. **VRAM Exhaustion (4GB limit):** Wavefront queues for 720p take significant VRAM.
   *Mitigation:* Limit max ray depth to 3 or 4. Compact the ray queues tightly, and discard terminated rays immediately via stream compaction algorithms or atomic counters.
4. **Register Spilling in Shading:** The Disney BRDF evaluation requires many intermediate variables, potentially spilling to local memory.
   *Mitigation:* Extract invariant sub-expressions. Limit maximum registers per thread via `__launch_bounds__` or `nvcc -maxrregcount`.
5. **Slow Random Number Generation:** Wavefront paths require millions of RNG sequences.
   *Mitigation:* Use PCG32 instead of full cuRAND state arrays to save register footprint and improve PRNG throughput.
