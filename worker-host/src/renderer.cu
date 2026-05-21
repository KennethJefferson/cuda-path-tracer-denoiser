// path: worker-host/src/renderer.cu
/*
 * Renderer class — wavefront frame loop + kernel dispatch + denoiser pass.
 *
 * Renamed from renderer.cpp to renderer.cu because the file uses CUDA
 * triple-chevron kernel launch syntax (<<<>>>) which the C++ host compiler
 * rejects. nvcc accepts both .cu and the syntax.
 *
 * Struct layouts come from worker-kernels/kernel_types.cuh. activeCount and
 * count fields are DEVICE pointers — allocated with cudaMalloc, read back via
 * cudaMemcpy when the host needs the value for an early-exit branch.
 *
 * Vault citations:
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md
 */

#include "kernel_types.cuh"

#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <cstdlib>

// --- kernel forward declarations (signatures must match worker-kernels/*.cu exactly) ---
extern "C" __global__ void k_raygen(RayQueue queue, Camera cam, int width, int height);
extern "C" __global__ void k_intersect(RayQueue queue, HitQueue hits, BVHNode* bvh, Triangle* tris);
extern "C" __global__ void k_restir_initial(HitQueue hits, Reservoir* reservoirs,
                                            Light* lights, int lightCount, unsigned int seed);
extern "C" __global__ void k_restir_spatial(HitQueue hits, Reservoir* src, Reservoir* dst, float* gbuffer);
extern "C" __global__ void k_restir_temporal(HitQueue hits, Reservoir* curr, Reservoir* prev, float* velocityBuffer);
extern "C" __global__ void k_shade(RayQueue queue_in, RayQueue queue_out, HitQueue hits,
                                   Reservoir* reservoirs, float3* accum);
extern "C" __global__ void k_denoise_l1(float* in_features, float* hidden,
                                        float* weights, float* biases,
                                        int width, int height);
extern "C" __global__ void k_denoise_l2(float* hidden, float* in_rgb, float* out_rgb,
                                        float* weights, float* biases, int width, int height);

class Renderer {
private:
    int width = 1280;
    int height = 720;
    int maxRays = 0;

    // Wavefront queues (allocated in init)
    RayQueue rayIn{}, rayOut{};
    HitQueue hits{};

    // Accumulation (RGB)
    float3* d_accum = nullptr;

    // ReSTIR reservoirs (ping-ponged)
    Reservoir* d_currReservoirs = nullptr;
    Reservoir* d_prevReservoirs = nullptr;

    // Denoiser inputs/buffers. The denoiser kernel reads 9 channels per pixel
    // (kInChannels in worker-kernels/denoiser.cu). Earlier versions allocated
    // only 6 here, producing a 3-channel-per-pixel out-of-bounds read.
    float* d_gbuffer        = nullptr;  // 9 channels (normal + albedo + raw RGB)
    float* d_velocityBuffer = nullptr;  // 2 channels (vx, vy)
    float* d_denoiseHidden  = nullptr;  // kHiddenChannels = 16

    // Denoiser weights uploaded to device
    float* d_denoiseWeightsL1 = nullptr;
    float* d_denoiseBiasesL1  = nullptr;
    float* d_denoiseWeightsL2 = nullptr;
    float* d_denoiseBiasesL2  = nullptr;

    // Scene pointers (owned externally — not freed here)
    Triangle* d_triangles = nullptr;
    Light*    d_lights    = nullptr;
    BVHNode*  d_bvh       = nullptr;
    int       lightCount    = 0;
    int       triangleCount = 0;
    int       bvhNodeCount  = 0;

public:
    Renderer() = default;
    ~Renderer() { cleanup(); }

    void init(int w, int h, Triangle* triangles, int triCount,
              Light* lights, int lightCnt, BVHNode* bvh, int bvhCount) {
        width = w; height = h;
        maxRays = width * height;  // 1 ray per pixel; depth iterations reuse the queue

        d_triangles = triangles;  triangleCount = triCount;
        d_lights    = lights;     lightCount    = lightCnt;
        d_bvh       = bvh;        bvhNodeCount  = bvhCount;

        allocRayQueue(rayIn,  maxRays);
        allocRayQueue(rayOut, maxRays);
        allocHitQueue(hits,   maxRays);

        cudaMalloc(&d_accum, width * height * sizeof(float3));
        cudaMemset(d_accum, 0, width * height * sizeof(float3));

        cudaMalloc(&d_currReservoirs, maxRays * sizeof(Reservoir));
        cudaMalloc(&d_prevReservoirs, maxRays * sizeof(Reservoir));
        cudaMemset(d_currReservoirs, 0, maxRays * sizeof(Reservoir));
        cudaMemset(d_prevReservoirs, 0, maxRays * sizeof(Reservoir));

        // 9-channel input feature buffer (matches denoiser.cu's kInChannels=9)
        cudaMalloc(&d_gbuffer, width * height * 9 * sizeof(float));
        cudaMemset(d_gbuffer, 0, width * height * 9 * sizeof(float));

        // 2-channel motion vector buffer (real allocation, zero-initialized)
        cudaMalloc(&d_velocityBuffer, width * height * 2 * sizeof(float));
        cudaMemset(d_velocityBuffer, 0, width * height * 2 * sizeof(float));

        // Hidden activations (kHiddenChannels=16 per denoiser.cu)
        cudaMalloc(&d_denoiseHidden, width * height * 16 * sizeof(float));

        initDenoiserWeights();
    }

    void renderFrame(int spp, float* d_out_rgb) {
        const Camera cam = makeCamera();

        dim3 block(256);
        dim3 grid((maxRays + block.x - 1) / block.x);
        dim3 tileBlock(16, 16);
        dim3 tileGrid((width + 15) / 16, (height + 15) / 16);

        for (int sample = 0; sample < spp; ++sample) {
            // Reset active counts each sample.
            zeroDeviceInt(rayIn.activeCount);
            zeroDeviceInt(hits.activeCount);
            zeroDeviceInt(rayOut.activeCount);

            // RayGen
            k_raygen<<<grid, block>>>(rayIn, cam, width, height);

            // Wavefront loop (depth-bounded)
            for (int depth = 0; depth < 4; ++depth) {
                k_intersect<<<grid, block>>>(rayIn, hits, d_bvh, d_triangles);

                // Early-exit if no hits this bounce
                int hitsCount = 0;
                cudaMemcpy(&hitsCount, hits.activeCount, sizeof(int), cudaMemcpyDeviceToHost);
                if (hitsCount == 0) break;

                k_restir_initial<<<grid, block>>>(hits, d_currReservoirs, d_lights, lightCount,
                                                   static_cast<unsigned int>(sample * 0x9E3779B9u + depth));
                k_restir_spatial <<<grid, block>>>(hits, d_currReservoirs, d_prevReservoirs, d_gbuffer);
                k_restir_temporal<<<grid, block>>>(hits, d_prevReservoirs, d_currReservoirs, d_velocityBuffer);

                zeroDeviceInt(rayOut.activeCount);
                k_shade<<<grid, block>>>(rayIn, rayOut, hits, d_prevReservoirs, d_accum);

                std::swap(rayIn, rayOut);
                std::swap(d_currReservoirs, d_prevReservoirs);
            }
        }

        // Layer 1: 9 -> 16 (no extra dynamic shmem; tile is static __shared__ in the kernel)
        k_denoise_l1<<<tileGrid, tileBlock>>>(d_gbuffer, d_denoiseHidden,
                                              d_denoiseWeightsL1, d_denoiseBiasesL1, width, height);
        // Layer 2: 16 -> 3 with skip from accumulator
        k_denoise_l2<<<tileGrid, tileBlock>>>(d_denoiseHidden,
                                              reinterpret_cast<float*>(d_accum),
                                              d_out_rgb,
                                              d_denoiseWeightsL2, d_denoiseBiasesL2, width, height);
    }

    int getWidth()  const { return width; }
    int getHeight() const { return height; }

private:
    static void allocRayQueue(RayQueue& q, int capacity) {
        cudaMalloc(&q.origin,      capacity * sizeof(float3));
        cudaMalloc(&q.direction,   capacity * sizeof(float3));
        cudaMalloc(&q.pixelIndex,  capacity * sizeof(int));
        cudaMalloc(&q.throughput,  capacity * sizeof(float3));
        cudaMalloc(&q.activeCount, sizeof(int));
        cudaMemset(q.activeCount, 0, sizeof(int));
        q.capacity = capacity;
    }
    static void allocHitQueue(HitQueue& q, int capacity) {
        cudaMalloc(&q.t,           capacity * sizeof(float));
        cudaMalloc(&q.position,    capacity * sizeof(float3));
        cudaMalloc(&q.normal,      capacity * sizeof(float3));
        cudaMalloc(&q.triIndex,    capacity * sizeof(int));
        cudaMalloc(&q.pixelIndex,  capacity * sizeof(int));
        cudaMalloc(&q.activeCount, sizeof(int));
        cudaMemset(q.activeCount, 0, sizeof(int));
        q.capacity = capacity;
    }
    static void freeRayQueue(RayQueue& q) {
        if (q.origin)      cudaFree(q.origin);
        if (q.direction)   cudaFree(q.direction);
        if (q.pixelIndex)  cudaFree(q.pixelIndex);
        if (q.throughput)  cudaFree(q.throughput);
        if (q.activeCount) cudaFree(q.activeCount);
        q = RayQueue{};
    }
    static void freeHitQueue(HitQueue& q) {
        if (q.t)           cudaFree(q.t);
        if (q.position)    cudaFree(q.position);
        if (q.normal)      cudaFree(q.normal);
        if (q.triIndex)    cudaFree(q.triIndex);
        if (q.pixelIndex)  cudaFree(q.pixelIndex);
        if (q.activeCount) cudaFree(q.activeCount);
        q = HitQueue{};
    }
    static void zeroDeviceInt(int* d_ptr) {
        cudaMemset(d_ptr, 0, sizeof(int));
    }

    Camera makeCamera() const {
        Camera c;
        c.origin  = make_float3(0.0f, 0.0f, 800.0f);
        c.forward = make_float3(0.0f, 0.0f, -1.0f);
        c.right   = make_float3(1.0f, 0.0f, 0.0f);
        c.up      = make_float3(0.0f, 1.0f, 0.0f);
        c.verticalFovRadians = 0.6435f;  // ~36.8 degrees
        return c;
    }

    void initDenoiserWeights() {
        // Xavier-style random init — production code would load trained weights.
        const int w1 = 16 * 9 * 3 * 3, b1 = 16;
        const int w2 = 3 * 16 * 3 * 3, b2 = 3;
        std::vector<float> wL1(w1), bL1(b1, 0.0f), wL2(w2), bL2(b2, 0.0f);
        const float s1 = std::sqrt(2.0f / static_cast<float>(9 * 3 * 3));
        const float s2 = std::sqrt(2.0f / static_cast<float>(16 * 3 * 3));
        for (auto& v : wL1) v = ((static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f) * s1;
        for (auto& v : wL2) v = ((static_cast<float>(std::rand()) / RAND_MAX) * 2.0f - 1.0f) * s2;

        cudaMalloc(&d_denoiseWeightsL1, wL1.size() * sizeof(float));
        cudaMalloc(&d_denoiseBiasesL1,  bL1.size() * sizeof(float));
        cudaMalloc(&d_denoiseWeightsL2, wL2.size() * sizeof(float));
        cudaMalloc(&d_denoiseBiasesL2,  bL2.size() * sizeof(float));
        cudaMemcpy(d_denoiseWeightsL1, wL1.data(), wL1.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_denoiseBiasesL1,  bL1.data(), bL1.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_denoiseWeightsL2, wL2.data(), wL2.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_denoiseBiasesL2,  bL2.data(), bL2.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    void cleanup() {
        freeRayQueue(rayIn);
        freeRayQueue(rayOut);
        freeHitQueue(hits);

        if (d_accum)            cudaFree(d_accum);
        if (d_currReservoirs)   cudaFree(d_currReservoirs);
        if (d_prevReservoirs)   cudaFree(d_prevReservoirs);
        if (d_gbuffer)          cudaFree(d_gbuffer);
        if (d_velocityBuffer)   cudaFree(d_velocityBuffer);
        if (d_denoiseHidden)    cudaFree(d_denoiseHidden);
        if (d_denoiseWeightsL1) cudaFree(d_denoiseWeightsL1);
        if (d_denoiseBiasesL1)  cudaFree(d_denoiseBiasesL1);
        if (d_denoiseWeightsL2) cudaFree(d_denoiseWeightsL2);
        if (d_denoiseBiasesL2)  cudaFree(d_denoiseBiasesL2);
    }
};
