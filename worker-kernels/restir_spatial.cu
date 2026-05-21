/*
CUDA ReSTIR spatial reservoir resampling over screen-neighbor candidates.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: the kernel uses a fixed 256-entry shared-memory tile of
reservoirs for same-block reuse, about 4 KB, well below sm_75 64 KB/SM.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/patterns/Ping-pong between two textures to chain GPU image-processing passes.md
*/

#include <cuda_runtime.h>

struct HitQueue {
    float* t;
    float3* position;
    float3* normal;
    int* triIndex;
    int* pixelIndex;
    int* activeCount;
    int capacity;
};

struct Reservoir {
    int lightIndex;
    float weightSum;
    float W;
    int M;
};

static __device__ __forceinline__ unsigned int pcgHash(unsigned int input) {
    unsigned int state = input * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static __device__ __forceinline__ float rand01(unsigned int* state) {
    *state = pcgHash(*state);
    return static_cast<float>(*state) * 2.3283064365386963e-10f;
}

static __device__ __forceinline__ void mergeReservoir(Reservoir* dst, const Reservoir& src, unsigned int* rng) {
    if (src.lightIndex < 0 || src.weightSum <= 0.0f) {
        return;
    }
    const float oldWeight = dst->weightSum;
    dst->weightSum += src.weightSum;
    dst->M += src.M;
    if (rand01(rng) < (src.weightSum / fmaxf(dst->weightSum, 1.0e-20f))) {
        dst->lightIndex = src.lightIndex;
    }
    if (oldWeight <= 0.0f && dst->lightIndex < 0) {
        dst->lightIndex = src.lightIndex;
    }
}

extern "C" __global__ void k_restir_spatial(HitQueue hits, Reservoir* src, Reservoir* dst, float* gbuffer) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = min(*hits.activeCount, hits.capacity);
    __shared__ Reservoir tile[256];
    const int local = threadIdx.x;

    if (idx < active && local < 256) {
        tile[local] = __ldg(&src[idx]);
    }
    __syncthreads();

    if (idx >= active) {
        return;
    }

    Reservoir out = (local < 256) ? tile[local] : __ldg(&src[idx]);
    unsigned int rng = pcgHash(static_cast<unsigned int>(idx + 0x9e3779b9u));

    const int offsets[4] = {-1, 1, -16, 16};
    for (int i = 0; i < 4; ++i) {
        const int nidx = idx + offsets[i];
        if (nidx < 0 || nidx >= active) {
            continue;
        }
        const Reservoir neighbor = __ldg(&src[nidx]);
        mergeReservoir(&out, neighbor, &rng);
    }

    const float confidence = gbuffer ? fminf(fmaxf(__ldg(&gbuffer[idx]), 0.0f), 1.0f) : 1.0f;
    out.W = (out.M > 0) ? (out.weightSum / static_cast<float>(out.M)) * confidence : 0.0f;
    dst[idx] = out;
}
