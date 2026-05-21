/*
CUDA ReSTIR temporal reservoir reprojection and combination.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: one thread combines current and previous reservoirs with scalar
register math only. Shared memory is not allocated and all work is pure CUDA SIMT.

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

extern "C" __global__ void k_restir_temporal(
    HitQueue hits, Reservoir* curr, Reservoir* prev, float* velocityBuffer) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = min(*hits.activeCount, hits.capacity);
    if (idx >= active) {
        return;
    }

    Reservoir out = __ldg(&curr[idx]);
    const int pixel = hits.pixelIndex[idx];
    const float vx = velocityBuffer ? __ldg(&velocityBuffer[pixel * 2 + 0]) : 0.0f;
    const float vy = velocityBuffer ? __ldg(&velocityBuffer[pixel * 2 + 1]) : 0.0f;
    const int reprojectionOffset = __float2int_rn(vx) + __float2int_rn(vy) * 1280;
    const int prevIndex = idx - reprojectionOffset;

    if (prevIndex >= 0 && prevIndex < active) {
        const Reservoir history = __ldg(&prev[prevIndex]);
        if (history.lightIndex >= 0 && history.weightSum > 0.0f) {
            unsigned int rng = pcgHash(static_cast<unsigned int>(idx * 1664525u + 1013904223u));
            const float combined = out.weightSum + history.weightSum;
            if (combined > 0.0f && rand01(&rng) < history.weightSum / combined) {
                out.lightIndex = history.lightIndex;
            }
            out.weightSum = combined;
            out.M += min(history.M, 20);
        }
    }

    out.W = (out.M > 0) ? out.weightSum / static_cast<float>(out.M) : 0.0f;
    curr[idx] = out;
}
