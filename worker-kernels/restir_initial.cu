/*
CUDA ReSTIR direct-illumination initial candidate generation.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: one thread handles one hit reservoir with PCG32 RNG state in
registers. No shared memory and no cuRAND state arrays.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Math/40_Concepts/Bresenham line algorithm replaces floating point with integer arithmetic.md
*/

#include <cuda_runtime.h>
#include <math_constants.h>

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

struct Light {
    float3 position;
    float3 emission;
    float radius;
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

static __device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static __device__ __forceinline__ float dot3(float3 a, float3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}

static __device__ __forceinline__ float luminance(float3 c) {
    return fmaf(0.2126f, c.x, fmaf(0.7152f, c.y, 0.0722f * c.z));
}

extern "C" __global__ void k_restir_initial(
    HitQueue hits, Reservoir* reservoirs, Light* lights, int lightCount, unsigned int seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = min(*hits.activeCount, hits.capacity);
    if (idx >= active) {
        return;
    }

    Reservoir r;
    r.lightIndex = -1;
    r.weightSum = 0.0f;
    r.W = 0.0f;
    r.M = 0;

    if (hits.triIndex[idx] < 0 || lightCount <= 0) {
        reservoirs[idx] = r;
        return;
    }

    unsigned int rng = seed ^ static_cast<unsigned int>(idx * 9781 + 1);
    const float3 p = hits.position[idx];
    const float3 n = hits.normal[idx];
    constexpr int candidates = 4;

    for (int c = 0; c < candidates; ++c) {
        const int li = min(static_cast<int>(rand01(&rng) * lightCount), lightCount - 1);
        const Light light = __ldg(&lights[li]);
        const float3 toLight = sub3(light.position, p);
        const float dist2 = fmaxf(dot3(toLight, toLight), 1.0e-6f);
        const float invDist = rsqrtf(dist2);
        const float ndotl = fmaxf(dot3(n, make_float3(toLight.x * invDist, toLight.y * invDist, toLight.z * invDist)), 0.0f);
        const float target = luminance(light.emission) * ndotl / dist2;
        const float w = fmaxf(target * static_cast<float>(lightCount), 0.0f);

        r.weightSum += w;
        r.M += 1;
        if (w > 0.0f && rand01(&rng) < (w / fmaxf(r.weightSum, 1.0e-20f))) {
            r.lightIndex = li;
        }
    }

    r.W = (r.lightIndex >= 0 && r.M > 0) ? r.weightSum / static_cast<float>(r.M) : 0.0f;
    reservoirs[idx] = r;
}
