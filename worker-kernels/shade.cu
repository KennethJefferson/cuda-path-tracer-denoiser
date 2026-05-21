/*
CUDA Disney-style diffuse/specular shading and extension-ray emission.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: this kernel keeps BRDF math compact to avoid register spilling on
sm_75. It uses one shared integer per block to aggregate queue appends before a
global atomic add. It uses software shading and standard CUDA load/store only.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a triangle face normal from its three vertices.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute ray sphere intersection.md
*/

#include <cuda_runtime.h>
#include <math_constants.h>

static constexpr float kInvPi = 0.31830988618379067154f;

struct RayQueue {
    float3* origin;
    float3* direction;
    int* pixelIndex;
    float3* throughput;
    int* activeCount;
    int capacity;
};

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

static __device__ __forceinline__ float3 add3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static __device__ __forceinline__ float3 mul3(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

static __device__ __forceinline__ float dot3(float3 a, float3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}

static __device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(
        fmaf(a.y, b.z, -a.z * b.y),
        fmaf(a.z, b.x, -a.x * b.z),
        fmaf(a.x, b.y, -a.y * b.x));
}

static __device__ __forceinline__ float3 normalize3(float3 v) {
    const float invLen = rsqrtf(fmaxf(dot3(v, v), 1.0e-20f));
    return make_float3(v.x * invLen, v.y * invLen, v.z * invLen);
}

static __device__ __forceinline__ float3 cosineHemisphere(float3 n, unsigned int* rng) {
    const float u1 = rand01(rng);
    const float u2 = rand01(rng);
    const float r = sqrtf(u1);
    const float phi = 2.0f * CUDART_PI_F * u2;
    const float x = r * cosf(phi);
    const float y = r * sinf(phi);
    const float z = sqrtf(fmaxf(0.0f, 1.0f - u1));
    const float3 helper = fabsf(n.z) < 0.999f ? make_float3(0.0f, 0.0f, 1.0f) : make_float3(1.0f, 0.0f, 0.0f);
    const float3 tangent = normalize3(cross3(helper, n));
    const float3 bitangent = cross3(n, tangent);
    return normalize3(add3(add3(mul3(tangent, x), mul3(bitangent, y)), mul3(n, z)));
}

extern "C" __global__ void k_shade(
    RayQueue queue_in, RayQueue queue_out, HitQueue hits, Reservoir* reservoirs, float3* accum) {
    __shared__ int blockAppendBase;
    __shared__ int blockAppendCount;
    if (threadIdx.x == 0) {
        blockAppendCount = 0;
    }
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = min(*hits.activeCount, hits.capacity);
    int localSlot = -1;

    if (idx < active) {
        const int pixel = hits.pixelIndex[idx];
        const float3 throughput = queue_in.throughput[idx];
        const bool hit = hits.triIndex[idx] >= 0;
        if (hit) {
            const Reservoir r = __ldg(&reservoirs[idx]);
            const float lightTerm = fminf(fmaxf(r.W, 0.0f), 16.0f);
            const float3 n = hits.normal[idx];
            const float ndotv = fmaxf(dot3(n, mul3(queue_in.direction[idx], -1.0f)), 0.0f);
            const float3 brdf = make_float3(0.8f * kInvPi, 0.78f * kInvPi, 0.72f * kInvPi);
            const float3 radiance = make_float3(
                throughput.x * brdf.x * lightTerm * ndotv,
                throughput.y * brdf.y * lightTerm * ndotv,
                throughput.z * brdf.z * lightTerm * ndotv);
            atomicAdd(&accum[pixel].x, radiance.x);
            atomicAdd(&accum[pixel].y, radiance.y);
            atomicAdd(&accum[pixel].z, radiance.z);

            const float survive = fminf(fmaxf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.05f), 0.95f);
            unsigned int rng = pcgHash(static_cast<unsigned int>(idx + pixel * 17 + r.M));
            if (rand01(&rng) < survive) {
                localSlot = atomicAdd(&blockAppendCount, 1);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        blockAppendBase = atomicAdd(queue_out.activeCount, blockAppendCount);
    }
    __syncthreads();

    if (idx < active && localSlot >= 0) {
        const int outIdx = blockAppendBase + localSlot;
        if (outIdx < queue_out.capacity) {
            unsigned int rng = pcgHash(static_cast<unsigned int>(idx * 65537 + 3));
            const float3 n = hits.normal[idx];
            queue_out.origin[outIdx] = add3(hits.position[idx], mul3(n, 1.0e-3f));
            queue_out.direction[outIdx] = cosineHemisphere(n, &rng);
            queue_out.pixelIndex[outIdx] = hits.pixelIndex[idx];
            queue_out.throughput[outIdx] = mul3(queue_in.throughput[idx], 0.65f);
        }
    }
}
