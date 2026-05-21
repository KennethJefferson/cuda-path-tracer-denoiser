/*
CUDA primary ray generation for the wavefront path tracer.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: register use is intentionally low and scalar; no shared memory is
allocated. sm_75 exposes 64 KB registers/SM and 64 KB shared memory/SM, so this
kernel favors occupancy over per-thread camera precomputation.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to construct a LookAt view matrix from eye target and up vectors.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/40_Concepts/Affine transforms compose into a single matrix that the GPU multiplies once per vertex.md
*/

#include <cuda_runtime.h>
#include <math_constants.h>

struct Camera {
    float3 origin;
    float3 forward;
    float3 right;
    float3 up;
    float verticalFovRadians;
};

struct RayQueue {
    float3* origin;
    float3* direction;
    int* pixelIndex;
    float3* throughput;
    int* activeCount;
    int capacity;
};

static __device__ __forceinline__ float3 add3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static __device__ __forceinline__ float3 mul3(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

static __device__ __forceinline__ float3 normalize3(float3 v) {
    const float len2 = fmaf(v.x, v.x, fmaf(v.y, v.y, v.z * v.z));
    const float invLen = rsqrtf(fmaxf(len2, 1.0e-20f));
    return make_float3(v.x * invLen, v.y * invLen, v.z * invLen);
}

extern "C" __global__ void k_raygen(RayQueue queue, Camera cam, int width, int height) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixelCount = width * height;
    if (pixel >= pixelCount || pixel >= queue.capacity) {
        return;
    }

    const int x = pixel % width;
    const int y = pixel / width;
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float tanHalfFov = tanf(0.5f * cam.verticalFovRadians);
    const float ndcX = ((static_cast<float>(x) + 0.5f) / static_cast<float>(width)) * 2.0f - 1.0f;
    const float ndcY = 1.0f - ((static_cast<float>(y) + 0.5f) / static_cast<float>(height)) * 2.0f;

    float3 dir = cam.forward;
    dir = add3(dir, mul3(cam.right, ndcX * aspect * tanHalfFov));
    dir = add3(dir, mul3(cam.up, ndcY * tanHalfFov));

    queue.origin[pixel] = cam.origin;
    queue.direction[pixel] = normalize3(dir);
    queue.pixelIndex[pixel] = pixel;
    queue.throughput[pixel] = make_float3(1.0f, 1.0f, 1.0f);

    if (pixel == 0) {
        *queue.activeCount = min(pixelCount, queue.capacity);
    }
}
