/*
CUDA software BVH traversal and triangle intersection.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: traversal uses a bounded 32-entry software stack in registers/local
memory and no dynamic allocation. Shared memory is not used. This respects the
T1200 constraint of software-only traversal and standard CUDA load/store.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a triangle face normal from its three vertices.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a polygon normal from three vertices.md
*/

#include <cuda_runtime.h>
#include <math_constants.h>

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

struct BVHNode {
    float3 aabbMin;
    int leftChildOrTriOffset;
    float3 aabbMax;
    int triCount;
};

struct Triangle {
    float3 v0;
    float3 v1;
    float3 v2;
    int materialIndex;
};

static __device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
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

static __device__ __forceinline__ bool intersectAabb(
    float3 origin, float3 invDir, float3 bmin, float3 bmax, float maxT) {
    float tx1 = (bmin.x - origin.x) * invDir.x;
    float tx2 = (bmax.x - origin.x) * invDir.x;
    float tmin = fminf(tx1, tx2);
    float tmax = fmaxf(tx1, tx2);

    float ty1 = (bmin.y - origin.y) * invDir.y;
    float ty2 = (bmax.y - origin.y) * invDir.y;
    tmin = fmaxf(tmin, fminf(ty1, ty2));
    tmax = fminf(tmax, fmaxf(ty1, ty2));

    float tz1 = (bmin.z - origin.z) * invDir.z;
    float tz2 = (bmax.z - origin.z) * invDir.z;
    tmin = fmaxf(tmin, fminf(tz1, tz2));
    tmax = fminf(tmax, fmaxf(tz1, tz2));

    return tmax >= fmaxf(tmin, 0.0f) && tmin <= maxT;
}

static __device__ __forceinline__ bool intersectTriangle(
    float3 origin, float3 dir, const Triangle& tri, float* outT, float3* outNormal) {
    const float3 e1 = sub3(tri.v1, tri.v0);
    const float3 e2 = sub3(tri.v2, tri.v0);
    const float3 pvec = cross3(dir, e2);
    const float det = dot3(e1, pvec);
    if (fabsf(det) < 1.0e-8f) {
        return false;
    }
    const float invDet = 1.0f / det;
    const float3 tvec = sub3(origin, tri.v0);
    const float u = dot3(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) {
        return false;
    }
    const float3 qvec = cross3(tvec, e1);
    const float v = dot3(dir, qvec) * invDet;
    if (v < 0.0f || u + v > 1.0f) {
        return false;
    }
    const float t = dot3(e2, qvec) * invDet;
    if (t <= 1.0e-4f) {
        return false;
    }
    *outT = t;
    *outNormal = normalize3(cross3(e1, e2));
    return true;
}

extern "C" __global__ void k_intersect(RayQueue queue, HitQueue hits, BVHNode* bvh, Triangle* tris) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int active = min(*queue.activeCount, queue.capacity);
    if (idx >= active || idx >= hits.capacity) {
        return;
    }

    const float3 origin = queue.origin[idx];
    const float3 dir = queue.direction[idx];
    const float3 invDir = make_float3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);

    float closestT = CUDART_INF_F;
    float3 closestNormal = make_float3(0.0f, 1.0f, 0.0f);
    int closestTri = -1;

    int stack[32];
    int stackPtr = 0;
    stack[stackPtr++] = 0;

    while (stackPtr > 0) {
        const int nodeIndex = stack[--stackPtr];
        const BVHNode node = __ldg(&bvh[nodeIndex]);
        if (!intersectAabb(origin, invDir, node.aabbMin, node.aabbMax, closestT)) {
            continue;
        }

        if (node.triCount > 0) {
            for (int i = 0; i < node.triCount; ++i) {
                const int triIndex = node.leftChildOrTriOffset + i;
                const Triangle tri = __ldg(&tris[triIndex]);
                float t = CUDART_INF_F;
                float3 n;
                if (intersectTriangle(origin, dir, tri, &t, &n) && t < closestT) {
                    closestT = t;
                    closestNormal = n;
                    closestTri = triIndex;
                }
            }
        } else {
            const int left = node.leftChildOrTriOffset;
            if (stackPtr + 2 <= 32) {
                stack[stackPtr++] = left + 1;
                stack[stackPtr++] = left;
            }
        }
    }

    hits.t[idx] = closestT;
    hits.triIndex[idx] = closestTri;
    hits.pixelIndex[idx] = queue.pixelIndex[idx];
    hits.normal[idx] = closestNormal;
    hits.position[idx] = add3(origin, mul3(dir, closestT));

    if (idx == 0) {
        *hits.activeCount = active;
    }
}
