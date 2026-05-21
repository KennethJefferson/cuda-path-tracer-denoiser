// kernel_types.cuh — canonical struct definitions matching the layouts used
// inside worker-kernels/*.cu files. Host translation units (renderer.cu,
// scene.cpp, bvh.cpp, main.cpp) include this header so that their allocated
// memory exactly matches what kernels read.
//
// Before this header existed, each TU redeclared these structs with divergent
// field orderings and (in bvh.cpp) extra padding, producing ABI corruption
// when the host wrote arrays the kernels then indexed.
//
// Compile-time invariants checked at the bottom guard against accidental
// drift.
#ifndef KERNEL_TYPES_CUH
#define KERNEL_TYPES_CUH

#include <cuda_runtime.h>

// --- core scene primitives ---

// 32-byte AABB BVH node — NO padding. bvh.cpp builds an array of these and
// uploads directly; the kernel uses sizeof(BVHNode) == 32 for indexing.
struct BVHNode {
    float3 aabbMin;             // bytes 0..11
    int    leftChildOrTriOffset;// bytes 12..15
    float3 aabbMax;             // bytes 16..27
    int    triCount;            // bytes 28..31 (triCount > 0 => leaf, == 0 => internal)
};

// Kernel intersect.cu only reads v0,v1,v2,materialIndex. Host scene.cpp also
// uses this layout exactly — no per-vertex normals; face normals are computed
// in intersectTriangle.
struct Triangle {
    float3 v0;
    float3 v1;
    float3 v2;
    int    materialIndex;
};

struct Light {
    float3 position;
    float3 emission;
    float  radius;
};

struct Reservoir {
    int   lightIndex;
    float weightSum;
    float W;   // unbiased contribution weight
    int   M;   // sample count
};

struct Camera {
    float3 origin;
    float3 forward;
    float3 right;
    float3 up;
    float  verticalFovRadians;
};

// --- wavefront queues (SOA, pass-by-value to kernels) ---
// activeCount is a DEVICE int* so kernels can update it atomically and the
// host reads it back via cudaMemcpy. capacity is a scalar passed by value.

struct RayQueue {
    float3* origin;
    float3* direction;
    int*    pixelIndex;
    float3* throughput;
    int*    activeCount;    // device pointer
    int     capacity;
};

struct HitQueue {
    float*  t;
    float3* position;
    float3* normal;
    int*    triIndex;
    int*    pixelIndex;
    int*    activeCount;    // device pointer
    int     capacity;
};

// --- layout invariants ---
// Host-only (HOST_CPP) is enabled by user code; the static_assert block runs
// either way and catches drift if anyone edits the structs above.
#if defined(__cplusplus)
static_assert(sizeof(BVHNode)  == 32, "BVHNode must be 32 bytes; do NOT add padding.");
static_assert(sizeof(Triangle) == 40, "Triangle must be 40 bytes (3*float3 + int).");
static_assert(sizeof(Light)    == 28, "Light must be 28 bytes (2*float3 + float).");
static_assert(sizeof(Reservoir) == 16, "Reservoir must be 16 bytes.");
#endif

#endif // KERNEL_TYPES_CUH
