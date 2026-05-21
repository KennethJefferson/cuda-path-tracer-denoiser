// path: worker-host/src/scene.cpp
/*
 * Scene management for CUDA path tracer.
 * Loads Cornell box geometry and manages dynamic light definitions.
 *
 * Struct layouts canonicalized in worker-kernels/kernel_types.cuh — Triangle
 * has v0/v1/v2/materialIndex only; per-vertex normals are not stored because
 * the intersect kernel computes face normals on the fly via cross(e1, e2).
 *
 * Walls are wound CONSISTENTLY so that the cross(e1, e2) face normal points
 * INWARD (toward the camera at the origin). All five walls follow the same
 * convention so shading sees a coherent normal field.
 *
 * Vault citations:
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a polygon normal from three vertices.md
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to compute a triangle face normal from its three vertices.md
 */

#include "kernel_types.cuh"

#include <vector>
#include <cmath>
#include <cuda_runtime.h>

// Host-side float3 helpers — CUDA's POD float3 has no arithmetic operators on
// the host side, so we provide minimal helpers used by scene construction.
static inline float3 vAdd(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline float3 vSub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline float3 vScale(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
static inline float3 vCross(float3 a, float3 b) {
    return make_float3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
static inline float vDot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline float vLen(float3 v) { return std::sqrt(vDot(v, v)); }
static inline float3 vNorm(float3 v) {
    const float L = std::max(vLen(v), 1e-20f);
    return make_float3(v.x/L, v.y/L, v.z/L);
}

class Scene {
public:
    std::vector<Triangle> triangles;
    std::vector<Light>    lights;

    Triangle* d_triangles;
    Light*    d_lights;
    int       lightCount;
    int       triangleCount;

    Scene() : d_triangles(nullptr), d_lights(nullptr), lightCount(0), triangleCount(0) {}
    ~Scene() {
        if (d_triangles) cudaFree(d_triangles);
        if (d_lights)    cudaFree(d_lights);
    }

    // Cornell box, 550-unit cube centered on origin. Material IDs reserved as
    //   0 = white (floor, ceiling, back), 1 = red (left wall), 2 = green (right wall).
    // Vertex orderings chosen so each wall's face normal points INWARD (toward origin).
    void loadCornellBox() {
        const float H = 275.0f;
        const float3 a = make_float3(-H, -H, -H);
        const float3 b = make_float3( H, -H, -H);
        const float3 c = make_float3( H, -H,  H);
        const float3 d = make_float3(-H, -H,  H);
        const float3 e = make_float3(-H,  H, -H);
        const float3 f = make_float3( H,  H, -H);
        const float3 g = make_float3( H,  H,  H);
        const float3 h = make_float3(-H,  H,  H);

        // Floor: normal must point +Y (up). Wind so cross(v1-v0, v2-v0) = +Y.
        addQuadInward(a, d, c, b, 0);   // a→d→c→b, normal = +Y
        // Ceiling: normal must point -Y. Wind so cross gives -Y.
        addQuadInward(e, f, g, h, 0);
        // Back wall: normal must point +Z (toward camera at origin if camera looks -Z).
        addQuadInward(a, b, f, e, 0);
        // Left wall (-X face): normal must point +X (inward).
        addQuadInward(a, e, h, d, 1);
        // Right wall (+X face): normal must point -X (inward).
        addQuadInward(b, c, g, f, 2);

        // Single point-ish area light just below ceiling.
        Light L0;
        L0.position = make_float3(0.0f, H - 1.0f, 0.0f);
        L0.emission = make_float3(15.0f, 15.0f, 15.0f);
        L0.radius   = 100.0f;
        lights.push_back(L0);

        triangleCount = static_cast<int>(triangles.size());
        lightCount    = static_cast<int>(lights.size());
        uploadToGPU();
    }

private:
    // addQuadInward(p0..p3, matId): emits two triangles (p0,p1,p2) and (p0,p2,p3).
    // Caller is responsible for choosing winding such that cross(p1-p0, p2-p0)
    // points toward the room interior.
    void addQuadInward(float3 p0, float3 p1, float3 p2, float3 p3, int matId) {
        triangles.push_back(Triangle{p0, p1, p2, matId});
        triangles.push_back(Triangle{p0, p2, p3, matId});
    }

    void uploadToGPU() {
        if (!triangles.empty()) {
            cudaMalloc(&d_triangles, triangles.size() * sizeof(Triangle));
            cudaMemcpy(d_triangles, triangles.data(),
                       triangles.size() * sizeof(Triangle), cudaMemcpyHostToDevice);
        }
        if (!lights.empty()) {
            cudaMalloc(&d_lights, lights.size() * sizeof(Light));
            cudaMemcpy(d_lights, lights.data(),
                       lights.size() * sizeof(Light), cudaMemcpyHostToDevice);
        }
    }
};
