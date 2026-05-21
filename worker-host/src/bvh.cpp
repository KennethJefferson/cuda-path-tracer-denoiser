// path: worker-host/src/bvh.cpp
/*
 * BVH (Bounding Volume Hierarchy) builder for CUDA path tracer.
 * Builds SAH BVH on CPU at startup for software traversal on T1200.
 *
 * Struct layouts are canonicalized in worker-kernels/kernel_types.cuh so the
 * 32-byte BVHNode + 40-byte Triangle match the .cu files exactly.
 *
 * Vault citations:
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Math/40_Concepts/Bresenham line algorithm replaces floating point with integer arithmetic.md
 */

#include "kernel_types.cuh"

#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <cuda_runtime.h>

class BVHBuilder {
public:
    std::vector<BVHNode> nodes;
    BVHNode* d_nodes;
    int nodeCount;

    BVHBuilder() : d_nodes(nullptr), nodeCount(0) {}

    ~BVHBuilder() {
        if (d_nodes) cudaFree(d_nodes);
    }

    void build(const std::vector<Triangle>& triangles) {
        std::vector<int> indices(triangles.size());
        std::iota(indices.begin(), indices.end(), 0);

        std::vector<float3> centroids(triangles.size());
        for (size_t i = 0; i < triangles.size(); ++i) {
            centroids[i] = make_float3(
                (triangles[i].v0.x + triangles[i].v1.x + triangles[i].v2.x) / 3.0f,
                (triangles[i].v0.y + triangles[i].v1.y + triangles[i].v2.y) / 3.0f,
                (triangles[i].v0.z + triangles[i].v1.z + triangles[i].v2.z) / 3.0f);
        }

        nodes.clear();
        nodeCount = 0;
        buildRecursive(indices, triangles, centroids, 0, 0);
        nodeCount = static_cast<int>(nodes.size());

        uploadToGPU();
    }

private:
    static float3 computeAABBMin(const std::vector<int>& indices, const std::vector<Triangle>& tris) {
        float3 m = make_float3(1e30f, 1e30f, 1e30f);
        for (int idx : indices) {
            const auto& t = tris[idx];
            m.x = std::min(m.x, std::min({t.v0.x, t.v1.x, t.v2.x}));
            m.y = std::min(m.y, std::min({t.v0.y, t.v1.y, t.v2.y}));
            m.z = std::min(m.z, std::min({t.v0.z, t.v1.z, t.v2.z}));
        }
        return m;
    }

    static float3 computeAABBMax(const std::vector<int>& indices, const std::vector<Triangle>& tris) {
        float3 m = make_float3(-1e30f, -1e30f, -1e30f);
        for (int idx : indices) {
            const auto& t = tris[idx];
            m.x = std::max(m.x, std::max({t.v0.x, t.v1.x, t.v2.x}));
            m.y = std::max(m.y, std::max({t.v0.y, t.v1.y, t.v2.y}));
            m.z = std::max(m.z, std::max({t.v0.z, t.v1.z, t.v2.z}));
        }
        return m;
    }

    void buildRecursive(std::vector<int>& indices, const std::vector<Triangle>& tris,
                        const std::vector<float3>& centroids, int depth, int /*parentIdx*/) {
        BVHNode node;
        node.aabbMin = computeAABBMin(indices, tris);
        node.aabbMax = computeAABBMax(indices, tris);
        node.triCount = 0;
        node.leftChildOrTriOffset = 0;

        if (indices.size() <= 2 || depth > 32) {
            node.triCount = static_cast<int>(indices.size());
            // For a leaf, leftChildOrTriOffset is the index into the global triangle array.
            // We store the first index from the leaf's bucket; caller must keep triangles
            // contiguous (current Cornell builder satisfies this by construction).
            node.leftChildOrTriOffset = indices.empty() ? 0 : indices.front();
            nodes.push_back(node);
            return;
        }

        const int BINS = 12;
        const float3 extent = make_float3(
            node.aabbMax.x - node.aabbMin.x,
            node.aabbMax.y - node.aabbMin.y,
            node.aabbMax.z - node.aabbMin.z);

        float maxExtent = std::max({extent.x, extent.y, extent.z});
        int axis = 0;
        if (maxExtent == extent.y) axis = 1;
        else if (maxExtent == extent.z) axis = 2;

        std::vector<std::vector<int>> bins(BINS);
        const float axisMin = (axis == 0) ? node.aabbMin.x : (axis == 1) ? node.aabbMin.y : node.aabbMin.z;
        for (int idx : indices) {
            const float c = (axis == 0) ? centroids[idx].x : (axis == 1) ? centroids[idx].y : centroids[idx].z;
            int binIdx = static_cast<int>((c - axisMin) / std::max(maxExtent, 1e-6f) * (BINS - 1));
            binIdx = std::clamp(binIdx, 0, BINS - 1);
            bins[binIdx].push_back(idx);
        }

        float bestCost = 1e30f;
        int bestSplit = -1;
        for (int i = 1; i < BINS; ++i) {
            std::vector<int> leftBin, rightBin;
            for (int j = 0; j < i; ++j) leftBin.insert(leftBin.end(), bins[j].begin(), bins[j].end());
            for (int j = i; j < BINS; ++j) rightBin.insert(rightBin.end(), bins[j].begin(), bins[j].end());
            if (leftBin.empty() || rightBin.empty()) continue;

            const float3 lmn = computeAABBMin(leftBin,  tris), lmx = computeAABBMax(leftBin,  tris);
            const float3 rmn = computeAABBMin(rightBin, tris), rmx = computeAABBMax(rightBin, tris);
            const float la = (lmx.x - lmn.x) * (lmx.y - lmn.y) * (lmx.z - lmn.z);
            const float ra = (rmx.x - rmn.x) * (rmx.y - rmn.y) * (rmx.z - rmn.z);
            const float cost = la * leftBin.size() + ra * rightBin.size();
            if (cost < bestCost) { bestCost = cost; bestSplit = i; }
        }

        if (bestSplit == -1) {
            node.triCount = static_cast<int>(indices.size());
            node.leftChildOrTriOffset = indices.empty() ? 0 : indices.front();
            nodes.push_back(node);
            return;
        }

        std::vector<int> leftIndices, rightIndices;
        for (int j = 0; j < bestSplit; ++j) leftIndices.insert(leftIndices.end(), bins[j].begin(), bins[j].end());
        for (int j = bestSplit; j < BINS; ++j) rightIndices.insert(rightIndices.end(), bins[j].begin(), bins[j].end());

        // Reserve slot for THIS internal node first, then build children.
        const int selfIdx = static_cast<int>(nodes.size());
        nodes.push_back(node);

        const int leftChildIdx = static_cast<int>(nodes.size());
        buildRecursive(leftIndices,  tris, centroids, depth + 1, selfIdx);
        buildRecursive(rightIndices, tris, centroids, depth + 1, selfIdx);

        nodes[selfIdx].leftChildOrTriOffset = leftChildIdx;
        // right child is implicitly leftChildIdx + 1 (depth-first layout); the
        // kernel stack-pushes left+0 and left+1 explicitly.
    }

    void uploadToGPU() {
        if (!nodes.empty()) {
            cudaMalloc(&d_nodes, nodes.size() * sizeof(BVHNode));
            cudaMemcpy(d_nodes, nodes.data(),
                       nodes.size() * sizeof(BVHNode), cudaMemcpyHostToDevice);
        }
    }
};
