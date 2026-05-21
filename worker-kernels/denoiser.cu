/*
CUDA two-layer CNN denoiser forward pass.

Target: NVIDIA T1200 / Turing TU117 / sm_75.
Resource notes: layer 1 uses an 18x18x9 shared-memory tile for 16x16 output
blocks, about 11.7 KB per block. Layer 2 reads hidden features directly to avoid
large 16-channel halo shared-memory pressure. Accumulation is fp32 with standard
CUDA SIMT convolution.

Vault citations:
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/patterns/Ping-pong between two textures to chain GPU image-processing passes.md
- E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
*/

#include <cuda_runtime.h>
#include <math_constants.h>

static constexpr int kInChannels = 9;
static constexpr int kHiddenChannels = 16;
static constexpr int kOutChannels = 3;
static constexpr int kTile = 16;

static __device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return min(max(v, lo), hi);
}

static __device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void k_denoise_l1(
    float* in_features, float* hidden, float* weights, float* biases, int width, int height) {
    __shared__ float tile[(kTile + 2) * (kTile + 2) * kInChannels];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int x = blockIdx.x * kTile + tx;
    const int y = blockIdx.y * kTile + ty;
    const int sharedW = kTile + 2;

    for (int linear = ty * blockDim.x + tx; linear < sharedW * sharedW * kInChannels; linear += blockDim.x * blockDim.y) {
        const int c = linear % kInChannels;
        const int p = linear / kInChannels;
        const int sx = p % sharedW;
        const int sy = p / sharedW;
        const int gx = clampi(blockIdx.x * kTile + sx - 1, 0, width - 1);
        const int gy = clampi(blockIdx.y * kTile + sy - 1, 0, height - 1);
        tile[linear] = __ldg(&in_features[(gy * width + gx) * kInChannels + c]);
    }
    __syncthreads();

    if (x >= width || y >= height) {
        return;
    }

    for (int oc = 0; oc < kHiddenChannels; ++oc) {
        float acc = __ldg(&biases[oc]);
        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                const int base = ((ty + ky) * sharedW + (tx + kx)) * kInChannels;
                for (int ic = 0; ic < kInChannels; ++ic) {
                    const int widx = (((oc * kInChannels + ic) * 3 + ky) * 3 + kx);
                    acc = fmaf(tile[base + ic], __ldg(&weights[widx]), acc);
                }
            }
        }
        hidden[((y * width + x) * kHiddenChannels) + oc] = fmaxf(acc, 0.0f);
    }
}

extern "C" __global__ void k_denoise_l2(
    float* hidden, float* in_rgb, float* out_rgb, float* weights, float* biases, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const int pixel = y * width + x;
    for (int oc = 0; oc < kOutChannels; ++oc) {
        float acc = __ldg(&biases[oc]);
        for (int ky = -1; ky <= 1; ++ky) {
            const int gy = clampi(y + ky, 0, height - 1);
            for (int kx = -1; kx <= 1; ++kx) {
                const int gx = clampi(x + kx, 0, width - 1);
                const int hbase = (gy * width + gx) * kHiddenChannels;
                for (int ic = 0; ic < kHiddenChannels; ++ic) {
                    const int widx = (((oc * kHiddenChannels + ic) * 3 + (ky + 1)) * 3 + (kx + 1));
                    acc = fmaf(__ldg(&hidden[hbase + ic]), __ldg(&weights[widx]), acc);
                }
            }
        }
        const float cnn = sigmoid(acc);
        const float raw = __ldg(&in_rgb[pixel * 3 + oc]);
        out_rgb[pixel * 3 + oc] = fminf(fmaxf(0.72f * cnn + 0.28f * raw, 0.0f), 1.0f);
    }
}
