// path: worker-host/src/display_kernels.cu
/*
 * Display-side CUDA kernels: float RGB -> uchar RGBA conversion with gamma.
 * Lives in a .cu file because C++ host compilers reject <<<>>> launch syntax.
 * Exposed via extern "C" launchFloatToUchar() so window.cpp can call it as a
 * normal function.
 */

#include <cuda_runtime.h>
#include <cmath>

__global__ static void k_floatRgbToUcharRgba(const float* in_rgb, uchar4* out_rgba, int count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float r = in_rgb[idx * 3 + 0];
    float g = in_rgb[idx * 3 + 1];
    float b = in_rgb[idx * 3 + 2];
    // Clamp
    r = fminf(fmaxf(r, 0.0f), 1.0f);
    g = fminf(fmaxf(g, 0.0f), 1.0f);
    b = fminf(fmaxf(b, 0.0f), 1.0f);
    // Gamma 2.2
    r = powf(r, 1.0f / 2.2f);
    g = powf(g, 1.0f / 2.2f);
    b = powf(b, 1.0f / 2.2f);
    out_rgba[idx] = make_uchar4(
        static_cast<unsigned char>(r * 255.0f),
        static_cast<unsigned char>(g * 255.0f),
        static_cast<unsigned char>(b * 255.0f),
        255);
}

extern "C" void launchFloatToUchar(const float* d_in_rgb, uchar4* d_out_rgba, int count, cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid((count + block.x - 1) / block.x);
    k_floatRgbToUcharRgba<<<grid, block, 0, stream>>>(d_in_rgb, d_out_rgba, count);
}
