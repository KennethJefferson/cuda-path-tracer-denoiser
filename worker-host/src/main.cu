// path: worker-host/src/main.cu
/*
 * pathtrace CLI entry point.
 *
 * Bundles scene.cpp, bvh.cpp, and renderer.cu into a single CUDA translation
 * unit via #include so that we don't need a header/impl split for one-binary
 * usage. CMakeLists.txt lists ONLY main.cu + display_kernels.cu + window.cpp
 * + the worker-kernels/*.cu — scene.cpp/bvh.cpp/renderer.cu are NOT separately
 * compiled; main.cu pulls them in.
 *
 * Subcommands (parsed from argv):
 *   pathtrace --scene cornell --spp 8 --output out.ppm
 *   pathtrace --bench-fps     --width 1280 --height 720 --spp 4 --warmup 5 --iters 10
 *   pathtrace --bench-quality --width 1280 --height 720 --spp 8 --ref-spp 1024
 *
 * Bench subcommands emit JSON to stdout consumed by worker-bench/*.py.
 *
 * Vault citations:
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/frameworks/Software raytracer.md
 */

// Pull in all host implementations as a single TU.
#include "scene.cpp"
#include "bvh.cpp"
#include "renderer.cu"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void writePPM(const std::string& path, const std::vector<float>& rgb, int w, int h) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    for (int i = 0; i < w * h; ++i) {
        auto clamp01 = [](float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); };
        const float r = std::pow(clamp01(rgb[i * 3 + 0]), 1.0f / 2.2f);
        const float g = std::pow(clamp01(rgb[i * 3 + 1]), 1.0f / 2.2f);
        const float b = std::pow(clamp01(rgb[i * 3 + 2]), 1.0f / 2.2f);
        unsigned char rgb_u8[3] = {
            static_cast<unsigned char>(r * 255.0f),
            static_cast<unsigned char>(g * 255.0f),
            static_cast<unsigned char>(b * 255.0f),
        };
        f.write(reinterpret_cast<const char*>(rgb_u8), 3);
    }
}

static const char* argValue(int argc, char** argv, const char* name, const char* defv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    }
    return defv;
}

static bool argFlag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}

static double timeRenderCallSeconds(Renderer& r, int spp, float* d_out_rgb) {
    cudaDeviceSynchronize();
    auto t0 = std::chrono::high_resolution_clock::now();
    r.renderFrame(spp, d_out_rgb);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char** argv) {
    const int w = std::atoi(argValue(argc, argv, "--width",  "1280"));
    const int h = std::atoi(argValue(argc, argv, "--height", "720"));
    const int spp = std::atoi(argValue(argc, argv, "--spp", "8"));

    // Build scene + BVH.
    Scene scene;
    scene.loadCornellBox();
    BVHBuilder bvh;
    bvh.build(scene.triangles);

    // Construct renderer; allocate device output.
    Renderer renderer;
    renderer.init(w, h, scene.d_triangles, scene.triangleCount,
                  scene.d_lights, scene.lightCount,
                  bvh.d_nodes, bvh.nodeCount);

    float* d_out = nullptr;
    cudaMalloc(&d_out, w * h * 3 * sizeof(float));
    cudaMemset(d_out, 0, w * h * 3 * sizeof(float));

    if (argFlag(argc, argv, "--bench-fps")) {
        const int warmup = std::atoi(argValue(argc, argv, "--warmup", "5"));
        const int iters  = std::atoi(argValue(argc, argv, "--iters",  "10"));
        for (int i = 0; i < warmup; ++i) renderer.renderFrame(spp, d_out);
        std::vector<double> times;
        times.reserve(iters);
        for (int i = 0; i < iters; ++i) times.push_back(timeRenderCallSeconds(renderer, spp, d_out));
        std::sort(times.begin(), times.end());
        const double median = times[times.size() / 2];
        const double p95    = times[static_cast<size_t>(0.95 * (times.size() - 1))];
        std::printf("{\"device\":\"T1200\",\"width\":%d,\"height\":%d,\"spp\":%d,\"warmup\":%d,\"iters\":%d,"
                    "\"median_ms\":%.3f,\"p95_ms\":%.3f,\"fps_median\":%.3f}\n",
                    w, h, spp, warmup, iters, median * 1000.0, p95 * 1000.0,
                    median > 0.0 ? 1.0 / median : 0.0);
        cudaFree(d_out);
        return 0;
    }

    if (argFlag(argc, argv, "--bench-quality")) {
        const int refSpp = std::atoi(argValue(argc, argv, "--ref-spp", "1024"));
        // Render at low spp, then at ref spp; compute PSNR on host.
        std::vector<float> lo(w * h * 3), hi(w * h * 3);
        renderer.renderFrame(spp, d_out);
        cudaMemcpy(lo.data(), d_out, lo.size() * sizeof(float), cudaMemcpyDeviceToHost);
        renderer.renderFrame(refSpp, d_out);
        cudaMemcpy(hi.data(), d_out, hi.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double mse = 0.0;
        for (size_t i = 0; i < lo.size(); ++i) {
            const double e = static_cast<double>(lo[i]) - static_cast<double>(hi[i]);
            mse += e * e;
        }
        mse /= static_cast<double>(lo.size());
        const double psnr = (mse > 0.0) ? 10.0 * std::log10(1.0 / mse) : 99.0;
        std::printf("{\"spp\":%d,\"ref_spp\":%d,\"mse\":%.6e,\"psnr_db\":%.3f}\n", spp, refSpp, mse, psnr);
        cudaFree(d_out);
        return 0;
    }

    // Default: render once and write PPM.
    renderer.renderFrame(spp, d_out);
    const std::string outPath = argValue(argc, argv, "--output", "out.ppm");
    std::vector<float> host(w * h * 3);
    cudaMemcpy(host.data(), d_out, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
    writePPM(outPath, host, w, h);
    std::printf("{\"output\":\"%s\",\"width\":%d,\"height\":%d,\"spp\":%d}\n", outPath.c_str(), w, h, spp);
    cudaFree(d_out);
    return 0;
}
