// path: worker-host/src/window.cpp
/*
 * Window management for CUDA path tracer.
 * Handles SDL2 window creation and display presentation. The float->uchar
 * conversion kernel used to live at the bottom of this file but had to be
 * moved to display_kernels.cu — C++ host compilers reject <<<>>> launch
 * syntax. We call into it via extern "C" launchFloatToUchar.
 *
 * NOTE: OpenGL extension entry points (glGenBuffers etc.) are not loaded by
 * this minimal example. On a real platform you'd use GLEW/GLAD; here we keep
 * the surface for documentation and CUDA/GL interop wiring, but the OpenGL
 * present path is not exercised in the bench harness — the bench renders to a
 * float buffer and reads it back to disk via a separate pathtrace CLI binary.
 *
 * Vault citations:
 * - E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/knowledge/skills/How to chain GPU image-processing passes with ping-pong textures.md
 */

#define SDL_MAIN_HANDLED
#include <SDL2/SDL.h>
#include <cuda_runtime.h>
#include <stdexcept>

extern "C" void launchFloatToUchar(const float* d_in_rgb, uchar4* d_out_rgba, int count, cudaStream_t stream);

class Window {
private:
    SDL_Window* window = nullptr;
    int width = 1280;
    int height = 720;
    bool quit = false;

    // Optional CUDA staging buffer for float->uchar conversion when the
    // application wants to read back to host or copy to an SDL texture.
    uchar4* d_uchar_staging = nullptr;
    int     staging_capacity = 0;

public:
    Window(int w = 1280, int h = 720, const char* title = "CUDA Path Tracer")
        : width(w), height(h) {
        if (SDL_Init(SDL_INIT_VIDEO) < 0) {
            throw std::runtime_error(std::string("SDL_Init failed: ") + SDL_GetError());
        }
        window = SDL_CreateWindow(title,
            SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
            width, height,
            SDL_WINDOW_SHOWN);
        if (!window) {
            throw std::runtime_error(std::string("SDL_CreateWindow failed: ") + SDL_GetError());
        }
    }

    ~Window() {
        if (d_uchar_staging) cudaFree(d_uchar_staging);
        if (window) SDL_DestroyWindow(window);
        SDL_Quit();
    }

    bool processEvents() {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT) { quit = true; return false; }
            if (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE) {
                quit = true; return false;
            }
        }
        return true;
    }

    // Convert a float RGB buffer (3 channels) to uchar RGBA on device. The
    // caller owns the output buffer or can request the cached staging buffer.
    void convertFloatToUchar(const float* d_in_rgb, uchar4* d_out_rgba, int pixelCount) {
        launchFloatToUchar(d_in_rgb, d_out_rgba, pixelCount, /*stream=*/nullptr);
    }

    uchar4* ensureStaging(int pixelCount) {
        if (pixelCount > staging_capacity) {
            if (d_uchar_staging) cudaFree(d_uchar_staging);
            cudaMalloc(&d_uchar_staging, pixelCount * sizeof(uchar4));
            staging_capacity = pixelCount;
        }
        return d_uchar_staging;
    }

    int  getWidth()  const { return width; }
    int  getHeight() const { return height; }
    bool shouldQuit() const { return quit; }
};
