# ccg_app_cuda_RestirPathTracer

CUDA wavefront path tracer with **ReSTIR direct-illumination** (Bitterli 2020) and a small 2-layer CNN denoiser, targeting **NVIDIA T1200 Laptop (Turing TU117, sm_75, 4 GB VRAM)**. Software BVH traversal, pure SIMT CUDA cores — no RT cores, no Tensor Cores.

This is project 8 of a 10-project GPU production-test orchestrated via `/team-workflow` (gemini-3.1-pro-preview lead + codex-light worker-kernels + owl-alpha docs/validator + laguna-m1/mistral workers + gemini synth).

## Status

**Build status:** Code compiles in principle with **CUDA 11+ toolkit** (≥ sm_75 support). Author's local environment has only CUDA 7.5 installed — actual on-T1200 runtime testing not performed. See "Build prerequisites" below.

**Validator score:** 7.1/10 (revise) — owl-alpha validator pass on the un-fixed first draft.
**Post-review code state:** all 10 confirmed blockers from the deep codex review have been addressed. See "What was fixed" below.

## Architecture

See `ARCHITECTURE.md`, `RESTIR_MATH.md`, `index.html`, `path_lifecycle.html` for the full design treatment.

In short:

- **Wavefront kernel pipeline:** `raygen → intersect → restir_initial → restir_spatial → restir_temporal → shade` (loop, depth-bounded to 4). Each kernel reads/writes SOA queues, max coalescing.
- **Software BVH:** SAH binning (12 bins), built on CPU at startup, traversed with a 32-entry register stack.
- **ReSTIR DI:** initial-candidate generation + spatial reuse + temporal reuse with bias-corrected weighting.
- **CNN denoiser:** 9 input channels → 16 hidden (3×3 conv + ReLU) → 3 output (3×3 conv + sigmoid + skip-blend with raw). Tiny model, runs inline each frame.

## File layout

```
worker-kernels/           # CUDA kernels (compiled as separate TUs and linked)
  kernel_types.cuh        # canonical struct layouts (shared with host)
  raygen.cu               # primary camera-ray emission
  intersect.cu            # BVH traversal + triangle test
  shade.cu                # Lambertian shading + Russian-roulette continuation
  restir_initial.cu       # initial light-candidate reservoirs
  restir_spatial.cu       # spatial reservoir reuse over neighbors
  restir_temporal.cu      # temporal reservoir reprojection
  denoiser.cu             # 2-layer CNN forward pass

worker-host/
  src/
    main.cu               # CLI entry — bundles scene.cpp/bvh.cpp/renderer.cu
    scene.cpp             # Cornell-box geometry + light source (consistent winding)
    bvh.cpp               # SAH BVH builder
    renderer.cu           # frame loop + kernel dispatch + denoiser orchestration
    window.cpp            # SDL2 window (optional — bench path doesn't need it)
    display_kernels.cu    # float-RGB → uchar-RGBA conversion (gamma-corrected)
  CMakeLists.txt          # build config — pulls everything into one executable
  python/
    train_denoiser.py     # offline CNN training (not exercised in bench path)

worker-bench/
  bench_fps.py            # FPS at multiple spp values (subprocess pattern)
  quality_vs_spp.py       # PSNR vs reference (1024 spp) at multiple spp
  denoiser_ablation.py    # placeholder — requires --no-denoiser CLI flag
  results.md              # appended by each bench run

lead/                     # design spec + file plan (read first)
validator/                # owl-alpha scorecard.json
synth/                    # gemini synthesizer decision.json
```

## Build prerequisites

- CUDA Toolkit ≥ 11.0 (for sm_75 support) — author's local CUDA 7.5 is **insufficient**
- CMake ≥ 3.20
- C++17-capable compiler (MSVC 2022 or g++ 9+)
- SDL2 (optional; only for the interactive window)
- Python 3.10+ (for bench scripts and offline training)

## Build

```bash
cd worker-host
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
# Binary lands at build/Release/pathtrace.exe (Windows MSVC) or build/pathtrace.
```

## Run

```bash
# Render a single PPM
./pathtrace --scene cornell --spp 8 --output cornell.ppm

# FPS benchmark
python worker-bench/bench_fps.py --spp 1 2 4 8

# Quality vs reference
python worker-bench/quality_vs_spp.py --spp 1 2 4 8 16 32 --ref-spp 1024
```

## What was fixed in code review

Codex (high-effort) review found **10 confirmed blockers** that the validator missed. All fixed in this revision:

1. **CMakeLists.txt** did not include `.cu` files in `add_executable` → none would compile. **Fixed:** all 7 worker kernels + 2 host CUDA TUs now in the source list.
2. **`renderer.cpp` forward-declared kernels with wrong signatures** (scalar pointers vs SOA structs). **Fixed:** renamed to `renderer.cu`, forward decls now use canonical `RayQueue`/`HitQueue` from `kernel_types.cuh`.
3. **Struct ABI corruption:** `BVHNode` had `padding[8]` on the host (64 B) but no padding in the kernel (32 B). `Triangle` had per-vertex normals on host but not in kernel. **Fixed:** new `kernel_types.cuh` is the single source of truth; `static_assert`s guard against drift.
4. **CUDA `<<<>>>` launch syntax in `.cpp` files** (renderer.cpp, window.cpp) → C++ compiler rejects. **Fixed:** renamed `renderer.cpp` → `renderer.cu`; extracted `convertAndCopy` kernel to `display_kernels.cu` with extern "C" wrapper.
5. **`activeCount` device pointers modeled as host integers** → kernels would dereference host stack addresses (illegal memory access). **Fixed:** allocated via `cudaMalloc`, read back via `cudaMemcpy` for early-exit branches.
6. **`scene.cpp` used `float3` arithmetic operators** (`+`, `-`, `*`) that don't exist on host C++. **Fixed:** explicit `vAdd`/`vSub`/`vScale` helpers.
7. **`runDenoiser(d_accum, ...)`** passed `float3*` where `float*` was expected. **Fixed:** explicit `reinterpret_cast<float*>(d_accum)` in main render path.
8. **Denoiser read 9 channels from a 6-channel allocation** (3-channel-per-pixel OOB read). **Fixed:** `d_gbuffer` now allocates 9 channels matching `kInChannels`.
9. **No `main()` defined anywhere** → linker would fail. **Fixed:** new `src/main.cu` provides CLI + scene setup + bench modes.
10. **`worker-bench/*.py` imported C++ source files as Python modules** → impossible. **Fixed:** subprocess-based JSON I/O against the built CLI binary.

Non-blocking issues addressed:
- Cornell box wall winding now consistent (all walls have inward-facing normals).
- `k_denoise_l1` launch no longer passes a 64 KB dynamic-shmem argument (the kernel uses static `__shared__`).
- Real `d_velocityBuffer` allocated for temporal reprojection (previously aliased to gbuffer).
- `__pycache__` cleaned and gitignored.
- CMake adds `-maxrregcount=64` to honor the design's register-pressure budget.
- `python_ext` custom target referencing non-existent `setup.py` removed.

## Known remaining limitations

- **Disney BRDF subset not implemented.** `shade.cu` is Lambertian-only (`0.8 * 1/π` reflectance). Adding the GGX specular + Schlick Fresnel is the next correctness improvement.
- **ReSTIR spatial neighbor lookup** uses array-index offsets (`±1, ±16`) rather than true screen-space coordinates. Fix: derive 2D from `pixelIndex` + add `width`/`height` kernel params.
- **`restir_temporal.cu` reprojection** uses 1280 as a hardcoded stride — fine for default resolution, wrong for other widths.
- **Denoiser is randomly initialized.** `train_denoiser.py` exists but no captured frame-pair dataset; for a real run you'd render `(noisy, clean)` pairs offline and train.
- **OpenGL interop window** (`window.cpp`) does not load GL extensions (no GLEW). The bench harness doesn't use the window so this is non-blocking for headless work.
- **No on-device validation performed.** Author's local toolchain is CUDA 7.5; the project ships as static review only.

## License

MIT. See `LICENSE`.

## References

- Bitterli et al., "Spatiotemporal reservoir resampling for real-time ray tracing with dynamic direct lighting", SIGGRAPH 2020.
- Disney BRDF: Burley, "Physically-Based Shading at Disney", SIGGRAPH 2012.
- Karpathy graphics + math vault: `E:/Workspace.Dev.Notes/OBSIDIAN/Claude/Karpathy.Dev.Graphics/`.
