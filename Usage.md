# Usage

## How to use this Claude Code Application

### Prerequisites

- CUDA Toolkit **≥ 11.0** (sm_75 support). The local environment used at first-commit time has CUDA 7.5 only, so the project ships as static review without an on-device run.
- CMake ≥ 3.20
- C++17-capable compiler (MSVC 2022 or g++ 9+)
- Python 3.10+ for the bench harness
- SDL2 (optional — interactive window only)

### Step-by-step

1. **Build the CUDA binary**
   ```bash
   cd worker-host
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release
   ```
   On Windows MSVC the binary lands at `build/Release/pathtrace.exe`. On Linux/g++ it's `build/pathtrace`.

2. **Render a Cornell box image**
   ```bash
   ./pathtrace --scene cornell --spp 8 --output cornell.ppm
   ```
   Outputs a P6 PPM file at the resolution given by `--width`/`--height` (defaults 1280×720).

3. **Run the FPS benchmark**
   ```bash
   python worker-bench/bench_fps.py --spp 1 2 4 8 --width 1280 --height 720
   ```
   Spawns the `pathtrace` CLI in `--bench-fps` mode per spp value, parses the JSON output, prints a markdown table, and appends the same to `worker-bench/results.md`.

4. **Run the quality benchmark**
   ```bash
   python worker-bench/quality_vs_spp.py --spp 1 2 4 8 16 32 --ref-spp 1024
   ```
   Renders at each spp + at the reference spp, computes MSE/PSNR.

### Examples

```bash
# Full pipeline: build, render at default config, benchmark.
cd worker-host && cmake -S . -B build && cmake --build build --config Release
PATHTRACE_BIN=$(pwd)/build/Release/pathtrace.exe
python ../worker-bench/bench_fps.py
python ../worker-bench/quality_vs_spp.py
```

The bench scripts respect `$PATHTRACE_BIN` if set; otherwise they search common locations under `worker-host/build/`.

### Troubleshooting

- **`gemini-3-pro: 404`** — Old toolchain doesn't recognize sm_75. Install CUDA ≥ 11.0.
- **`undefined reference to main`** — Make sure `src/main.cu` is in your build (CMakeLists.txt should list it under `HOST_CUDA_TUS`).
- **`cmake: command not found`** — Install CMake separately or use Visual Studio's "Desktop development with C++" workload (includes cmake).
- **`SDL2 not found`** — Optional. CMake skips `window.cpp` when SDL2 isn't available; the bench harness doesn't need it.
- **Bench script can't find binary** — Set `PATHTRACE_BIN=/path/to/pathtrace` and rerun.
- **Output is black** — Most likely the CNN denoiser is randomly initialized and the skip-blend pulls the raw accumulator. Render with `--spp 1024` for a noisy-but-correct reference.

### Limitations

See README.md "Known remaining limitations" — Disney BRDF not yet implemented, ReSTIR spatial neighbor lookup uses linear offsets, temporal reprojection hardcodes width=1280, denoiser has no trained weights.
