## owl-docs
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/ARCHITECTURE.md          Detailed overview of render loop, kernels, and ReSTIR passes.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/RESTIR_MATH.md           Explanation of RIS, reservoir resampling, and bias correction.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/index.html               Generative UI for interactive scene config and ReSTIR visualizer.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/path_lifecycle.html      Interactive visualization of a single ray path through wavefront kernels.

## worker-kernels
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/raygen.cu            Kernel to generate primary camera rays.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/intersect.cu         Kernel for software BVH traversal and intersection testing.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/shade.cu             Kernel evaluating the Disney BRDF and emitting extension rays.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/restir_initial.cu    Kernel for generating initial light candidates into reservoirs.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/restir_spatial.cu    Kernel for spatial resampling of neighboring reservoirs.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/restir_temporal.cu   Kernel for temporal reprojection and reservoir combination.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-kernels/denoiser.cu          Kernel performing forward inference of the small CNN denoiser.

## worker-host
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-host/src/scene.cpp           Loads Cornell-box and manages dynamic light definitions.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-host/src/bvh.cpp             Builds the SAH BVH on CPU at startup.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-host/src/renderer.cpp        Coordinates frame loop, buffer management, and kernel dispatch.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-host/src/window.cpp          Handles SDL2/GLFW window creation and display presentation.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-host/python/train_denoiser.py Offline Python script to train the CNN using captured pairs.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-host/CMakeLists.txt          Build configuration for MSVC, CUDA, and host dependencies.

## worker-bench
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-bench/bench_fps.py           Measures and charts frame rates at 720p for spp ∈ {1,2,4,8}.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-bench/quality_vs_spp.py      Evaluates rendering PSNR against a 1024 spp ground-truth reference.
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-bench/denoiser_ablation.py   Generates a comparative PSNR table (with vs. without denoiser).
- C:/New Folder/CODE/__solutions/cuda-path-tracer-denoiser/worker-bench/results.md             Markdown report synthesizing all benchmark outcomes.
