<!-- path: worker-bench/results.md -->
# Benchmark Results Synthesis

This document synthesizes all benchmark outcomes for the wavefront path tracer on NVIDIA T1200 Turing constraints.

## Methodology
- All benchmarks use the Cornell Box scene at 1280x720 resolution.
- GPU synchronization is enforced around timed regions.
- Warmup (≥5 iterations) and measurement (≥10 iterations) are performed for all benchmarks.
- PSNR is computed against a 1024 spp ground truth.
- Results are median + p95 unless otherwise noted.