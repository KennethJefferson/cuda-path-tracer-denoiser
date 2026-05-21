
# ReSTIR DI — Mathematical Foundations

## 1. Introduction

**Reservoir-based Spatio-Temporal Importance Resampling (ReSTIR)** is a family of algorithms that reuse and combine light-path samples across pixels and frames to dramatically reduce variance in direct illumination. This document derives the mathematical foundations of ReSTIR DI (Direct Illumination), explains the reservoir data structure, and details the unbiasedness guarantees that make ReSTIR a rigorous Monte Carlo estimator rather than a heuristic filter.

The implementation targets the NVIDIA T1200 (sm_75), so all computations run on CUDA SIMT cores without hardware acceleration. The mathematical derivations here inform the CUDA kernels in `restir_initial.cu`, `restir_spatial.cu`, and `restir_temporal.cu`.

## 2. The Direct Illumination Integral

The rendering equation for direct illumination at a surface point **x** with outgoing direction **ω_o** is:
L_o(x, ω_o) = ∫_Ω f_r(x, ω_i, ω_o) L_direct(x, ω_i) |cos θ_i| dω_i
Where:
- `f_r(x, ω_i, ω_o)` is the BRDF (Bidirectional Reflectance Distribution Function)
- `L_direct(x, ω_i)` is the direct light arriving from direction **ω_i**
- `|cos θ_i|` is the cosine foreshortening term
- `Ω` is the hemisphere of incoming directions

For area-light sampling, we change variables from the hemisphere to the light source surface `A_light`:
L_o(x, ω_o) = ∫_A f_r(x, ω_i, ω_o) L_e(y) G(x ↔ y) V(x ↔ y) / ||y - x||² dA(y)
Where:
- `y` is a point on the light source
- `L_e(y)` is the emitted radiance
- `G(x ↔ y) = |cos θ_x| · |cos θ_y| / ||y - x||²` is the geometry term
- `V(x ↔ y)` is the binary visibility function (1 if unoccluded, 0 otherwise)

This integral is high-dimensional and expensive to evaluate analytically. Monte Carlo integration estimates it by drawing random samples and averaging.

## 3. Monte Carlo Integration & Importance Sampling

### 3.1 Basic Monte Carlo Estimator

Given a random variable `y` drawn from probability density function `p(y)`:
(1/N) Σ_{i=1}^{N} f(y_i) / p(y_i)  →  ∫ f(y) dy   as N → ∞
The variance of this estimator depends on how well `p(y)` matches `f(y)`. If `p(y) ∝ f(y)`, variance is zero (perfect importance sampling). In practice, we can only approximate this.

### 3.2 Multiple Importance Sampling (MIS)

When we have multiple sampling strategies (e.g., BRDF sampling, light sampling), MIS combines them to reduce variance. The balance heuristic assigns weights:
w_s(y) = p_s(y) / Σ_k p_k(y)
The MIS estimator is:
F = Σ_s (1/N_s) Σ_{i=1}^{N_s} w_s(y_{s,i}) · f(y_{s,i}) / p_s(y_{s,i})
This is unbiased as long as the support of the combined PDF covers the support of `f`.

## 4. Resampling Importance Sampling (RIS)

### 4.1 The RIS Framework

RIS, introduced by Talbot et al. (2005), allows us to draw `M` candidate samples from an arbitrary proposal distribution and select one with probability proportional to its contribution. The key insight: we can generate many candidates cheaply and select the best one, producing a single high-quality sample.

**Algorithm:**
1. Draw `M` candidate samples `y_1, ..., y_M` from proposal PDF `p(y)`.
2. Compute weights: `w_i = f(y_i) / p(y_i)`.
3. Select sample `y_j` with probability `P_j = w_j / Σ w_i`.
4. The unbiased estimator is: `F_RIS = (1/M) · (Σ w_i) / f̂(y_j) · f(y_j)`

Where `f̂(y_j)` is the **target function** evaluated at the selected sample. The term `(Σ w_i) / f̂(y_j)` is the **unbiased contribution weight** `W`.

### 4.2 The Reservoir Data Structure

A reservoir compactly stores the state of the RIS algorithm:
struct Reservoir {
    int lightIndex;   // Index of the selected sample y_j
    float weightSum;  // Σ w_i (sum of all candidate weights)
    float W;          // Unbiased contribution weight = weightSum / (M × p_hat(y_j))
    int M;            // Total number of candidates seen
};
The reservoir supports **online updates**: when a new candidate arrives, we can update the reservoir in O(1) time without storing all candidates. This is crucial for GPU memory efficiency.

**Update rule for a new candidate `y_new` with weight `w_new`:**
weightSum += w_new
r = random_uniform(0, 1)
if r < w_new / weightSum:
    lightIndex = new_sample_index
W = weightSum / (M × p_hat(selected_sample))
M += 1
### 4.3 Unbiasedness Proof

The RIS estimator `F_RIS = W · f(y_j)` is unbiased because:
E[F_RIS] = E[W · f(y_j)]
         = E[ (Σ w_i) / (M × p_hat(y_j)) · f(y_j) ]
         = E[ (1/M) Σ_{i=1}^{M} f(y_i)/p(y_i) / p_hat(y_j) · f(y_j) ]
When `p_hat = f` (the target function equals the integrand), this simplifies to:
E[F_RIS] = E[ (1/M) Σ_{i=1}^{M} f(y_i) ] = ∫ f(y) dy
The proof relies on the fact that the selection probability is proportional to the weight, and the contribution weight `W` corrects for the bias introduced by selecting only one sample from `M` candidates.

## 5. ReSTIR: Combining RIS with Spatio-Temporal Reuse

### 5.1 Initial Sampling (Per-Pixel)

In the initial sampling stage (`restir_initial.cu`), each pixel independently generates a reservoir by:
1. Sampling `M` light candidates (typically `M = 32`).
2. For each candidate, computing the target function `f̂(y) = f_r · L_e · G · V`.
3. Building the reservoir via online RIS updates.

The proposal PDF `p(y)` is typically uniform over the light source area. The target function `f̂` includes the full BRDF, emitted radiance, geometry term, and visibility.

### 5.2 Spatial Reuse

Spatial reuse (`restir_spatial.cu`) shares reservoirs between neighboring pixels. The key insight: if two pixels hit similar surface points, their optimal light samples are likely similar.

**Algorithm for pixel `x` with neighbor `x_n`:**
1. Read neighbor's reservoir `R_n`.
2. Compute the **MIS weight** for combining: `z_n = p_hat_n(y_n) · M_n · W_n`, where `y_n` is the neighbor's selected sample.
3. Evaluate `p_hat_x(y_n)` — the target function of the neighbor's sample from the current pixel's perspective.
4. If `p_hat_x(y_n)` is near zero (different surface orientation, occluded), reject the neighbor's sample.
5. Combine the neighbor's reservoir into the current pixel's reservoir using the updated weight.

The combined estimator remains unbiased because each reservoir is an unbiased estimator, and the combination is a weighted average of unbiased estimators.

**Visibility correction** is critical: the neighbor's selected light sample must be visible from the current pixel's hit point. We cast a shadow ray to verify visibility. If occluded, the sample's contribution is zeroed.

### 5.3 Temporal Reuse

Temporal reuse (`restir_temporal.cu`) reuses reservoirs from the **previous frame**:

1. **Reprojection:** Use the velocity buffer to find the previous-frame pixel corresponding to the current hit point.
2. **Reservoir combination:** Combine the previous frame's reservoir with the current frame's reservoir.
3. **M clamping:** Limit the effective `M` of the combined reservoir (e.g., `M_clamped = min(M_curr + M_prev, 20)`) to prevent stale data from dominating.

The unbiased contribution weight is adjusted:
W_combined = weightSum_combined / (M_clamped × p_hat(y_selected))
### 5.4 Bias from Reuse

Spatial and temporal reuse introduce **bias** because:
- Neighbors may have different visibility (mitigated by visibility correction).
- Temporal reuse may reference occluded or disoccluded regions.
- The MIS weights assume independence between reservoirs.

In practice, the bias is negligible when:
- Spatial radius is small (5–30 pixels).
- Temporal `M` is clamped aggressively.
- Visibility correction is applied rigorously.

The result is a **biased but consistent** estimator: as the number of samples increases, the bias vanishes.

## 6. The Target Function

The choice of target function `f̂` is critical for ReSTIR's effectiveness. We use:
f̂(y) = f_r(x, ω_i, ω_o) · L_e(y) · G(x ↔ y) · V(x ↔ y)
This is the **full integrand** of the direct illumination integral. By setting the target function equal to the integrand, the PDF `p_hat` in the denominator of `W` cancels the integrand in the numerator, making `W` a simple scaling factor.

In practice, we often use a **simplified target function** (e.g., just the luminance of the BRDF × light product) to reduce variance in the reservoir selection, at the cost of slightly higher variance in the final estimate.

## 7. Pseudocode: Full ReSTIR DI Algorithm
For each pixel x:
    // === INITIAL SAMPLING ===
    R = empty reservoir
    for m = 1 to M:
        y = sample_light_candidate()
        p = PDF(y)
        f_hat = evaluate_target(x, y)  // BRDF * Light * Geometry * Visibility
        w = f_hat / p
        R.update(y, w)
    
    // === SPATIAL REUSE ===
    for each neighbor n in spatial_neighbors(x):
        R_n = reservoir[n]
        y_n = R_n.selected_sample
        f_hat_x = evaluate_target(x, y_n)  // Re-evaluate from x's perspective
        if f_hat_x > 0:  // Visibility/orientation check
            R.combine(R_n, f_hat_x)
    
    // === TEMPORAL REUSE ===
    x_prev = reproject(x, velocity_buffer)
    R_prev = prev_frame_reservoir[x_prev]
    R.combine(R_prev, evaluate_target(x, R_prev.selected_sample))
    R.M = clamp(R.M, M_max)
    R.recompute_W()
    
    // === FINAL ESTIMATE ===
    y_final = R.selected_sample
    contribution = R.W * evaluate_target(x, y_final)
    L_o[x] += contribution
## 8. Numerical Considerations for T1200

On the NVIDIA T1200 (sm_75), we must be careful about:

1. **FP32 precision:** The `weightSum` accumulator in the reservoir can grow large with many candidates. We use Kahan summation or periodic renormalization to prevent precision loss.

2. **Division by zero:** When `p_hat(y_j) = 0` (e.g., the selected sample is occluded), `W` becomes infinite. We guard against this by checking `p_hat > epsilon` before computing `W`.

3. **RNG quality:** Each reservoir update requires a uniform random number. We use **PCG32** (Permuted Congruential Generator) which has a small state (64 bits) and high throughput, critical for the T1200's limited register file.

4. **Atomic operations:** When combining reservoirs from neighbors, we use `atomicAdd` for `weightSum` and `atomicMax` for `M` to handle concurrent updates safely.

## 9. Summary

ReSTIR DI combines three powerful ideas:
1. **RIS** allows selecting the best light sample from many candidates without storing all of them.
2. **Spatial reuse** shares good light samples between similar pixels.
3. **Temporal reuse** carries good samples forward across frames.

The result is an estimator that achieves near-optimal light sampling with very few samples per pixel, making it ideal for real-time path tracing on constrained hardware like the NVIDIA T1200. The mathematical framework guarantees unbiasedness (for initial sampling) and controlled bias (for spatio-temporal reuse), providing a rigorous foundation for the CUDA implementation.
