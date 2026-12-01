// Final pipeline contract; the Midterm modules remain usable independently.
#pragma once
#include "common.h"
#include "geometry.h"
#include "matching.h"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace stitching {
inline std::uint64_t hashBytes(const std::uint8_t* bytes, std::size_t count) {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < count; ++i) { hash ^= bytes[i]; hash *= 1099511628211ull; }
    return hash;
}
struct PipelineConfig {
    int version = 0;
    int runs = params::kDefaultRuns;
    double threshold = params::kThresholdPx;
    bool trace = false;
};
struct PipelineResult {
    warping::RgbImage panorama;
    std::array<double, 6> stage_ms{};
    double kernel_ms = 0, h2d_ms = 0, d2h_ms = 0, e2e_ms = 0;
    // Host-clock parts of E2E: every cudaMalloc of the call, and allocating/zeroing the host panorama vector.
    double device_alloc_ms = 0, host_output_ms = 0;
    int workspace_allocations = 0; // V5+: cudaMalloc/cudaMallocHost made by the persistent workspace during this call
    std::array<double, 9> H{};
    int keypoints_a = 0, keypoints_b = 0, matches = 0, inliers = 0;
    int ransac_iteration = -1; // hypothesis RANSAC kept (before refinement); must match V0

    double reprojection_px = 0;
    orb::DescriptionResult features_a, features_b;
    std::vector<matching::Match> match_list;
    std::uint64_t grayscale_hash_a = 0, grayscale_hash_b = 0;
    std::vector<std::uint64_t> pyramid_hashes_a, pyramid_hashes_b;
};
// Thrown when a run stops before the panorama. `partial` carries what the run computed up to that point
// (counts, the rejected model, keypoints and matches) so the CLI can write failure metrics and trace.
// Built only on the error path; successful runs never construct it.
struct StitchFailure : std::runtime_error {
    PipelineResult partial;
    StitchFailure(const std::string& reason, PipelineResult result)
        : std::runtime_error(reason), partial(std::move(result)) {}
};
std::string canvasError(const geometry::Canvas&);
PipelineResult sequential(const warping::RgbImage&, const warping::RgbImage&,
                          const PipelineConfig&);
#ifdef STITCHING_CUDA
PipelineResult cudaPipeline(const warping::RgbImage&, const warping::RgbImage&,
                            const PipelineConfig&);
std::string cudaEnvironment();
// Frees the V5+ workspace; called after all runs while the CUDA context is alive. Repeated calls are no-ops.
void releaseCudaWorkspace();
#endif
int runFinal(int argc, char** argv);
} // namespace stitching
