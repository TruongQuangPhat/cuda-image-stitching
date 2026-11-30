// Shared algorithm parameters: the single source for V0 (orb.cpp, matching.cpp, pipeline.cpp) and V1-V7 (cuda_stitching.cu).
#pragma once

namespace stitching::params {
constexpr int kMaxFeatures = 2000;      // keypoints per image, across all octaves
constexpr int kLevels = 8;              // pyramid octaves
constexpr float kScaleFactor = 1.2f;    // scale between octaves
constexpr int kFastThreshold = 20;      // FAST-9 strict brightness difference
constexpr int kEdgeThreshold = 31;      // border excluded at every octave
constexpr int kPatchSize = 31;          // orientation/rBRIEF patch diameter
constexpr float kHarrisK = 0.04f;       // Harris response k
constexpr float kRatio = 0.8f;          // Lowe ratio test d1 < ratio * d2
constexpr int kIterations = 2000;       // RANSAC hypotheses
constexpr double kThresholdPx = 3.0;    // default RANSAC inlier threshold (CLI)
constexpr int kDefaultRuns = 5;         // default timed runs (CLI), after one warm-up
}  // namespace stitching::params
