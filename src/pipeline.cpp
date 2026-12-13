// Final CLI and the single-thread reference V0. Disk I/O is outside pipeline timing.
#include "pipeline.h"
#include "geometry.h"
#ifdef STITCHING_CUDA
#include <cuda_profiler_api.h>
#endif
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace stitching {
namespace {
using Clock = std::chrono::high_resolution_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
double number(const std::string& text) {
    std::size_t used = 0;
    const double value = std::stod(text,&used);
    if (used != text.size() || !geometry::finite(value)) throw std::runtime_error("Expected a finite number, got '"+text+"'");
    return value;
}
void trace(const std::string& path, const PipelineResult& r) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write trace: "+path);
    out << std::setprecision(17) << "{\"trace_schema\":\"stitch-trace-v2\",\"grayscale_hash_a\":"
        << r.grayscale_hash_a << ",\"grayscale_hash_b\":" << r.grayscale_hash_b
        << ",\"pyramid_hashes_a\":[";
    for (std::size_t i = 0; i < r.pyramid_hashes_a.size(); ++i)
        out << (i ? "," : "") << r.pyramid_hashes_a[i];
    out << "],\"pyramid_hashes_b\":[";
    for (std::size_t i = 0; i < r.pyramid_hashes_b.size(); ++i)
        out << (i ? "," : "") << r.pyramid_hashes_b[i];
    out << "],";
    const orb::DescriptionResult* features[] = {&r.features_a,&r.features_b};
    for (int image = 0; image < 2; ++image) {
        out << (image ? ",\"b\":[" : "\"a\":[");
        const auto& f = *features[image];
        for (std::size_t i = 0; i < f.keypoints.size(); ++i) {
            const auto& k = f.keypoints[i];
            if (i) out << ',';
            out << "[" << k.x << ',' << k.y << ',' << k.response << ',' << k.angle_rad << ',' << k.octave << ",[";
            for (int j = 0; j < 32; ++j) out << (j ? "," : "") << static_cast<int>(f.descriptors[i].bytes[j]);
            out << "]]";
        }
        out << ']';
    }
    out << ",\"matches\":[";
    for (std::size_t i = 0; i < r.match_list.size(); ++i) {
        const auto& m = r.match_list[i];
        if (i) out << ',';
        out << '[' << m.index_a << ',' << m.index_b << ',' << m.distance << ',' << m.distance2 << ']';
    }
    out << "]}";
    out.close();
    if (!out) throw std::runtime_error("Failed writing trace");
}
// Metrics of a run that stops before the panorama: the reason, the counts reached and the model RANSAC kept.
// Written on the error path only; the success metrics format is unchanged.
void failureReport(const std::string& metrics, const std::string& trace_path, const PipelineConfig& config,
                   const std::string& environment, int input_width, int input_height, const StitchFailure& failure) {
    const PipelineResult& r = failure.partial;
    std::string reason;
    for (const char c : std::string(failure.what())) {
        if (c == '"' || c == '\\') reason += '\\';
        reason += c;
    }
    std::ofstream out(metrics);
    if (!out) throw std::runtime_error("Cannot write metrics "+metrics);
    out << std::setprecision(17) << "{\"success\":false,\"version\":" << config.version
        << ",\"threshold_px\":" << config.threshold << ",\"environment\":" << environment
        << ",\"reason\":\"" << reason << "\",\"keypoints_a\":" << r.keypoints_a << ",\"keypoints_b\":" << r.keypoints_b
        << ",\"matches\":" << r.matches << ",\"inliers\":" << r.inliers << ",\"ransac_iteration\":" << r.ransac_iteration
        << ",\"mean_reprojection_px\":" << r.reprojection_px << ",\"input_width\":" << input_width
        << ",\"input_height\":" << input_height << ",\"H_B_to_A\":[";
    for (int i = 0; i < 9; ++i) out << (i ? "," : "") << r.H[i];
    out << "]}\n";
    out.close();
    if (!out) throw std::runtime_error("Failed writing metrics");
    if (!trace_path.empty() && (!r.features_a.keypoints.empty() || !r.features_b.keypoints.empty())) trace(trace_path,r);
}
} // namespace

std::string canvasError(const geometry::Canvas& canvas) {
    using geometry::CanvasFailure;
    switch (canvas.failure) {
        case CanvasFailure::insufficient_inliers: return "RANSAC found fewer than four inliers";
        case CanvasFailure::singular: return "Homography is singular or non-finite";
        case CanvasFailure::horizon: return "Projective horizon intersects image B or its corners cannot be projected";
        case CanvasFailure::dimensions: return "Projected canvas has non-finite or invalid dimensions";
        case CanvasFailure::budget: {
            std::ostringstream message;
            message << "Projected canvas " << canvas.proposed_width << 'x' << canvas.proposed_height
                    << " exceeds " << std::fixed << std::setprecision(0) << canvas.pixel_budget << " pixel budget";
            return message.str();
        }
        case CanvasFailure::none: return "";
    }
    return "Unknown canvas failure";
}

PipelineResult sequential(const warping::RgbImage& a, const warping::RgbImage& b,
                          const PipelineConfig& config) {
    PipelineResult out;
    const auto begin = Clock::now(); auto start = begin;
    const auto ga = orb::smooth(orb::toGrayscale(a.pixels.data(),a.width,a.height,3));
    const auto gb = orb::smooth(orb::toGrayscale(b.pixels.data(),b.width,b.height,3));
    out.stage_ms[0] = elapsed(start); start = Clock::now();
    const auto ka = orb::detect(ga), kb = orb::detect(gb);
    out.stage_ms[1] = elapsed(start); start = Clock::now();
    auto da = orb::describe(ka), db = orb::describe(kb);
    out.stage_ms[2] = elapsed(start); start = Clock::now();
    matching::MatchingConfig matching_config;
    matching_config.cross_check = true;
    auto matches = matching::match(da,db,matching_config);
    if (!matches.valid) throw std::runtime_error(matches.error_message);
    out.stage_ms[3] = elapsed(start); start = Clock::now();
    // Error path only: keep the counts, the model RANSAC kept (if any), keypoints and matches for the failure report.
    const auto fail = [&](const std::string& reason, const geometry::Model* model) {
        PipelineResult partial;
        partial.keypoints_a = static_cast<int>(da.keypoints.size()); partial.keypoints_b = static_cast<int>(db.keypoints.size());
        partial.matches = static_cast<int>(matches.matches.size());
        partial.inliers = model ? model->count : -1;
        if (model) {
            std::copy(model->h.v,model->h.v+9,partial.H.begin());
            partial.ransac_iteration = model->iteration;
            if (model->count > 0) partial.reprojection_px = model->error/model->count;
        }
        partial.features_a = da; partial.features_b = db; partial.match_list = matches.matches;
        throw StitchFailure(reason,std::move(partial));
    };
    if (matches.matches.size() < 4) fail("Need at least four unambiguous matches",nullptr);
    std::vector<geometry::PointPair> points;
    for (const auto& m : matches.matches) {
        const auto& pa = da.keypoints[m.index_a]; const auto& pb = db.keypoints[m.index_b];
        points.push_back({pa.x,pa.y,pb.x,pb.y});
    }
    geometry::Model best;
    for (int i = 0; i < geometry::kIterations; ++i) {
        auto candidate = geometry::hypothesis(points.data(),static_cast<int>(points.size()),i);
        geometry::score(candidate,points.data(),static_cast<int>(points.size()),config.threshold);
        if (geometry::better(candidate,best)) best = candidate;
    }
    if (best.count < 4) fail("RANSAC found fewer than four inliers",&best);
    std::vector<int> inliers(points.size());
    const auto canvas = geometry::finalizeRefinement(best,points.data(),static_cast<int>(points.size()),
        config.threshold,inliers.data(),a.width,a.height,b.width,b.height);
    out.stage_ms[4] = elapsed(start); start = Clock::now();
    if (!canvas.valid()) fail(canvasError(canvas),&best);
    const auto output_start = Clock::now(); // same host output vector as the GPU path (inside P6 here)
    out.panorama = {canvas.width,canvas.height,std::vector<std::uint8_t>(static_cast<std::size_t>(canvas.width)*canvas.height*3)};
    out.host_output_ms = elapsed(output_start);
    for (int i = 0; i < canvas.width*canvas.height; ++i)
        geometry::renderPixel(a.pixels.data(),a.width,a.height,b.pixels.data(),b.width,b.height,canvas,i,out.panorama.pixels.data());
    out.stage_ms[5] = elapsed(start); out.e2e_ms = elapsed(begin);
    std::copy(best.h.v,best.h.v+9,out.H.begin());
    out.keypoints_a = static_cast<int>(da.keypoints.size()); out.keypoints_b = static_cast<int>(db.keypoints.size());
    out.matches = static_cast<int>(matches.matches.size()); out.inliers = best.count; out.ransac_iteration = best.iteration;
    out.reprojection_px = best.error/best.count;
    if (config.trace) {
        const auto grayHash = [](const warping::RgbImage& input) {
            const auto gray = orb::toGrayscale(input.pixels.data(),input.width,input.height,3);
            return hashBytes(gray.pixels.data(),gray.pixels.size());
        };
        out.grayscale_hash_a = grayHash(a); out.grayscale_hash_b = grayHash(b);
        for (const auto& level : ka.pyramid)
            out.pyramid_hashes_a.push_back(hashBytes(level.image.pixels.data(), level.image.pixels.size()));
        for (const auto& level : kb.pyramid)
            out.pyramid_hashes_b.push_back(hashBytes(level.image.pixels.data(), level.image.pixels.size()));
        out.features_a = std::move(da); out.features_b = std::move(db); out.match_list = std::move(matches.matches);
    }
    return out;
}

int runFinal(int argc, char** argv) {
    const char* usage =
        "Usage: stitch <left_image> <right_image> <output_image> --version <0..7> [--runs N] [--warmups N]\n"
        "             [--metrics result.json] [--threshold PX] [--trace trace.json]\n"
        "  left_image, right_image  RGB images: PPM (P6), PNG or JPEG; B (right) is warped into A's frame\n"
        "  output_image             panorama; format follows the extension: .ppm, .png, .jpg/.jpeg\n"
        "  --version                0 = sequential CPU, 1..7 = CUDA versions\n"
        "  --runs                   timed runs after the warm-ups (default 5)\n"
        "  --warmups                untimed warm-up runs first, same process (default 1; the first is cold_e2e_ms)\n"
        "  --metrics                timing/metrics JSON (default <output_image>.json)\n"
        "  --threshold              RANSAC inlier threshold in pixels (default 3)\n"
        "  --trace                  diagnostic JSON of keypoints/descriptors/matches (not timed)\n";
    if (argc == 2 && std::string(argv[1]) == "--help") { std::cout << usage; return 0; }
    if (argc < 4) { std::cerr << usage; return 2; }
    // Visible to the failure handler, which writes metrics/trace of a run that stops before the panorama.
    PipelineConfig config;
    std::string metrics = std::string(argv[3])+".json", trace_path;
    std::string environment = "{\"gpu\":\"CPU-only build\"}";
    int input_width = 0, input_height = 0, warmups = 1;
    try {
        bool has_version = false;
        for (int i = 4; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i+1 >= argc) throw std::runtime_error("Missing value for "+flag);
            const std::string value = argv[i+1];
            if (flag == "--version" || flag == "--runs" || flag == "--warmups") {
                const double n = number(value);
                if (floor(n) != n || n < 0 || n > 100000) throw std::runtime_error("Expected a non-negative integer for "+flag+", got '"+value+"'");
                if (flag == "--version") { config.version = static_cast<int>(n); has_version = true; }
                else if (flag == "--runs") config.runs = static_cast<int>(n);
                else warmups = static_cast<int>(n);
            } else if (flag == "--metrics") metrics = value;
            else if (flag == "--threshold") config.threshold = number(value);
            else if (flag == "--trace") trace_path = value;
            else throw std::runtime_error("Unknown flag "+flag+" (see --help)");
        }
        if (!has_version) throw std::runtime_error("Missing --version <0..7>");
        if (config.version > 7) throw std::runtime_error("--version must be 0..7");
        if (config.runs < 1) throw std::runtime_error("--runs must be at least 1");
        if (warmups < 1) throw std::runtime_error("--warmups must be at least 1");
        if (config.threshold <= 0) throw std::runtime_error("--threshold must be positive");
        io::checkOutputPath(argv[3]);
        const auto a = io::readImage(argv[1]), b = io::readImage(argv[2]);
        input_width = b.width; input_height = b.height;
#ifdef STITCHING_CUDA
        environment = cudaEnvironment();
#else
        if (config.version) throw std::runtime_error("--version 1..7 requires the CUDA build (this binary is CPU-only)");
#endif
        auto execute = [&]() {
#ifdef STITCHING_CUDA
            if (config.version) return cudaPipeline(a,b,config);
#endif
            return sequential(a,b,config);
        };
        // Context initialization and one complete warm-up, same process. Its E2E is reported as cold_e2e_ms;
        // for V5+ this is the call that allocates the persistent workspace.
        const PipelineResult cold = execute();
        for (int w = 1; w < warmups; ++w) execute(); // extra warm-ups (--warmups > 1), untimed
#ifdef STITCHING_CUDA
        // nsys --capture-range=cudaProfilerApi records only the timed runs; outside a profiler these calls do nothing.
        if (config.version) (void)cudaProfilerStart();
#endif
        int timed_allocations = 0;
        std::vector<std::array<double,12>> rows;
        PipelineResult result;
        for (int run = 0; run < config.runs; ++run) {
            config.trace = !trace_path.empty() && run == config.runs-1;
            result = execute();
            rows.push_back({result.stage_ms[0],result.stage_ms[1],result.stage_ms[2],result.stage_ms[3],
                            result.stage_ms[4],result.stage_ms[5],result.kernel_ms,result.h2d_ms,result.d2h_ms,result.e2e_ms,
                            result.device_alloc_ms,result.host_output_ms});
            timed_allocations += result.workspace_allocations;
        }
#ifdef STITCHING_CUDA
        if (config.version) (void)cudaProfilerStop();
        releaseCudaWorkspace();
#endif
        io::writeImage(argv[3],result.panorama);
        if (!trace_path.empty()) trace(trace_path,result);
        std::ofstream out(metrics);
        if (!out) throw std::runtime_error("Cannot write metrics "+metrics);
        out << std::setprecision(17) << "{\"success\":true,\"version\":" << config.version << ",\"runs\":" << config.runs
            << ",\"warmups\":" << warmups << ",\"threshold_px\":" << config.threshold << ",\"environment\":" << environment
            << ",\"keypoints_a\":" << result.keypoints_a << ",\"keypoints_b\":" << result.keypoints_b
            << ",\"matches\":" << result.matches << ",\"inliers\":" << result.inliers
            << ",\"ransac_iteration\":" << result.ransac_iteration
            << ",\"mean_reprojection_px\":" << result.reprojection_px << ",\"canvas_width\":" << result.panorama.width
            << ",\"canvas_height\":" << result.panorama.height << ",\"input_width\":" << b.width
            << ",\"input_height\":" << b.height << ",\"H_B_to_A\":[";
        for (int i = 0; i < 9; ++i) out << (i ? "," : "") << result.H[i];
        out << "],\"timing_columns\":[\"p1_ms\",\"p2_ms\",\"p3_ms\",\"p4_ms\",\"p5_ms\",\"p6_ms\",\"kernel_ms\",\"h2d_ms\",\"d2h_ms\",\"e2e_ms\",\"device_alloc_ms\",\"host_output_ms\"],\"timings\":[";
        for (std::size_t r = 0; r < rows.size(); ++r) {
            out << (r ? ",[" : "[");
            for (int j = 0; j < 12; ++j) out << (j ? "," : "") << rows[r][j];
            out << ']';
        }
        double mean = 0, minimum = rows[0][9];
        for (const auto& row : rows) { mean += row[9]/rows.size(); minimum = std::min(minimum,row[9]); }
        out << "],\"e2e_mean_ms\":" << mean << ",\"e2e_min_ms\":" << minimum << ",\"cold_e2e_ms\":" << cold.e2e_ms
            << ",\"cold_workspace_allocations\":" << cold.workspace_allocations
            << ",\"timed_workspace_allocations\":" << timed_allocations << "}\n";
        out.close(); if (!out) throw std::runtime_error("Failed writing metrics");
        std::cout << "V" << config.version << ": " << result.panorama.width << 'x' << result.panorama.height
                  << ", " << result.inliers << '/' << result.matches << " inliers, E2E mean " << mean
                  << " ms, min " << minimum << " ms; " << environment << '\n';
        return 0;
    } catch (const StitchFailure& e) {
#ifdef STITCHING_CUDA
        releaseCudaWorkspace();
#endif
        std::cerr << "stitch failed: " << e.what() << '\n';
        try { failureReport(metrics,trace_path,config,environment,input_width,input_height,e); }
        catch (const std::exception& report) { std::cerr << "failure report not written: " << report.what() << '\n'; }
        return 1;
    } catch (const std::exception& e) {
#ifdef STITCHING_CUDA
        releaseCudaWorkspace();
#endif
        std::cerr << "stitch failed: " << e.what() << '\n'; return 1;
    }
}
} // namespace stitching
