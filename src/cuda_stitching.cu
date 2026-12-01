// V1: straightforward GPU stages. Each later version keeps every earlier optimization and adds one idea:
// V2 compacts corners before sorting; V3 accumulates Harris sums in exact int32; V4 renders the panorama
// in FP32 instead of FP64; V5 keeps a workspace across calls (device arena, Thrust scratch, device panorama and a
// pinned host output buffer), allocated once and reused; V6 describes each keypoint with one warp; V7 runs P5 cooperatively
// (warp scoring, block selection and refinement).
// Algorithms match orb.cpp / matching.cpp and the shared geometry.h reference.
#include "pipeline.h"
#include "geometry.h"
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stitching {
namespace {
using namespace geometry;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// V5: one cudaMalloc for all workspace buffers whose size is known before H2D, carved with a bump pointer.
// 256 B is cudaMalloc's own alignment, so every sub-buffer starts exactly as aligned as a separate allocation.
class Arena {
public:
    static constexpr std::size_t kAlignment = 256;
    static std::size_t aligned(std::size_t bytes) { return (bytes+kAlignment-1)/kAlignment*kAlignment; }
    explicit Arena(std::size_t bytes): capacity(bytes) { check(cudaMalloc(reinterpret_cast<void**>(&base),bytes)); }
    ~Arena() { if (base) cudaFree(base); }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    std::size_t size() const { return capacity; }
    // Start carving again after the first keep bytes (a later call reuses the same memory).
    void reset(std::size_t keep) { used = aligned(keep); }
    void* take(std::size_t bytes) {
        const std::size_t size = aligned(bytes);
        // The plan and the buffers are written separately; a mismatch must fail loudly, never overlap.
        if (size > capacity-used) throw std::runtime_error("GPU arena: plan is "+std::to_string(capacity)
            +" bytes, cannot place "+std::to_string(bytes)+" more after "+std::to_string(used));
        void* p = base+used; used += size; return p;
    }
private:
    std::size_t capacity = 0, used = 0;
    char* base = nullptr;
};
template<class T> void planBytes(std::size_t& total, std::size_t count) { total += Arena::aligned(count*sizeof(T)); }
template<class T> struct Buffer {
    T* p = nullptr;
    bool owned = true; // false: the memory belongs to an Arena (V5+), which frees it once.
    explicit Buffer(std::size_t count, Arena* arena = nullptr): owned(arena == nullptr) {
        if (arena) p = static_cast<T*>(arena->take(count*sizeof(T)));
        else check(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(T)));
    }
    ~Buffer() { if (p && owned) cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Timer {
    cudaEvent_t start{}, stop{};
    Timer() { check(cudaEventCreate(&start)); check(cudaEventCreate(&stop)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    template<class F> double measure(F operation) {
        check(cudaEventRecord(start)); operation(); check(cudaGetLastError());
        check(cudaEventRecord(stop)); check(cudaEventSynchronize(stop));
        float time = 0; check(cudaEventElapsedTime(&time,start,stop)); return time;
    }
};
struct Feature { float x, y, response, angle; int octave, valid, preferred; };
struct Descriptor { unsigned words[8]; };
struct Match { int a, b, distance, second; };
struct Status { int na = 0, nb = 0, nm = 0; Model model; Canvas canvas; };
struct Level {
    int width, height; float scale;
    Buffer<unsigned char> pixels;
    Level(int w, int h, float s, Arena* arena): width(w), height(h), scale(s), pixels(static_cast<std::size_t>(w)*h,arena) {}
};
struct LevelShape { int width, height; float scale; };
// Octave sizes, shared by the allocation and by the V5 arena plan.
std::vector<LevelShape> pyramidShape(int w, int h) {
    std::vector<LevelShape> shape{{w,h,1}};
    for (int i = 1; i < params::kLevels; ++i) {
        const float scale = std::pow(params::kScaleFactor,static_cast<float>(i));
        const int lw = static_cast<int>(std::lround(w/scale)), lh = static_cast<int>(std::lround(h/scale));
        if (params::kEdgeThreshold > (lw-1)/2 || params::kEdgeThreshold > (lh-1)/2) break;
        shape.push_back({lw,lh,scale});
    }
    return shape;
}
struct DeviceImage {
    int width, height;
    Buffer<unsigned char> rgb;
    std::vector<std::unique_ptr<Level>> levels;
    Buffer<Feature> candidates, features;
    Buffer<Descriptor> descriptors;
    // arena == nullptr (V1-V4): every buffer is its own cudaMalloc.
    DeviceImage(int w, int h, Arena* arena): width(w), height(h), rgb(static_cast<std::size_t>(w)*h*3,arena),
        candidates(8*kFeatures,arena), features(kFeatures,arena), descriptors(kFeatures,arena) {
        for (const auto& level : pyramidShape(w,h))
            levels.emplace_back(std::make_unique<Level>(level.width,level.height,level.scale,arena));
    }
    static std::size_t arenaBytes(int w, int h) {
        std::size_t total = 0;
        planBytes<unsigned char>(total,static_cast<std::size_t>(w)*h*3);
        for (const auto& level : pyramidShape(w,h)) planBytes<unsigned char>(total,static_cast<std::size_t>(level.width)*level.height);
        planBytes<Feature>(total,8*kFeatures); planBytes<Feature>(total,kFeatures); planBytes<Descriptor>(total,kFeatures);
        return total;
    }
};
// V5: Thrust temporaries from a region that only grows, instead of cudaMalloc/cudaFree inside every sort.
// Thrust calls deallocate before the next sort starts, so with no live block the region is reused from offset 0.
// All sorts and kernels run on the default stream, so reuse is ordered after the previous sort's kernels.
class ThrustScratch {
public:
    ThrustScratch(void* region, std::size_t bytes): base(static_cast<char*>(region)), capacity(bytes) {}
    ~ThrustScratch() {
        if (grown) cudaFree(grown);
        for (char* block : spill) cudaFree(block);
    }
    ThrustScratch(const ThrustScratch&) = delete;
    ThrustScratch& operator=(const ThrustScratch&) = delete;
    char* allocate(std::size_t bytes) {
        const std::size_t size = Arena::aligned(bytes);
        if (!live) used = 0;
        if (size > capacity-used) {
            // Live blocks pin the current region: hand out a separate block rather than write past its end.
            if (live) return spillBlock(size);
            grow(std::max(size,2*capacity));
        }
        char* p = base+used; used += size; ++live; return p;
    }
    void deallocate(char* p) {
        const auto it = std::find(spill.begin(),spill.end(),p);
        if (it != spill.end()) { cudaFree(p); spill.erase(it); return; }
        if (live) --live;
    }
private:
    void grow(std::size_t bytes) {
        char* block = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&block),bytes));
        if (grown) cudaFree(grown); // The arena part is just left unused; the arena frees it.
        grown = base = block; capacity = bytes; used = 0;
    }
    char* spillBlock(std::size_t bytes) {
        char* block = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&block),bytes));
        spill.push_back(block); return block;
    }
    char* base = nullptr;
    std::size_t capacity = 0, used = 0;
    int live = 0;
    char* grown = nullptr;
    std::vector<char*> spill;
};
// The allocator interface thrust::cuda::par(allocator) expects for temporary storage.
struct ThrustAllocator {
    using value_type = char;
    ThrustScratch* scratch;
    char* allocate(std::ptrdiff_t bytes) { return scratch->allocate(static_cast<std::size_t>(bytes)); }
    void deallocate(char* p, std::size_t) { scratch->deallocate(p); }
};
// V5: memory that outlives one cudaPipeline call. The first call (the warm-up) allocates it; later calls of the same
// or a smaller size reuse it without any cudaMalloc/cudaMallocHost/cudaFree; a larger input grows it once.
// Layout of the device arena: [Thrust scratch | fixed-size buffers carved again by every call].
// It is freed only by releaseCudaWorkspace(), called after all runs while the CUDA context is alive: a static
// destructor could run after the context is torn down, so the object lives on the heap and is never destroyed implicitly.
class Workspace {
public:
    int allocations = 0; // cudaMalloc/cudaMallocHost calls made by this workspace
    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    ~Workspace() {
        scratch_.reset(); arena_.reset();
        if (panorama_) cudaFree(panorama_);
        if (host_) cudaFreeHost(host_);
    }
    Arena* arena(std::size_t buffer_bytes, std::size_t thrust_bytes) {
        const std::size_t reserve = std::max(Arena::aligned(thrust_bytes),thrust_reserved_);
        if (!arena_ || buffer_bytes+reserve > arena_->size()) {
            scratch_.reset(); arena_.reset(); // the old scratch region lives inside the old arena
            arena_ = std::make_unique<Arena>(buffer_bytes+reserve); ++allocations;
            thrust_reserved_ = reserve;
            scratch_ = std::make_unique<ThrustScratch>(arena_->take(reserve),reserve);
        }
        arena_->reset(thrust_reserved_);
        return arena_.get();
    }
    ThrustScratch* scratch() { return scratch_.get(); }
    unsigned char* panorama(std::size_t bytes) {
        if (bytes > panorama_bytes_) {
            if (panorama_) { cudaFree(panorama_); panorama_ = nullptr; panorama_bytes_ = 0; }
            std::size_t free_bytes = 0, total_bytes = 0;
            check(cudaMemGetInfo(&free_bytes,&total_bytes));
            if (bytes > free_bytes) throw std::runtime_error("GPU: panorama needs "+std::to_string(bytes)
                +" device bytes; "+std::to_string(free_bytes)+" available");
            check(cudaMalloc(reinterpret_cast<void**>(&panorama_),bytes)); ++allocations;
            panorama_bytes_ = bytes;
        }
        return panorama_;
    }
    // Pinned host output: the D2H copy of the panorama lands here (page-locked, so the DMA needs no staging).
    unsigned char* host(std::size_t bytes) {
        if (bytes > host_bytes_) {
            if (host_) { cudaFreeHost(host_); host_ = nullptr; host_bytes_ = 0; }
            check(cudaMallocHost(reinterpret_cast<void**>(&host_),bytes)); ++allocations;
            host_bytes_ = bytes;
        }
        return host_;
    }
private:
    std::unique_ptr<Arena> arena_;
    std::unique_ptr<ThrustScratch> scratch_;
    std::size_t thrust_reserved_ = 0, panorama_bytes_ = 0, host_bytes_ = 0;
    unsigned char* panorama_ = nullptr;
    unsigned char* host_ = nullptr;
};
Workspace* g_workspace = nullptr;
Workspace& workspace() {
    if (!g_workspace) g_workspace = new Workspace;
    return *g_workspace;
}
// scratch == nullptr (V1-V4): thrust::device, Thrust allocates its own temporaries.
template<class T, class Order> void sortRange(ThrustScratch* scratch, T* first, T* last, Order order) {
    if (scratch) {
        ThrustAllocator allocator{scratch};
        thrust::sort(thrust::cuda::par(allocator),first,last,order);
    } else thrust::sort(thrust::device,first,last,order);
}
__device__ int bounded(int x, int high) { return x < 0 ? 0 : (x > high ? high : x); }
__global__ void grayscale(const unsigned char* rgb, unsigned char* gray, int n) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < n) gray[i] = (77*rgb[i*3]+150*rgb[i*3+1]+29*rgb[i*3+2]+128)>>8;
}
__global__ void blur(const unsigned char* src, unsigned char* out, int width, int height) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= width*height) return;
    const int weights[5] = {1,4,6,4,1};
    const int x = i%width, y = i/width;
    int sum = 0;
    for (int dy = -2; dy <= 2; ++dy) for (int dx = -2; dx <= 2; ++dx)
        sum += weights[dx+2]*weights[dy+2]*src[bounded(y+dy,height-1)*width+bounded(x+dx,width-1)];
    out[i] = static_cast<unsigned char>((sum+128)/256);
}
__global__ void resize(const unsigned char* src, int width, int height, unsigned char* out, int w, int h) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= w*h) return;
    const float sx = fmaxf(0,(i%w+0.5f)*(static_cast<float>(width)/w)-0.5f);
    const float sy = fmaxf(0,(i/w+0.5f)*(static_cast<float>(height)/h)-0.5f);
    const int x0 = min(static_cast<int>(sx),width-1), y0 = min(static_cast<int>(sy),height-1);
    const int x1 = min(x0+1,width-1), y1 = min(y0+1,height-1);
    const float fx = sx-x0, fy = sy-y0;
    const float a = src[y0*width+x0]*(1-fx)+src[y0*width+x1]*fx;
    const float b = src[y1*width+x0]*(1-fx)+src[y1*width+x1]*fx;
    out[i] = static_cast<unsigned char>(lroundf(a*(1-fy)+b*fy));
}
__global__ void fast(const unsigned char* image, unsigned char* scores, int width, int height) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= width*height) return;
    const int x = i%width, y = i/width;
    scores[i] = 0;
    constexpr int edge = params::kEdgeThreshold;
    if (x < edge || y < edge || x >= width-edge || y >= height-edge) return;
    const int cx[16] = {0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int cy[16] = {-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    int difference[16], best = 0;
    unsigned bright = 0, dark = 0;
    for (int j = 0; j < 16; ++j) {
        difference[j] = static_cast<int>(image[(y+cy[j])*width+x+cx[j]])-image[i];
        if (difference[j] > params::kFastThreshold) bright |= 1u<<j;
        if (difference[j] < -params::kFastThreshold) dark |= 1u<<j;
    }
    bright |= bright<<16; dark |= dark<<16;
    bool corner = false;
    for (int j = 0; j < 16; ++j) if (((bright>>j)&511u) == 511u || ((dark>>j)&511u) == 511u) corner = true;
    if (!corner) return;
    for (int start = 0; start < 16; ++start) {
        int high = 255, low = 255;
        for (int j = 0; j < 9; ++j) { high = min(high,difference[(start+j)&15]); low = min(low,-difference[(start+j)&15]); }
        best = max(best,max(high,low));
    }
    scores[i] = static_cast<unsigned char>(best);
}
__global__ void harrisNms(const unsigned char* image, const unsigned char* scores,
                          float* response, int width, int height, bool integer_sums) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= width*height) return;
    response[i] = -FLT_MAX;
    const int x = i%width, y = i/width, score = scores[i];
    if (!score) return;
    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
        if (!dx && !dy) continue;
        const int other = scores[(y+dy)*width+x+dx];
        if (other > score || (other == score && (dy < 0 || (dy == 0 && dx < 0)))) return;
    }
    const int weight[7] = {1,6,15,20,15,6,1};
    if (integer_sums) {
        // V3: sum(W*Dx^2) <= 4096*255^2 fits int32 exactly; scale once instead of 49 FP64 steps.
        int sxx = 0, syy = 0, sxy = 0;
        for (int dy = -3; dy <= 3; ++dy) for (int dx = -3; dx <= 3; ++dx) {
            const int p = (y+dy)*width+x+dx, w = weight[dx+3]*weight[dy+3];
            const int gx = static_cast<int>(image[p+1])-image[p-1], gy = static_cast<int>(image[p+width])-image[p-width];
            sxx += w*gx*gx; syy += w*gy*gy; sxy += w*gx*gy;
        }
        const double scale = 4096.0*510.0*510.0, xx = sxx/scale, yy = syy/scale, xy = sxy/scale;
        response[i] = static_cast<float>(xx*yy-xy*xy-static_cast<double>(params::kHarrisK)*(xx+yy)*(xx+yy));
        return;
    }
    double xx = 0, yy = 0, xy = 0;
    for (int dy = -3; dy <= 3; ++dy) for (int dx = -3; dx <= 3; ++dx) {
        const int p = (y+dy)*width+x+dx;
        const double gx = (static_cast<int>(image[p+1])-image[p-1])/510.0;
        const double gy = (static_cast<int>(image[p+width])-image[p-width])/510.0;
        const double w = weight[dx+3]*weight[dy+3]/4096.0;
        xx += w*gx*gx; yy += w*gy*gy; xy += w*gx*gy;
    }
    response[i] = static_cast<float>(xx*yy-xy*xy-static_cast<double>(params::kHarrisK)*(xx+yy)*(xx+yy));
}
struct ResponseOrder {
    const float* response;
    __host__ __device__ bool operator()(int a, int b) const {
        return response[a] != response[b] ? response[a] > response[b] : a < b;
    }
};
__global__ void compactCorners(const float* response, int* indices, int* count, int size) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < size && response[i] != -FLT_MAX) indices[atomicAdd(count,1)] = i;
}
__global__ void candidates(const int* indices, const float* response, Feature* out,
                           int width, int height, int original_width, int original_height,
                           int size, int octave, int quota) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= kFeatures) return;
    const int p = i < size ? indices[i] : 0;
    const bool valid = i < size && response[p] != -FLT_MAX;
    const float x = (p%width + 0.5f) * (static_cast<float>(original_width) / width) - 0.5f;
    const float y = (p/width + 0.5f) * (static_cast<float>(original_height) / height) - 0.5f;
    out[i] = {x,y,response[p],0,octave,valid,i < quota};
}
struct FeatureOrder {
    bool selection;
    __host__ __device__ bool operator()(const Feature& a, const Feature& b) const {
        if (a.valid != b.valid) return a.valid > b.valid;
        if (selection && a.preferred != b.preferred) return a.preferred > b.preferred;
        if (!selection && a.octave != b.octave) return a.octave < b.octave;
        if (a.response != b.response) return a.response > b.response;
        if (a.octave != b.octave) return a.octave < b.octave;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    }
};
__global__ void countFeatures(const Feature* a, const Feature* b, Status* status) {
    if (threadIdx.x || blockIdx.x) return;
    status->na = 0; status->nb = 0; status->nm = 0;
    for (int i = 0; i < kFeatures; ++i) { status->na += a[i].valid; status->nb += b[i].valid; }
}
__global__ void describe(const unsigned char* image, const unsigned char* smoothed,
                         int width, int height, int original_width, int original_height,
                         int octave, const int* pattern,
                         Feature* features, Descriptor* descriptors) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= kFeatures || !features[i].valid || features[i].octave != octave) return;
    auto& k = features[i];
    const int cx = static_cast<int>(lround((static_cast<double>(k.x)+0.5)*width/original_width-0.5));
    const int cy = static_cast<int>(lround((static_cast<double>(k.y)+0.5)*height/original_height-0.5));
    long long m10 = 0, m01 = 0;
    for (int dy = -15; dy <= 15; ++dy) {
        const int limit = static_cast<int>(floor(sqrt(static_cast<double>(225-dy*dy))));
        for (int dx = -limit; dx <= limit; ++dx) {
            const int pixel = image[(cy+dy)*width+cx+dx]; m10 += dx*pixel; m01 += dy*pixel;
        }
    }
    k.angle = m10 || m01 ? atan2f(static_cast<float>(m01),static_cast<float>(m10)) : 0;
    const float cs = cosf(k.angle), sn = sinf(k.angle);
    Descriptor descriptor{};
    for (int bit = 0; bit < 256; ++bit) {
        const int ax = static_cast<int>(lroundf(cs*pattern[bit*4]-sn*pattern[bit*4+1]));
        const int ay = static_cast<int>(lroundf(sn*pattern[bit*4]+cs*pattern[bit*4+1]));
        const int bx = static_cast<int>(lroundf(cs*pattern[bit*4+2]-sn*pattern[bit*4+3]));
        const int by = static_cast<int>(lroundf(sn*pattern[bit*4+2]+cs*pattern[bit*4+3]));
        if (smoothed[(cy+ay)*width+cx+ax] < smoothed[(cy+by)*width+cx+bx]) descriptor.words[bit/32] |= 1u<<(bit%32);
    }
    descriptors[i] = descriptor;
}
// V6: one warp per keypoint instead of one thread. Same arithmetic as describe(), so angle and bits are identical:
// 1. orientation: lane l handles column dx = l-15 of the circular patch for every row; integer moments are
//    summed with a warp shuffle (exact), then lane 0's atan2f sees the same m10, m01 as describe();
// 2. 256 tests: for word w, lane l evaluates test 32*w+l with the same rotation formula, and __ballot_sync
//    packs the 32 results so that bit l of word w is test 32*w+l, the order describe() uses.
__global__ void describeWarp(const unsigned char* image, const unsigned char* smoothed,
                             int width, int height, int original_width, int original_height,
                             int octave, const int* pattern,
                             Feature* features, Descriptor* descriptors) {
    const int i = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x&31;
    // Warp-uniform exit: every lane of a warp has the same keypoint i.
    if (i >= kFeatures || !features[i].valid || features[i].octave != octave) return;
    const Feature k = features[i];
    const int cx = static_cast<int>(lround((static_cast<double>(k.x)+0.5)*width/original_width-0.5));
    const int cy = static_cast<int>(lround((static_cast<double>(k.y)+0.5)*height/original_height-0.5));
    long long m10 = 0, m01 = 0;
    const int dx = lane-15;
    for (int dy = -15; dy <= 15; ++dy) {
        const int limit = static_cast<int>(floor(sqrt(static_cast<double>(225-dy*dy))));
        if (lane < 31 && dx >= -limit && dx <= limit) {
            const int pixel = image[(cy+dy)*width+cx+dx]; m10 += dx*pixel; m01 += dy*pixel;
        }
    }
    for (int offset = 16; offset; offset /= 2) {
        m10 += __shfl_down_sync(0xffffffffu,m10,offset);
        m01 += __shfl_down_sync(0xffffffffu,m01,offset);
    }
    float angle = 0;
    if (!lane) angle = m10 || m01 ? atan2f(static_cast<float>(m01),static_cast<float>(m10)) : 0;
    angle = __shfl_sync(0xffffffffu,angle,0);
    const float cs = cosf(angle), sn = sinf(angle);
    Descriptor descriptor{};
    for (int w = 0; w < 8; ++w) {
        const int bit = 32*w+lane;
        const int ax = static_cast<int>(lroundf(cs*pattern[bit*4]-sn*pattern[bit*4+1]));
        const int ay = static_cast<int>(lroundf(sn*pattern[bit*4]+cs*pattern[bit*4+1]));
        const int bx = static_cast<int>(lroundf(cs*pattern[bit*4+2]-sn*pattern[bit*4+3]));
        const int by = static_cast<int>(lroundf(sn*pattern[bit*4+2]+cs*pattern[bit*4+3]));
        descriptor.words[w] = __ballot_sync(0xffffffffu,smoothed[(cy+ay)*width+cx+ax] < smoothed[(cy+by)*width+cx+bx]);
    }
    if (!lane) { features[i].angle = angle; descriptors[i] = descriptor; }
}
__device__ int hamming(const Descriptor& a, const Descriptor& b) {
    int sum = 0;
    for (int i = 0; i < 8; ++i) sum += __popc(a.words[i]^b.words[i]);
    return sum;
}
__device__ void nearest(int d, int j, int& first, int& second, int& best) {
    if (d < first) { second = first; first = d; best = j; }
    else if (d < second) second = d;
}
__global__ void matchBasic(const Descriptor* a, const Descriptor* b, const Status* status, Match* out) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= kFeatures) return;
    int first = 257, second = 257, best = -1;
    if (i < status->na && status->nb >= 2)
        for (int j = 0; j < status->nb; ++j) nearest(hamming(a[i],b[j]),j,first,second,best);
    out[i] = {i,second > 0 && first < params::kRatio*second ? best : -1,first,second};
}
__global__ void reverseNearest(const Descriptor* a, const Descriptor* b, const Status* status, int* reverse) {
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j >= status->nb) return;
    int best = -1, distance = 257;
    for (int i = 0; i < status->na; ++i) {
        const int d = hamming(a[i],b[j]);
        if (d < distance) { distance = d; best = i; }
    }
    reverse[j] = best;
}
__global__ void gather(const Match* matches, Match* compact, PointPair* points,
                       const Feature* a, const Feature* b, const int* reverse, Status* status) {
    if (threadIdx.x || blockIdx.x) return;
    int n = 0;
    for (int i = 0; i < status->na; ++i) if (matches[i].b >= 0 && reverse[matches[i].b] == i) {
        const auto m = matches[i]; compact[n] = m;
        points[n++] = {a[m.a].x,a[m.a].y,b[m.b].x,b[m.b].y};
    }
    status->nm = n;
}
__global__ void hypotheses(const PointPair* points, const Status* status, Model* models,
                           double threshold, bool separate_scoring) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= kIterations) return;
    Model model = hypothesis(points,status->nm,i);
    if (!separate_scoring) score(model,points,status->nm,threshold);
    models[i] = model;
}
// V7 (step 1 of cooperative P5): one warp per hypothesis, lanes stride over correspondences, shuffle reduction.
__global__ void scoreWarps(const PointPair* points, const Status* status, Model* models, double threshold) {
    const int lane = threadIdx.x&31, i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i >= kIterations || models[i].count < 0) return;
    int count = 0; double sum = 0;
    for (int j = lane; j < status->nm; j += 32) {
        const double e = error(models[i].h,points[j]);
        if (isInlier(e,threshold)) { ++count; sum = accumulateError(sum,e); }
    }
    for (int offset = 16; offset; offset /= 2) {
        count += __shfl_down_sync(0xffffffff,count,offset);
        sum = accumulateError(sum,__shfl_down_sync(0xffffffff,sum,offset));
    }
    if (!lane) { models[i].count = count; models[i].error = sum; }
}
__global__ void selectModel(Model* models, PointPair* points, Status* status, int* inliers,
                            double threshold, int aw, int ah, int bw, int bh) {
    if (threadIdx.x || blockIdx.x) return;
    Model best;
    for (int i = 0; i < kIterations; ++i) if (better(models[i],best)) best = models[i];
    status->canvas = finalizeRefinement(best,points,status->nm,threshold,inliers,aw,ah,bw,bh);
    status->model = best;
}
// V7: P5 selection and refinement by one block of kP5Threads instead of one thread (selectModel).
// Same steps and formulas as finalizeRefinement() in geometry.h; only the sums are block reductions.
constexpr int kP5Threads = 256;
// Fixed pairing order (thread t adds t+s, s = 128..1): the same additions in the same order on every run.
template<class T, class Op> __device__ T blockReduce(T value, T* scratch, Op op) {
    const int t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    for (int s = kP5Threads/2; s > 0; s /= 2) {
        if (t < s) scratch[t] = op(scratch[t],scratch[t+s]);
        __syncthreads();
    }
    const T total = scratch[0];
    __syncthreads();
    return total;
}
struct Add { template<class T> __device__ T operator()(T a, T b) const { return a+b; } };
struct AddError { __device__ double operator()(double a, double b) const { return accumulateError(a,b); } };
__global__ void selectRefineBlock(const Model* models, const PointPair* points, Status* status, int* inliers,
                                  double threshold, int aw, int ah, int bw, int bh) {
    __shared__ double sum_d[kP5Threads];
    __shared__ int sum_i[kP5Threads], pick[kP5Threads], warp_total[kP5Threads/32];
    __shared__ double upper[kDltTerms], refit[9];
    __shared__ bool solved;
    const int t = threadIdx.x, lane = t&31, warp = t/32, n = status->nm;
    if (!t) solved = false;
    // 1. Best hypothesis: each thread scans models t, t+256, ...; then a tree keeps the better() winner.
    //    better() is a strict total order (ties fall to the smaller iteration), so the result equals the serial loop.
    int mine = -1;
    for (int i = t; i < kIterations; i += kP5Threads)
        if (mine < 0 ? better(models[i],Model{}) : better(models[i],models[mine])) mine = i;
    pick[t] = mine;
    __syncthreads();
    for (int s = kP5Threads/2; s > 0; s /= 2) {
        if (t < s) {
            const int other = pick[t+s];
            if (other >= 0 && (pick[t] < 0 || better(models[other],models[pick[t]]))) pick[t] = other;
        }
        __syncthreads();
    }
    const Model best = pick[0] < 0 ? Model{} : models[pick[0]];
    if (best.count < 4) { // Uniform branch: every thread holds the same best.
        if (!t) { status->canvas = Canvas{}; status->model = best; }
        return;
    }
    // 2. Inliers of the best model in ascending index order, as refine(): one ballot per warp,
    //    warp counts give each warp its offset, the lane prefix places each inlier.
    int count = 0;
    for (int start = 0; start < n; start += kP5Threads) {
        const int i = start+t;
        const bool inlier = i < n && isInlier(error(best.h,points[i]),threshold);
        const unsigned ballot = __ballot_sync(0xffffffffu,inlier);
        if (!lane) warp_total[warp] = __popc(ballot);
        __syncthreads();
        int offset = count;
        for (int w = 0; w < warp; ++w) offset += warp_total[w];
        if (inlier) inliers[offset+__popc(ballot&((1u<<lane)-1u))] = i;
        for (int w = 0; w < kP5Threads/32; ++w) count += warp_total[w];
        __syncthreads();
    }
    // 3. Refit on the inliers: normalization statistics and A^T A as per-thread partial sums, then trees.
    if (count >= 4) {
        double part[4] = {0,0,0,0}, sum[4];
        for (int k = t; k < count; k += kP5Threads) addCentroid(part,points[inliers[k]]);
        for (int c = 0; c < 4; ++c) sum[c] = blockReduce(part[c],sum_d,Add{});
        Normalization norm;
        centroid(sum,count,norm.mean);
        double spread_part[2] = {0,0}, spread[2];
        for (int k = t; k < count; k += kP5Threads) addSpread(spread_part,points[inliers[k]],norm.mean);
        for (int c = 0; c < 2; ++c) spread[c] = blockReduce(spread_part[c],sum_d,Add{});
        if (scales(spread,count,norm)) { // Same reduced values on every thread: uniform branch.
            double partial[kDltTerms] = {};
            for (int k = t; k < count; k += kP5Threads) accumulateDlt(partial,points[inliers[k]],norm);
            for (int e = 0; e < kDltTerms; ++e) {
                const double total = blockReduce(partial[e],sum_d,Add{});
                if (!t) upper[e] = total;
            }
            // 4. Jacobi on the 9x9 matrix, residual check and denormalization: small, so thread 0.
            if (!t) {
                Matrix h;
                solved = solveDlt(upper,norm,h);
                for (int i = 0; i < 9; ++i) refit[i] = h.v[i];
            }
        }
    }
    __syncthreads();
    // 5. Score the refitted model as score(): exact inlier count, errors summed with accumulateError.
    Model candidate; candidate.iteration = best.iteration;
    if (solved) {
        for (int i = 0; i < 9; ++i) candidate.h.v[i] = refit[i];
        int inside = 0; double total = 0;
        for (int i = t; i < n; i += kP5Threads) {
            const double e = error(candidate.h,points[i]);
            if (isInlier(e,threshold)) { ++inside; total = accumulateError(total,e); }
        }
        candidate.count = blockReduce(inside,sum_i,Add{});
        candidate.error = blockReduce(total,sum_d,AddError{});
    }
    // 6. Acceptance rule of refine() and canvas fallback of finalizeRefinement().
    if (!t) {
        Model refined = best;
        if (solved && candidate.count >= 4 && (candidate.count > best.count ||
            (candidate.count == best.count && candidate.error <= best.error+1e-4*best.count))) refined = candidate;
        const Canvas original = canvas(best.h,aw,ah,bw,bh), next = canvas(refined.h,aw,ah,bw,bh);
        status->canvas = next.valid() ? next : original;
        status->model = next.valid() ? refined : best;
    }
}
__global__ void render(const unsigned char* a, int aw, int ah, const unsigned char* b, int bw, int bh,
                       const Status* status, unsigned char* output) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    const auto c = status->canvas;
    if (i < c.width*c.height) renderPixel(a,aw,ah,b,bw,bh,c,i,output);
}
// V4: same inverse bilinear warp + analytic feather as renderPixel, in FP32.
// Consumer GPUs run FP64 at 1/32-1/64 of FP32 rate; output is checked against V0 (MAE <= 1).
__device__ bool sampleF(const unsigned char* rgb, int width, int height, float x, float y, float* color, float& weight) {
    const float eps = 64*FLT_EPSILON*fmaxf(width,height);
    if (x < -eps || y < -eps || x > width-1+eps || y > height-1+eps) return false;
    x = fminf(fmaxf(x,0.f),width-1.f); y = fminf(fmaxf(y,0.f),height-1.f);
    const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    const int x1 = x0+1 < width ? x0+1 : x0, y1 = y0+1 < height ? y0+1 : y0;
    const float fx = x-x0, fy = y-y0;
    const unsigned char *p00 = rgb+(y0*width+x0)*3, *p01 = rgb+(y0*width+x1)*3;
    const unsigned char *p10 = rgb+(y1*width+x0)*3, *p11 = rgb+(y1*width+x1)*3;
    for (int ch = 0; ch < 3; ++ch) {
        const float top = (1-fx)*p00[ch]+fx*p01[ch], bottom = (1-fx)*p10[ch]+fx*p11[ch];
        color[ch] = rintf((1-fy)*top+fy*bottom);
    }
    weight = fminf(fminf(x+1,width-x),fminf(y+1,height-y));
    return true;
}
__global__ void renderFp32(const unsigned char* a, int aw, int ah, const unsigned char* b, int bw, int bh,
                           const Status* status, unsigned char* output) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    const int width = status->canvas.width;
    if (i >= width*status->canvas.height) return;
    float h[9];
    for (int k = 0; k < 9; ++k) h[k] = static_cast<float>(status->canvas.inverse.v[k]);
    const float x = static_cast<float>(i%width)+static_cast<float>(status->canvas.left);
    const float y = static_cast<float>(i/width)+static_cast<float>(status->canvas.top);
    float ca[3]{}, cb[3]{}, wa = 0, wb = 0;
    const bool va = sampleF(a,aw,ah,x,y,ca,wa);
    const float d = h[6]*x+h[7]*y+h[8], s = fabsf(h[6]*x)+fabsf(h[7]*y)+fabsf(h[8]);
    const bool vb = isfinite(d) && fabsf(d) > 64*FLT_EPSILON*s
        && sampleF(b,bw,bh,(h[0]*x+h[1]*y+h[2])/d,(h[3]*x+h[4]*y+h[5])/d,cb,wb);
    for (int ch = 0; ch < 3; ++ch) {
        const float value = va && vb ? (wa*ca[ch]+wb*cb[ch])/(wa+wb) : (va ? ca[ch] : (vb ? cb[ch] : 0));
        output[i*3+ch] = static_cast<unsigned char>(fminf(fmaxf(rintf(value),0.f),255.f));
    }
}

std::vector<int> quotas(int levels) {
    std::vector<int> counts(levels), order(levels); std::vector<double> remainder(levels);
    double total = 0;
    for (int i = 0; i < levels; ++i) { remainder[i] = std::pow(static_cast<double>(params::kScaleFactor),-i); total += remainder[i]; }
    int used = 0;
    for (int i = 0; i < levels; ++i) {
        const double exact = kFeatures*remainder[i]/total;
        counts[i] = static_cast<int>(floor(exact)); remainder[i] = exact-counts[i]; used += counts[i]; order[i] = i;
    }
    std::sort(order.begin(),order.end(),[&](int a, int b) { return remainder[a] != remainder[b] ? remainder[a] > remainder[b] : a < b; });
    for (int i = 0; i < kFeatures-used; ++i) ++counts[order[i]];
    return counts;
}
void detection(DeviceImage& image, unsigned char* temporary, unsigned char* scores, float* response,
               int* indices, int* kept, int version, ThrustScratch* scratch, double& control_ms) {
    const auto quota = quotas(static_cast<int>(image.levels.size())); // Config only, independent of image pixels.
    for (std::size_t i = 0; i < image.levels.size(); ++i) {
        const auto& level = *image.levels[i]; const int n = level.width*level.height;
        if (i) {
            const auto& prev = *image.levels[i-1];
            blur<<<(prev.width*prev.height+255)/256,256>>>(prev.pixels.p,temporary,prev.width,prev.height);
            resize<<<(n+255)/256,256>>>(temporary,prev.width,prev.height,level.pixels.p,level.width,level.height);
        }
        fast<<<(n+255)/256,256>>>(level.pixels.p,scores,level.width,level.height);
        harrisNms<<<(n+255)/256,256>>>(level.pixels.p,scores,response,level.width,level.height,version >= 3);
        int candidate_count = n;
        if (version >= 2) {
            check(cudaMemsetAsync(kept,0,sizeof(int)));
            compactCorners<<<(n+255)/256,256>>>(response,indices,kept,n);
            Timer transfer;
            control_ms += transfer.measure([&] { check(cudaMemcpyAsync(&candidate_count,kept,sizeof(int),cudaMemcpyDeviceToHost)); });
        } else thrust::sequence(thrust::device,indices,indices+n);
        sortRange(scratch,indices,indices+candidate_count,ResponseOrder{response});
        candidates<<<(kFeatures+255)/256,256>>>(indices,response,image.candidates.p+i*kFeatures,
            level.width,level.height,image.width,image.height,candidate_count,static_cast<int>(i),quota[i]);
    }
    sortRange(scratch,image.candidates.p,image.candidates.p+image.levels.size()*kFeatures,FeatureOrder{true});
    check(cudaMemcpyAsync(image.features.p,image.candidates.p,kFeatures*sizeof(Feature),cudaMemcpyDeviceToDevice));
    sortRange(scratch,image.features.p,image.features.p+kFeatures,FeatureOrder{false});
}
void description(DeviceImage& image, unsigned char* temporary, const int* pattern, int version) {
    for (std::size_t i = 0; i < image.levels.size(); ++i) {
        const auto& l = *image.levels[i];
        // P3 smoothing: the descriptor compares pixels of a blurred copy of each octave.
        blur<<<(l.width*l.height+255)/256,256>>>(l.pixels.p,temporary,l.width,l.height);
        if (version >= 6) describeWarp<<<(kFeatures*32+127)/128,128>>>(l.pixels.p,temporary,l.width,l.height,
            image.width,image.height,static_cast<int>(i),pattern,image.features.p,image.descriptors.p);
        else describe<<<(kFeatures+127)/128,128>>>(l.pixels.p,temporary,l.width,l.height,image.width,image.height,
            static_cast<int>(i),pattern,image.features.p,image.descriptors.p);
    }
}
void readFeatures(DeviceImage& image, int count, orb::DescriptionResult& output) {
    std::vector<Feature> features(count); std::vector<Descriptor> descriptors(count);
    check(cudaMemcpy(features.data(),image.features.p,count*sizeof(Feature),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(descriptors.data(),image.descriptors.p,count*sizeof(Descriptor),cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
        const auto& f = features[i];
        output.keypoints.push_back({f.x,f.y,31*image.levels[f.octave]->scale,f.response,f.angle,f.octave});
        orb::Descriptor d; std::memcpy(d.bytes.data(),descriptors[i].words,32); output.descriptors.push_back(d);
    }
}
void readPyramidHashes(const DeviceImage& image, std::vector<std::uint64_t>& hashes) {
    for (const auto& level : image.levels) {
        std::vector<std::uint8_t> pixels(static_cast<std::size_t>(level->width)*level->height);
        check(cudaMemcpy(pixels.data(),level->pixels.p,pixels.size(),cudaMemcpyDeviceToHost));
        hashes.push_back(hashBytes(pixels.data(),pixels.size()));
    }
}
std::uint64_t readGrayscaleHash(const DeviceImage& image, unsigned char* scratch) {
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(image.width)*image.height);
    const int n = static_cast<int>(pixels.size());
    grayscale<<<(n+255)/256,256>>>(image.rgb.p,scratch,n);
    check(cudaGetLastError());
    check(cudaMemcpy(pixels.data(),scratch,pixels.size(),cudaMemcpyDeviceToHost));
    return hashBytes(pixels.data(),pixels.size());
}
} // namespace

void releaseCudaWorkspace() {
    delete g_workspace; // safe when already released (nullptr)
    g_workspace = nullptr;
}

std::string cudaEnvironment() {
    check(cudaSetDevice(0));
    cudaDeviceProp property{}; check(cudaGetDeviceProperties(&property,0));
    int runtime = 0, driver = 0; check(cudaRuntimeGetVersion(&runtime)); check(cudaDriverGetVersion(&driver));
    std::ostringstream out;
    out << "{\"gpu\":\"" << property.name << "\",\"memory_bytes\":" << property.totalGlobalMem
        << ",\"runtime\":" << runtime << ",\"driver\":" << driver << '}';
    return out.str();
}

PipelineResult cudaPipeline(const warping::RgbImage& a, const warping::RgbImage& b, const PipelineConfig& config) {
    using Steady = std::chrono::steady_clock;
    const auto since = [](Steady::time_point start) { return std::chrono::duration<double,std::milli>(Steady::now()-start).count(); };
    const auto begin = Steady::now();
    // Host-clock split of the E2E part outside the stage events (no effect on results):
    // device_alloc_ms = every cudaMalloc of this call (buffers or arena, plus the panorama).
    const auto alloc_start = Steady::now();
    const auto max_pixels = std::max(static_cast<std::size_t>(a.width)*a.height,static_cast<std::size_t>(b.width)*b.height);
    // V1-V4: every buffer is its own cudaMalloc inside this call (and is freed when the call returns).
    // V5+: the buffers are carved from the persistent workspace; only the first call (the warm-up) allocates it.
    Arena* pool = nullptr;
    ThrustScratch* scratch = nullptr;
    const int allocations_before = g_workspace ? g_workspace->allocations : 0;
    if (config.version >= 5) {
        // Largest sort is <= max_pixels int indices or the 8-octave candidate list; merge sort needs about one
        // key buffer of that size plus small partition arrays. ThrustScratch still grows if Thrust asks for more.
        const std::size_t thrust_bytes = Arena::aligned(std::max(max_pixels*sizeof(int),8*kFeatures*sizeof(Feature)))+(std::size_t{1}<<20);
        // Must list the same buffers, in any order, as the constructors below; Arena::take checks the total.
        std::size_t total = DeviceImage::arenaBytes(a.width,a.height)+DeviceImage::arenaBytes(b.width,b.height);
        planBytes<unsigned char>(total,max_pixels); planBytes<unsigned char>(total,max_pixels);
        planBytes<float>(total,max_pixels); planBytes<int>(total,max_pixels); planBytes<int>(total,1024);
        planBytes<int>(total,kFeatures); planBytes<int>(total,1); planBytes<int>(total,kFeatures);
        planBytes<Match>(total,kFeatures); planBytes<Match>(total,kFeatures);
        planBytes<PointPair>(total,kFeatures); planBytes<Model>(total,kIterations); planBytes<Status>(total,1);
        pool = workspace().arena(total,thrust_bytes);
        scratch = workspace().scratch();
    }
    DeviceImage da(a.width,a.height,pool), db(b.width,b.height,pool);
    Buffer<unsigned char> temporary(max_pixels,pool), scores(max_pixels,pool);
    Buffer<float> response(max_pixels,pool); Buffer<int> indices(max_pixels,pool), pattern(1024,pool), inliers(kFeatures,pool),
        kept(1,pool), reverse(kFeatures,pool);
    Buffer<Match> matches(kFeatures,pool), compact(kFeatures,pool);
    Buffer<PointPair> points(kFeatures,pool); Buffer<Model> models(kIterations,pool); Buffer<Status> status(1,pool);
    double device_alloc_ms = since(alloc_start);
    Timer timer; PipelineResult out; Status host;
    const auto coordinates = orb::patternCoordinates();
    out.h2d_ms = timer.measure([&] {
        check(cudaMemcpyAsync(da.rgb.p,a.pixels.data(),a.pixels.size(),cudaMemcpyHostToDevice));
        check(cudaMemcpyAsync(db.rgb.p,b.pixels.data(),b.pixels.size(),cudaMemcpyHostToDevice));
        check(cudaMemcpyAsync(pattern.p,coordinates.data(),coordinates.size()*sizeof(int),cudaMemcpyHostToDevice));
    });
    out.stage_ms[0] = timer.measure([&] {
        for (auto* image : {&da,&db}) {
            const int n = image->width*image->height;
            grayscale<<<(n+255)/256,256>>>(image->rgb.p,temporary.p,n);
            blur<<<(n+255)/256,256>>>(temporary.p,image->levels[0]->pixels.p,image->width,image->height);
        }
    });
    double control_ms = 0;
    out.stage_ms[1] = timer.measure([&] {
        detection(da,temporary.p,scores.p,response.p,indices.p,kept.p,config.version,scratch,control_ms);
        detection(db,temporary.p,scores.p,response.p,indices.p,kept.p,config.version,scratch,control_ms);
        countFeatures<<<1,1>>>(da.features.p,db.features.p,status.p);
    });
    out.stage_ms[1] = std::max(0.0,out.stage_ms[1]-control_ms);
    out.stage_ms[2] = timer.measure([&] { description(da,temporary.p,pattern.p,config.version); description(db,temporary.p,pattern.p,config.version); });
    out.stage_ms[3] = timer.measure([&] {
        matchBasic<<<(kFeatures+127)/128,128>>>(da.descriptors.p,db.descriptors.p,status.p,matches.p);
        reverseNearest<<<(kFeatures+127)/128,128>>>(da.descriptors.p,db.descriptors.p,status.p,reverse.p);
        gather<<<1,1>>>(matches.p,compact.p,points.p,da.features.p,db.features.p,reverse.p,status.p);
    });
    out.stage_ms[4] = timer.measure([&] {
        // V7: hypotheses only fit H; one warp scores each hypothesis; one block selects and refines.
        hypotheses<<<(kIterations+31)/32,32>>>(points.p,status.p,models.p,config.threshold,config.version >= 7);
        if (config.version >= 7) {
            scoreWarps<<<(kIterations*32+127)/128,128>>>(points.p,status.p,models.p,config.threshold);
            selectRefineBlock<<<1,kP5Threads>>>(models.p,points.p,status.p,inliers.p,config.threshold,a.width,a.height,b.width,b.height);
        } else selectModel<<<1,1>>>(models.p,points.p,status.p,inliers.p,config.threshold,a.width,a.height,b.width,b.height);
    });
    out.d2h_ms = control_ms+timer.measure([&] { check(cudaMemcpyAsync(&host,status.p,sizeof(host),cudaMemcpyDeviceToHost)); });
    if (!host.canvas.valid()) {
        // Error path only: counts, the model P5 kept, keypoints and matches for the failure metrics/trace.
        PipelineResult partial;
        partial.keypoints_a = host.na; partial.keypoints_b = host.nb; partial.matches = host.nm;
        partial.inliers = host.nm < 4 ? -1 : host.model.count;
        if (host.nm >= 4) {
            std::copy(host.model.h.v,host.model.h.v+9,partial.H.begin());
            partial.ransac_iteration = host.model.iteration;
            if (host.model.count > 0) partial.reprojection_px = host.model.error/host.model.count;
        }
        readFeatures(da,host.na,partial.features_a); readFeatures(db,host.nb,partial.features_b);
        std::vector<Match> list(host.nm);
        check(cudaMemcpy(list.data(),compact.p,list.size()*sizeof(Match),cudaMemcpyDeviceToHost));
        for (const auto& m : list) partial.match_list.push_back({static_cast<std::size_t>(m.a),static_cast<std::size_t>(m.b),m.distance,m.second});
        throw StitchFailure("GPU: "+canvasError(host.canvas),std::move(partial));
    }
    const int pixels = host.canvas.width*host.canvas.height;
    const auto panorama_bytes = static_cast<std::size_t>(pixels)*3;
    // Canvas size is only known after P5 copies Status back, so the panorama is not part of the arena plan.
    // V1-V4: a separate cudaMalloc in this call after a cudaMemGetInfo check. V5+: the workspace panorama buffer,
    // which keeps the largest size seen and runs the same check only when it has to grow.
    const auto panorama_start = Steady::now();
    std::optional<Buffer<unsigned char>> panorama_buffer;
    unsigned char* panorama = nullptr;
    if (config.version >= 5) panorama = workspace().panorama(panorama_bytes);
    else {
        std::size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes,&total_bytes));
        if (panorama_bytes > free_bytes)
            throw std::runtime_error("GPU: canvas "+std::to_string(host.canvas.width)+"x"
                +std::to_string(host.canvas.height)+" needs "+std::to_string(panorama_bytes)
                +" device bytes; "+std::to_string(free_bytes)+" available");
        panorama_buffer.emplace(panorama_bytes);
        panorama = panorama_buffer->p;
    }
    out.device_alloc_ms = device_alloc_ms+since(panorama_start);
    out.stage_ms[5] = timer.measure([&] {
        if (config.version >= 4) renderFp32<<<(pixels+255)/256,256>>>(da.rgb.p,a.width,a.height,db.rgb.p,b.width,b.height,status.p,panorama);
        else render<<<(pixels+255)/256,256>>>(da.rgb.p,a.width,a.height,db.rgb.p,b.width,b.height,status.p,panorama);
    });
    if (config.version >= 5) {
        // V5+: D2H straight into the pinned workspace buffer. E2E ends once the whole panorama is in host memory,
        // the same point as V1-V4 (panorama in a host vector). Copying it into PipelineResult for the image writer
        // happens after the E2E mark and is not timed, like the disk write that is excluded for every version.
        const auto output_start = Steady::now();
        unsigned char* host_panorama = workspace().host(panorama_bytes);
        out.host_output_ms = since(output_start);
        out.d2h_ms += timer.measure([&] { check(cudaMemcpyAsync(host_panorama,panorama,panorama_bytes,cudaMemcpyDeviceToHost)); });
        out.e2e_ms = since(begin);
        out.panorama = {host.canvas.width,host.canvas.height,std::vector<std::uint8_t>(host_panorama,host_panorama+panorama_bytes)};
    } else {
        const auto output_start = Steady::now(); // host_output_ms: allocate and zero-fill the host panorama
        out.panorama = {host.canvas.width,host.canvas.height,std::vector<std::uint8_t>(panorama_bytes)};
        out.host_output_ms = since(output_start);
        out.d2h_ms += timer.measure([&] { check(cudaMemcpyAsync(out.panorama.pixels.data(),panorama,panorama_bytes,cudaMemcpyDeviceToHost)); });
        out.e2e_ms = since(begin);
    }
    out.workspace_allocations = (g_workspace ? g_workspace->allocations : 0)-allocations_before;
    for (double time : out.stage_ms) out.kernel_ms += time;
    std::copy(host.model.h.v,host.model.h.v+9,out.H.begin());
    out.keypoints_a = host.na; out.keypoints_b = host.nb; out.matches = host.nm;
    out.inliers = host.model.count; out.ransac_iteration = host.model.iteration; out.reprojection_px = host.model.error/host.model.count;
    // Diagnostic copies are deliberately after the timed pipeline.
    if (config.trace) {
        out.grayscale_hash_a = readGrayscaleHash(da,temporary.p); out.grayscale_hash_b = readGrayscaleHash(db,temporary.p);
        readPyramidHashes(da,out.pyramid_hashes_a); readPyramidHashes(db,out.pyramid_hashes_b);
        readFeatures(da,host.na,out.features_a); readFeatures(db,host.nb,out.features_b);
        std::vector<Match> list(host.nm);
        check(cudaMemcpy(list.data(),compact.p,list.size()*sizeof(Match),cudaMemcpyDeviceToHost));
        for (const auto& m : list) out.match_list.push_back({static_cast<std::size_t>(m.a),static_cast<std::size_t>(m.b),m.distance,m.second});
    }
    return out;
}
} // namespace stitching
