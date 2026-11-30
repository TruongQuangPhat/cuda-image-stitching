// Shared CPU/device normalized DLT and deterministic RANSAC primitives.
// References: Hartley & Zisserman (2004), Algorithm 4.2; Fischler & Bolles (1981).
// Jacobi rotations follow the existing homography.cpp / Golub & Van Loan (2013).
#pragma once
#include <cmath>
#include <cstdint>
#include <cfloat>
#include "params.h"
#ifdef __CUDACC__
#define STITCH_HD __host__ __device__
#else
#define STITCH_HD
#endif

namespace stitching::geometry {
constexpr int kIterations = params::kIterations;
constexpr int kFeatures = params::kMaxFeatures;
struct PointPair { double ax, ay, bx, by; };
struct Matrix { double v[9]{}; };
struct Model { Matrix h; int count = -1; double error = DBL_MAX; int iteration = 0; };
enum class CanvasFailure { none, insufficient_inliers, singular, horizon, dimensions, budget };
struct Canvas {
    Matrix inverse;
    int width = 0, height = 0;
    double left = 0, top = 0, proposed_width = 0, proposed_height = 0, pixel_budget = 0;
    CanvasFailure failure = CanvasFailure::insufficient_inliers;
    STITCH_HD bool valid() const { return failure == CanvasFailure::none; }
};
STITCH_HD inline double maximum(double a, double b) { return a > b ? a : b; }
STITCH_HD inline double minimum(double a, double b) { return a < b ? a : b; }
STITCH_HD inline bool finite(double x) { return x == x && x <= DBL_MAX && x >= -DBL_MAX; }
STITCH_HD inline double clamp(double x, double low, double high) { return minimum(maximum(x, low), high); }
STITCH_HD inline Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix c;
    for (int r = 0; r < 3; ++r) for (int col = 0; col < 3; ++col)
        for (int k = 0; k < 3; ++k) c.v[r*3+col] += a.v[r*3+k]*b.v[k*3+col];
    return c;
}
STITCH_HD inline bool invert(const Matrix& a, Matrix& b) {
    double norm = 0, h[9];
    for (double value : a.v) {
        if (!finite(value)) return false;
        norm = maximum(norm,fabs(value));
    }
    if (norm == 0) return false;
    for (int i = 0; i < 9; ++i) h[i] = a.v[i]/norm;
    b = {{h[4]*h[8]-h[5]*h[7], h[2]*h[7]-h[1]*h[8], h[1]*h[5]-h[2]*h[4],
          h[5]*h[6]-h[3]*h[8], h[0]*h[8]-h[2]*h[6], h[2]*h[3]-h[0]*h[5],
          h[3]*h[7]-h[4]*h[6], h[1]*h[6]-h[0]*h[7], h[0]*h[4]-h[1]*h[3]}};
    const double d = h[0]*b.v[0]+h[1]*b.v[3]+h[2]*b.v[6];
    const double scale = fabs(h[0]*b.v[0])+fabs(h[1]*b.v[3])+fabs(h[2]*b.v[6]);
    if (!finite(d) || scale == 0 || fabs(d) <= 64*DBL_EPSILON*scale) return false;
    // The adjugate is proportional to the projective inverse.
    double inverse_norm = 0;
    for (double value : b.v) inverse_norm = maximum(inverse_norm,fabs(value));
    for (double& value : b.v) value /= inverse_norm;
    return true;
}
STITCH_HD inline bool project(const Matrix& h, double x, double y, double& px, double& py) {
    const double d = h.v[6]*x+h.v[7]*y+h.v[8];
    const double s = fabs(h.v[6]*x)+fabs(h.v[7]*y)+fabs(h.v[8]);
    if (!finite(d) || fabs(d) <= 64*DBL_EPSILON*s) return false;
    px = (h.v[0]*x+h.v[1]*y+h.v[2])/d;
    py = (h.v[3]*x+h.v[4]*y+h.v[5])/d;
    return finite(px) && finite(py);
}
STITCH_HD inline double error(const Matrix& h, const PointPair& p) {
    double x, y;
    return project(h, p.bx, p.by, x, y) ? hypot(x-p.ax, y-p.ay) : DBL_MAX;
}
STITCH_HD inline bool isInlier(double error_px, double threshold) {
    return error_px < DBL_MAX && error_px <= threshold;
}
STITCH_HD inline double accumulateError(double total, double next) {
    return next <= DBL_MAX-total ? total+next : DBL_MAX;
}

STITCH_HD inline bool jacobi(double* a, double* values, double* vectors) {
    double frob = 0;
    for (int i = 0; i < 81; ++i) { vectors[i] = 0; frob += a[i]*a[i]; }
    for (int i = 0; i < 9; ++i) vectors[i*9+i] = 1;
    const double tolerance = 1e-14*sqrt(frob)+1e-30;
    for (int sweep = 0; sweep < 1000; ++sweep) {
        double off = 0;
        for (int p = 0; p < 9; ++p) for (int q = p+1; q < 9; ++q)
            off = maximum(off, fabs(a[p*9+q]));
        if (off < tolerance) {
            for (int i = 0; i < 9; ++i) { values[i] = a[i*9+i]; if (!finite(values[i])) return false; }
            for (int i = 0; i < 81; ++i) if (!finite(vectors[i])) return false;
            return true;
        }
        for (int p = 0; p < 8; ++p) for (int q = p+1; q < 9; ++q) {
            const double apq = a[p*9+q];
            if (fabs(apq) < tolerance*0.001) continue;
            const double tau = (a[q*9+q]-a[p*9+p])/(2*apq);
            const double t = tau >= 0 ? 1/(tau+sqrt(1+tau*tau)) : 1/(tau-sqrt(1+tau*tau));
            const double c = 1/sqrt(1+t*t), s = t*c;
            a[p*9+p] -= t*apq; a[q*9+q] += t*apq;
            a[p*9+q] = a[q*9+p] = 0;
            for (int r = 0; r < 9; ++r) if (r != p && r != q) {
                const double rp = a[r*9+p], rq = a[r*9+q];
                a[r*9+p] = a[p*9+r] = c*rp-s*rq;
                a[r*9+q] = a[q*9+r] = s*rp+c*rq;
            }
            for (int r = 0; r < 9; ++r) {
                const double rp = vectors[r*9+p], rq = vectors[r*9+q];
                vectors[r*9+p] = c*rp-s*rq; vectors[r*9+q] = s*rp+c*rq;
            }
        }
    }
    return false;
}

// DLT in three steps so the serial path (V0-V6) and the cooperative GPU block (V7) share every formula:
// 1. normalize: centroid of each image, then mean distance to it (Hartley scaling to sqrt(2));
// 2. accumulate: upper triangle of the symmetric 9x9 matrix A^T A, two rows of A per correspondence;
// 3. solve: Jacobi eigenvector of the smallest eigenvalue, residual check, undo the normalization.
// The serial dlt() below adds in a fixed sequential order.
struct Normalization { double mean[4]; double sa, sb; };
constexpr int kDltTerms = 45;
STITCH_HD inline PointPair pointAt(const PointPair* points, const int* indices, int i) {
    return points[indices ? indices[i] : i];
}
STITCH_HD inline void addCentroid(double* sum, const PointPair& p) {
    sum[0] += p.ax; sum[1] += p.ay; sum[2] += p.bx; sum[3] += p.by;
}
STITCH_HD inline void centroid(const double* sum, int count, double* mean) {
    for (int i = 0; i < 4; ++i) mean[i] = sum[i]/count;
}
STITCH_HD inline void addSpread(double* sum, const PointPair& p, const double* mean) {
    sum[0] += hypot(p.ax-mean[0], p.ay-mean[1]); sum[1] += hypot(p.bx-mean[2], p.by-mean[3]);
}
STITCH_HD inline bool scales(const double* spread, int count, Normalization& n) {
    const double da = spread[0]/count, db = spread[1]/count;
    if (!finite(da) || !finite(db) || da < 1e-9 || db < 1e-9) return false;
    n.sa = sqrt(2.0)/da; n.sb = sqrt(2.0)/db;
    return true;
}
STITCH_HD inline void accumulateDlt(double* upper, const PointPair& p, const Normalization& n) {
    const double x = (p.ax-n.mean[0])*n.sa, y = (p.ay-n.mean[1])*n.sa;
    const double u = (p.bx-n.mean[2])*n.sb, v = (p.by-n.mean[3])*n.sb;
    const double rows[18] = {0,0,0,-u,-v,-1,y*u,y*v,y, u,v,1,0,0,0,-x*u,-x*v,-x};
    for (int r = 0; r < 2; ++r) {
        int term = 0;
        for (int i = 0; i < 9; ++i) for (int j = i; j < 9; ++j) upper[term++] += rows[r*9+i]*rows[r*9+j];
    }
}
STITCH_HD inline bool solveDlt(const double* upper, const Normalization& n, Matrix& h) {
    double ata[81], original[81], vectors[81], values[9];
    int term = 0;
    for (int i = 0; i < 9; ++i) for (int j = i; j < 9; ++j) ata[i*9+j] = ata[j*9+i] = upper[term++];
    for (int i = 0; i < 81; ++i) original[i] = ata[i];
    if (!jacobi(ata, values, vectors)) return false;
    int first = 0;
    for (int i = 1; i < 9; ++i) if (values[i] < values[first]) first = i;
    double largest = values[0], second = DBL_MAX;
    for (int i = 0; i < 9; ++i) {
        largest = maximum(largest, values[i]);
        if (i != first) second = minimum(second, values[i]);
    }
    if (largest < 1e-12 || (values[first] < 1e-9*largest && second < 1e-9*largest)) return false;
    double residual = 0;
    Matrix normalized;
    for (int i = 0; i < 9; ++i) {
        normalized.v[i] = vectors[i*9+first];
        double av = 0;
        for (int j = 0; j < 9; ++j) av += original[i*9+j]*vectors[j*9+first];
        const double e = av-values[first]*vectors[i*9+first]; residual += e*e;
    }
    if (sqrt(residual) > 1e-7*largest+1e-10) return false;
    const Matrix inverse_a = {{1/n.sa,0,n.mean[0], 0,1/n.sa,n.mean[1], 0,0,1}};
    const Matrix transform_b = {{n.sb,0,-n.sb*n.mean[2], 0,n.sb,-n.sb*n.mean[3], 0,0,1}};
    h = multiply(inverse_a, multiply(normalized, transform_b));
    double scale = h.v[8];
    if (fabs(scale) <= 1e-12) {
        scale = 0;
        for (int i = 0; i < 9; ++i) scale = maximum(scale, fabs(h.v[i]));
    }
    if (fabs(scale) < 1e-12) return false;
    for (int i = 0; i < 9; ++i) { h.v[i] /= scale; if (!finite(h.v[i])) return false; }
    return true;
}
// Optional indices select a sample/inlier subset without allocating device vectors.
STITCH_HD inline bool dlt(const PointPair* points, int count, const int* indices, Matrix& h) {
    if (count < 4) return false;
    Normalization n;
    double sum[4] = {0,0,0,0}, spread[2] = {0,0}, upper[kDltTerms] = {};
    for (int i = 0; i < count; ++i) addCentroid(sum, pointAt(points, indices, i));
    centroid(sum, count, n.mean);
    for (int i = 0; i < count; ++i) addSpread(spread, pointAt(points, indices, i), n.mean);
    if (!scales(spread, count, n)) return false;
    for (int k = 0; k < count; ++k) accumulateDlt(upper, pointAt(points, indices, k), n);
    return solveDlt(upper, n, h);
}
STITCH_HD inline std::uint32_t random(std::uint32_t& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state;
}
STITCH_HD inline Model hypothesis(const PointPair* points, int count, int iteration) {
    Model model; model.iteration = iteration;
    if (count < 4) return model;
    std::uint32_t seed = 0xC5C14120u ^ (0x9E3779B9u*static_cast<std::uint32_t>(iteration+1));
    if (!seed) seed = 1;
    int selected[4];
    for (int i = 0; i < 4;) {
        const int next = static_cast<int>(random(seed)%static_cast<unsigned>(count));
        bool unique = true;
        for (int j = 0; j < i; ++j) if (selected[j] == next) unique = false;
        if (unique) selected[i++] = next;
    }
    // Reject nearly collinear triples relative to each four-point sample's spread.
    for (int image = 0; image < 2; ++image) {
        double spread = 0;
        for (int i = 0; i < 4; ++i) for (int j = i+1; j < 4; ++j) {
            const auto p = points[selected[i]], q = points[selected[j]];
            const double dx = image ? p.bx-q.bx : p.ax-q.ax;
            const double dy = image ? p.by-q.by : p.ay-q.ay;
            spread = maximum(spread, dx*dx+dy*dy);
        }
        if (spread < 1e-12) return model;
        for (int skip = 0; skip < 4; ++skip) {
            int tri[3], n = 0;
            for (int i = 0; i < 4; ++i) if (i != skip) tri[n++] = selected[i];
            const auto p = points[tri[0]], q = points[tri[1]], r = points[tri[2]];
            const double area = image ? (q.bx-p.bx)*(r.by-p.by)-(q.by-p.by)*(r.bx-p.bx)
                                      : (q.ax-p.ax)*(r.ay-p.ay)-(q.ay-p.ay)*(r.ax-p.ax);
            if (fabs(area) < 1e-6*spread) return model;
        }
    }
    if (dlt(points, 4, selected, model.h)) { model.count = 0; model.error = 0; }
    return model;
}
STITCH_HD inline void score(Model& model, const PointPair* points, int count, double threshold) {
    if (model.count < 0) return;
    model.count = 0; model.error = 0;
    for (int i = 0; i < count; ++i) {
        const double e = error(model.h, points[i]);
        if (isInlier(e,threshold)) { ++model.count; model.error = accumulateError(model.error,e); }
    }
}
STITCH_HD inline bool better(const Model& a, const Model& b) {
    if (a.count != b.count) return a.count > b.count;
    if (a.error != b.error) return a.error < b.error;
    return a.iteration < b.iteration;
}
STITCH_HD inline void refine(Model& model, const PointPair* points, int count, double threshold,
                            int* inliers) {
    int n = 0;
    for (int i = 0; i < count; ++i)
        if (isInlier(error(model.h,points[i]),threshold)) inliers[n++] = i;
    Model candidate; candidate.iteration = model.iteration;
    if (!dlt(points, n, inliers, candidate.h)) return;
    candidate.count = 0; score(candidate, points, count, threshold);
    if (candidate.count >= 4 && (candidate.count > model.count ||
        (candidate.count == model.count && candidate.error <= model.error+1e-4*model.count))) model = candidate;
}
STITCH_HD inline double snapPixelBoundary(double coordinate) {
    const double integer = round(coordinate);
    const double tolerance = 64*DBL_EPSILON*maximum(1,fabs(coordinate));
    return fabs(coordinate-integer) <= tolerance ? integer : coordinate;
}
STITCH_HD inline Canvas canvas(const Matrix& h, int aw, int ah, int bw, int bh) {
    Canvas c;
    c.pixel_budget = minimum(64.0*1024*1024,8*maximum(static_cast<double>(aw)*ah,static_cast<double>(bw)*bh));
    if (!invert(h,c.inverse)) { c.failure = CanvasFailure::singular; return c; }
    double minx = 0, miny = 0, maxx = aw-1.0, maxy = ah-1.0;
    for (int i = 0; i < 4; ++i) {
        const double x = (i&1) ? bw-1.0 : 0, y = (i&2) ? bh-1.0 : 0;
        double px, py;
        if (!project(h,x,y,px,py) || ((h.v[6]*x+h.v[7]*y+h.v[8]) > 0) != (h.v[8] > 0)) {
            c.failure = CanvasFailure::horizon;
            return c;
        }
        minx = minimum(minx,px); miny = minimum(miny,py); maxx = maximum(maxx,px); maxy = maximum(maxy,py);
    }
    // Avoid a spurious extra row/column from roundoff on integer bounds.
    c.left = floor(snapPixelBoundary(minx)); c.top = floor(snapPixelBoundary(miny));
    const double w = c.proposed_width = ceil(snapPixelBoundary(maxx))-c.left+1;
    const double height = c.proposed_height = ceil(snapPixelBoundary(maxy))-c.top+1;
    if (!finite(w) || !finite(height) || w < 1 || height < 1) {
        c.failure = CanvasFailure::dimensions;
        return c;
    }
    if (w > c.pixel_budget/height) { c.failure = CanvasFailure::budget; return c; }
    c.width = static_cast<int>(w); c.height = static_cast<int>(height);
    c.failure = CanvasFailure::none;
    return c;
}
STITCH_HD inline Canvas finalizeRefinement(Model& best, const PointPair* points, int count,
                                           double threshold, int* inliers, int aw, int ah, int bw, int bh) {
    if (best.count < 4) return {};
    const Canvas original = canvas(best.h,aw,ah,bw,bh);
    Model refined = best;
    refine(refined,points,count,threshold,inliers);
    const Canvas candidate = canvas(refined.h,aw,ah,bw,bh);
    if (candidate.valid()) { best = refined; return candidate; }
    return original;
}
STITCH_HD inline bool sample(const unsigned char* rgb, int width, int height,
                            double x, double y, double* color, double& weight) {
    const double eps = 64*DBL_EPSILON*maximum(width,height);
    if (x < -eps || y < -eps || x > width-1+eps || y > height-1+eps) return false;
    x = clamp(x,0,width-1); y = clamp(y,0,height-1);
    const int x0 = static_cast<int>(floor(x)), y0 = static_cast<int>(floor(y));
    const int x1 = x0+1 < width ? x0+1 : x0, y1 = y0+1 < height ? y0+1 : y0;
    const double fx = x-x0, fy = y-y0;
    for (int ch = 0; ch < 3; ++ch) {
        const double top = (1-fx)*rgb[(y0*width+x0)*3+ch]+fx*rgb[(y0*width+x1)*3+ch];
        const double bottom = (1-fx)*rgb[(y1*width+x0)*3+ch]+fx*rgb[(y1*width+x1)*3+ch];
        color[ch] = round((1-fy)*top+fy*bottom);
    }
    // Analytic distance to the source border: same feather rule on CPU and GPU.
    weight = minimum(minimum(x+1,width-x),minimum(y+1,height-y));
    return true;
}
STITCH_HD inline void renderPixel(const unsigned char* a, int aw, int ah,
                                 const unsigned char* b, int bw, int bh,
                                 const Canvas& c, int index, unsigned char* out) {
    const double ax = index%c.width+c.left, ay = index/c.width+c.top;
    double ca[3]{}, cb[3]{}, wa = 0, wb = 0, bx, by;
    const bool va = sample(a,aw,ah,ax,ay,ca,wa);
    const bool vb = project(c.inverse,ax,ay,bx,by) && sample(b,bw,bh,bx,by,cb,wb);
    for (int ch = 0; ch < 3; ++ch) {
        const double value = va && vb ? (wa*ca[ch]+wb*cb[ch])/(wa+wb) : (va ? ca[ch] : (vb ? cb[ch] : 0));
        out[index*3+ch] = static_cast<unsigned char>(clamp(round(value),0,255));
    }
}
} // namespace stitching::geometry
