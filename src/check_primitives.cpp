// Independent checks for CPU reference primitives shared with the CUDA pipeline.
#include "geometry.h"
#include "matching.h"
#include "orb.h"
#include <cassert>
#include <iomanip>
#include <iostream>

namespace orb = stitching::orb;
namespace geo = stitching::geometry;
namespace matching = stitching::matching;

void checkFeatures() {
    const std::uint8_t rgb[] = {255,0,0, 0,255,0, 0,0,255, 255,255,255, 0,0,0};
    assert(orb::toGrayscale(rgb,5,1,3).pixels == std::vector<std::uint8_t>({77,149,29,255,0}));
    orb::GrayImage impulse{5,5,std::vector<std::uint8_t>(25)};
    impulse.pixels[12] = 255;
    assert(orb::smooth(impulse).pixels == std::vector<std::uint8_t>({
        1,4,6,4,1, 4,16,24,16,4, 6,24,36,24,6, 4,16,24,16,4, 1,4,6,4,1
    }));
    assert(orb::smooth({2,1,{255,0}}).pixels == std::vector<std::uint8_t>({175,80}));

    orb::GrayImage image{641,361,std::vector<std::uint8_t>(641*361)};
    std::uint32_t state = 0x3456789u;
    for (auto& pixel : image.pixels) {
        state = 1664525u*state + 1013904223u;
        pixel = static_cast<std::uint8_t>(state >> 24);
    }
    const auto detection = orb::detect(image);
    const auto described = orb::describe(detection);
    int inspected = 0;
    for (std::size_t i = 0; i < detection.keypoints.size(); ++i) {
        auto local = detection.keypoints[i];
        const auto& level = detection.pyramid[local.octave];
        const double x = (local.x+0.5)*level.image.width/image.width-0.5;
        const double y = (local.y+0.5)*level.image.height/image.height-0.5;
        assert(std::abs(x-std::round(x)) < 1e-4);
        assert(std::abs(y-std::round(y)) < 1e-4);
        if (local.octave == 0 || inspected >= 64) continue;
        local.x = static_cast<float>(std::round(x));
        local.y = static_cast<float>(std::round(y));
        local.octave = 0;
        const auto direct = orb::describe({{{level.image,1}}, {local}});
        assert(direct.descriptors[0].bytes == described.descriptors[i].bytes);
        assert(direct.keypoints[0].angle_rad == described.keypoints[i].angle_rad);
        ++inspected;
    }
    assert(inspected == 64);

    orb::DescriptionResult a, b;
    a.keypoints.resize(2); a.descriptors.resize(2);
    b.keypoints.resize(2); b.descriptors.resize(2);
    a.descriptors[1].bytes[0] = 1;
    b.descriptors[1].bytes.fill(255);
    matching::MatchingConfig config;
    assert(matching::match(a,b,config).matches.size() == 2);
    config.cross_check = true;
    const auto matches = matching::match(a,b,config).matches;
    assert(matches.size() == 1 && matches[0].index_a == 0 && matches[0].index_b == 0);
}

void checkGeometry() {
    const geo::Matrix identity{{1,0,0, 0,1,0, 0,0,1}};
    const geo::Matrix large{{1,0,5000, 0,1,2360, 0,0,1}};
    const auto canvas = geo::canvas(large,3840,2160,3840,2160);
    assert(canvas.valid() && canvas.width == 8840 && canvas.height == 4520);
    assert(canvas.width*canvas.height > 32*1024*1024);
    assert(geo::canvas(large,100,100,100,100).failure == geo::CanvasFailure::budget);
    assert(geo::canvas({{1,0,0, 0,1,0, -0.02,0,1}},100,100,100,100).failure == geo::CanvasFailure::horizon);
    assert(geo::canvas({{1,0,0, 0,0,0, 0,0,1}},100,100,100,100).failure == geo::CanvasFailure::singular);
    auto translation = identity;
    translation.v[2] = 30+1e-12;
    assert(geo::canvas(translation,400,300,400,300).width == 430);
    translation.v[2] = 30+1e-6;
    assert(geo::canvas(translation,400,300,400,300).width == 431);
    geo::Matrix almost_zero = large, inverse;
    for (double& value : almost_zero.v) value *= 1e-200;
    assert(geo::invert(almost_zero,inverse));
    double x, y;
    assert(geo::project(inverse,5023,2397,x,y));
    assert(std::abs(x-23) < 1e-10 && std::abs(y-37) < 1e-10);
    geo::Model invalid{{},0,0};
    const geo::PointPair p{0,0,0,0};
    geo::score(invalid,&p,1,DBL_MAX);
    assert(invalid.count == 0 && invalid.error == 0);
    assert(geo::accumulateError(0.75*DBL_MAX,0.75*DBL_MAX) == DBL_MAX);

    geo::PointPair points[9];
    for (int i = 0; i < 9; ++i) {
        const double u = 10+12*(i%3), v = 10+11*(i/3), d = 1-0.0099*u;
        points[i] = {u/d,v/d,u,v};
    }
    int indices[9];
    geo::Model model{identity,0,0};
    geo::score(model,points,9,100);
    auto fitted = model;
    geo::refine(fitted,points,9,100,indices);
    assert(fitted.count == 9 && fitted.error < 1e-9);
    assert(geo::canvas(fitted.h,100,100,100,100).failure == geo::CanvasFailure::budget);
    assert(geo::finalizeRefinement(model,points,9,100,indices,100,100,100,100).valid());
    assert(model.h.v[0] == 1 && model.h.v[6] == 0);

    // Independent NumPy SVD checks the same noisy fixture in check_final.py.
    for (int i = 0; i < 9; ++i) {
        const double u = 100+75*(i%3), v = 50+70*(i/3), d = 1+0.0007*u-0.0004*v;
        points[i] = {(1.01*u+0.08*v+12)/d + ((i*7)%5-2)*0.1,
                     (-0.04*u+0.97*v-8)/d + ((i*3)%7-3)*0.07,u,v};
    }
    geo::Matrix noisy;
    assert(geo::dlt(points,9,nullptr,noisy));
    std::cout << std::setprecision(17);
    for (double value : noisy.v) std::cout << value << ' ';
    std::cout << '\n';
}

int main() {
    checkFeatures();
    checkGeometry();
}
