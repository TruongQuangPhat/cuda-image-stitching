// Authors: HUỲNH TẤN PHƯỚC (23120334), integration.
// CPU entry point for V0, compiled with g++ -x c++.

#include "versions.h"
#include "cuda_utils.cuh"
#ifdef STITCHING_FINAL
#include "pipeline.h"
#endif

int main(int argc, char** argv) {
#ifdef STITCHING_FINAL
    return stitching::runFinal(argc, argv);
#else
    return stitching::runV0(argc, argv);
#endif
}
