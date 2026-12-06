#include <cuda_runtime.h>

// solve() launches TILE x TILE threads per block.
constexpr int TILE = 16;

__global__ void tiledMatMulKernel(const float* M, const float* N, float* P, int rows, int cols,
                                  int inner) {
    // TODO: one thread per element of P; load tiles of M and N into shared memory phase by phase
}

// solve() is supplied by the judge (see harness.cu); do not write your own.
