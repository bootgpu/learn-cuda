#include <cuda_runtime.h>

// solve() launches TILE x TILE threads per block.
constexpr int TILE = 16;

__global__ void similarityKernel(const float* A, const float* B, float* S, int m, int n, int d) {
    // TODO: one thread per element of S; load tiles of A and B into shared memory phase by phase
}

// solve() is supplied by the judge (see harness.cu); do not write your own.
