#include "solution.cu"

// Fixed for this stage: TILE x TILE threads per block, one thread per element of S.
extern "C" void solve(const float* A, const float* B, float* S, int m, int n, int d) {
    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
    similarityKernel<<<grid, block>>>(A, B, S, m, n, d);
}
