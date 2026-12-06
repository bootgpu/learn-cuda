#include "solution.cu"

// Fixed for this stage: TILE x TILE threads per block, one thread per element of P.
extern "C" void solve(const float* M, const float* N, float* P, int rows, int cols, int inner) {
    dim3 block(TILE, TILE);
    dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    tiledMatMulKernel<<<grid, block>>>(M, N, P, rows, cols, inner);
}
