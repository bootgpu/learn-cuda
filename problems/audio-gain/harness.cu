#include "solution.cu"

// Fixed for this stage: 256 threads per block, one thread for every four samples.
extern "C" void solve(const float* samples, float* out, int n, float gain) {
    int threads = 256;
    int quads = (n + 3) / 4;
    int blocks = (quads + threads - 1) / threads;
    audioGainKernel<<<blocks, threads>>>(samples, out, n, gain);
}
