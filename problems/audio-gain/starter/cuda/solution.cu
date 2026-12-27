#include <cuda_runtime.h>

// solve() launches one thread for every four samples: thread i handles samples 4i to 4i + 3.
__global__ void audioGainKernel(const float* samples, float* out, int n, float gain) {
    // TODO: read and write four samples at a time with float4; handle a last group of fewer than four
}

// solve() is supplied by the judge (see harness.cu); do not write your own.
