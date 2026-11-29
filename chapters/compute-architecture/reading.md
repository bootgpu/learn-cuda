::bilibili[Chapter 4 video: How a GPU Runs Your Threads]{bvid="BV1wQ1Cz4EnH"}

The video is in Chinese for now; an English version is coming.

This page collects the rules, formulas and parameters from the video, so you can look them up while solving the problems. The last section lists the parameters of the T4 GPU that runs the judge.

## Blocks and SMs

- A GPU is made of many SMs (streaming multiprocessors); the H100 has 132.
- All threads of a block go to the **same** SM: the block starts only when the SM has room for the whole block, and once there it runs to completion; it is never swapped out to make room for blocks waiting in line.
- Blocks not yet on an SM wait in a list; whenever a block finishes on some SM, the next one from the list takes its place.
- Threads in the same block can wait for each other and exchange data through on-chip memory; different blocks cannot synchronize, and their order is not guaranteed. Because blocks don't depend on each other, the same code runs faster on a GPU with more SMs without any change. This is called transparent scalability.

## The Barrier `__syncthreads()`

A thread that reaches `__syncthreads()` stops and waits until every thread in its block has arrived; then they all continue. Threads arrive at different times, and the early ones just sit idle:

```
time of the phase      = the largest time any thread takes to reach the barrier
idle time of thread k  = that largest time − the time thread k takes
```

The closer the threads' workloads, the less time they spend idle.

:::warning
For every `__syncthreads()` in the code, either all threads of a block reach it or none of them do.
:::

```cpp
// Wrong: the if and the else hold two different barriers; neither side can reach the other
if (x[i] < 0) { /* ... */ __syncthreads(); }
else          { /* ... */ __syncthreads(); }

// Right: move it out of the branch so every thread reaches the same barrier
if (x[i] < 0) { /* ... */ } else { /* ... */ }
__syncthreads();
```

Breaking this rule gives undefined behaviour: wrong results, or threads waiting on each other forever (a deadlock). The compiler does not report it. When a barrier sits inside an `if` or a loop, make sure the condition that decides whether, and how many times, a thread gets there is the same for every thread in the block.

A barrier only covers its own block. Threads in different blocks can only wait for each other by waiting for the whole kernel to finish; wider synchronization comes in later chapters.

## Warps: Groups of 32 Threads

An SM cuts a block's threads, in index order, into groups of 32 called warps. The SM executes threads one warp at a time. The warp size is set by the hardware; on every NVIDIA GPU so far it is 32, and a program can query it with `prop.warpSize`.

A 2D or 3D block is first flattened into one row and then cut. The order is row-major: x changes fastest, then y, then z.

```
flattened index      = threadIdx.z × (blockDim.x × blockDim.y) + threadIdx.y × blockDim.x + threadIdx.x
warp it belongs to   = flattened index / 32      (integer division, counting from 0)
warps per block      = ⌈ threads per block / 32 ⌉
```

For example, with `dim3 block(16, 4)`, each row has 16 threads, so two rows make one warp.

::motion{path="learn-cuda/warp-partition"}

When the thread count of a block is not a multiple of 32, the last warp is not full, and its empty slots are still executed as part of a whole warp, which wastes them. That is why block sizes are usually multiples of 32.

## SIMD and Control Divergence

The 32 threads of a warp execute the same instruction at the same time, each on its own data. This is SIMD (single instruction, multiple data). CUDA's model is called SIMT (single instruction, multiple threads): you write what one thread does, and the hardware groups 32 threads to execute together.

When threads of the same warp take different paths, that is **control divergence**. The hardware runs each path in its own pass; in each pass only the threads on that path work, and the rest sit idle:

```cpp
float v = x[i];
if (threadIdx.x < 20) v = v * 2;  // pass 1: threads 0–19 work
else                  v = -v;     // pass 2: threads 20–31 work
x[i] = v;                         // paths merge; all 32 threads run together again
```

::motion{path="learn-cuda/warp-divergence"}

```
SIMD efficiency = threads working in this pass / 32
```

In this example, warp 0's two passes run at 20/32 and 12/32. The warps from thread 32 onwards all take the `else` and do not diverge.

- Divergence only happens inside a warp; it does not slow down other warps.
- If a condition has the same value across every warp, nothing diverges. For example, changing the 20 above to 32 puts the dividing line on a warp boundary, and no warp diverges.
- Loops diverge too: the check before each iteration acts as an `if`. A warp runs as many iterations as its thread with the most iterations, and threads that finish early sit idle for the rest.
- When an `if` condition or a loop count depends on the thread index or on data the thread reads, threads in the same warp may take different paths.
- Bounds check `if (i < n)`: in 1D, only the one warp that `n` cuts through diverges, and none does when `n` is a multiple of 32. A warp entirely past the end has all 32 threads doing nothing; they take the same path, so it does not count as divergence. In 2D, warps that straddle the right or bottom edge of an image have some threads inside and some outside, so they diverge.

The video's measurements on an H100, with half the threads doing A and half doing B: assigned by thread index, every warp diverges and the time is about the sum of "all A" and "all B"; assigned by warp index, nothing diverges and the time is about their average.

:::warning
Since the Volta architecture (2017), the two paths of a divergent warp can interleave, and when they merge again is up to the hardware, with no guarantee. Even within one warp, threads cannot count on running in lockstep: to make a warp's threads wait for each other at some point, use `__syncwarp()`; to make the whole block wait, use `__syncthreads()`.
:::

## Latency Hiding

Reading from device memory takes a long time, and even the result of an arithmetic instruction is not ready right away. Each H100 SM has 4 partitions. A partition executes one warp at a time, but has many warps assigned to it. For each instruction, it picks a warp that is ready to go on and sets aside the ones waiting for data. With enough warps, the compute units are rarely idle, because other warps' work fills the waiting time. This is called latency hiding.

In the figure below, each warp waits 3 steps after every step of work; with 4 warps taking turns, the compute units are never idle:

::motion{path="learn-cuda/latency-hiding"}

Switching warps costs nothing: each warp's registers stay on the SM from the moment its block arrives until it finishes, so nothing needs to be saved and restored the way a CPU does when it switches threads.

## Occupancy

```
occupancy = warps actually resident on the SM / maximum warps the SM can hold
```

When the block size is a multiple of 32, you can count threads instead: threads resident on the SM / max threads per SM.

The number of blocks an SM can hold at once is the smallest of the following. A block must fit whole, so each one is rounded down:

| Limiting resource | Blocks that fit                                                   |
| ----------------- | ----------------------------------------------------------------- |
| Threads           | ⌊ max threads per SM / threads per block ⌋                        |
| Block count       | max blocks per SM                                                 |
| Registers         | ⌊ registers per SM / (threads per block × registers per thread) ⌋ |
| Shared memory     | covered in Chapter 5                                              |

The video's examples (H100: up to 2048 threads, 32 blocks and 65536 registers per SM):

| Threads per block | Registers per thread | Blocks that fit         | Occupancy |
| ----------------- | -------------------- | ----------------------- | --------- |
| 32                | not considered       | 32 (block count limits) | 50%       |
| 768               | not considered       | 2 (threads limit)       | 75%       |
| 1024              | 32                   | 2                       | 100%      |
| 1024              | 33                   | 1 (registers limit)     | 50%       |

- A block that is too small hits the block-count limit first; a block size that does not divide the per-SM thread limit leaves slots that can't be filled. To fill the SM, the block size must be at least "max threads per SM / max blocks per SM" and must divide the max threads per SM. On the H100 that means at least 64 and a divisor of 2048; 128 and 256 are common choices.
- To fill the SM with threads, each thread can use at most "registers per SM / max threads per SM" registers, which is 32 on the H100. How many registers a thread uses is decided by the compiler.

:::tip
Compiling with `-Xptxas -v` makes nvcc print how many registers each thread of each kernel uses; `-maxrregcount=N` limits each thread to at most N registers. Real hardware allocates registers in fixed-size chunks, so for exact numbers use the occupancy calculator in Nsight Compute or `cudaOccupancyMaxActiveBlocksPerMultiprocessor`; the problems in this course use the formulas above.
:::

Higher occupancy is not always faster. Limiting registers can raise occupancy, but variables that no longer fit spill to device memory, which is slow to read and write; and once waiting is already hidden and the compute units are busy, extra warps do not help.

## Querying Device Properties

```cpp
int count;
cudaGetDeviceCount(&count);  // number of GPUs in this machine, numbered from 0
for (int d = 0; d < count; d++) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, d);  // fill prop with GPU d's properties
    printf("%s: compute capability %d.%d\n", prop.name, prop.major, prop.minor);
    printf("SMs %d, warp size %d\n", prop.multiProcessorCount, prop.warpSize);
    printf("max threads per SM %d, max blocks per SM %d, registers per SM %d\n",
           prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor,
           prop.regsPerMultiprocessor);
}
```

| Field                         | Meaning               | H100 (video) | T4 (judge) |
| ----------------------------- | --------------------- | ------------ | ---------- |
| `major`, `minor`              | compute capability    | 9.0          | 7.5        |
| `multiProcessorCount`         | number of SMs         | 132          | 40         |
| `warpSize`                    | warp size             | 32           | 32         |
| `maxThreadsPerBlock`          | max threads per block | 1024         | 1024       |
| `maxThreadsPerMultiProcessor` | max threads per SM    | 2048         | 1024       |
| `maxBlocksPerMultiProcessor`  | max blocks per SM     | 32           | 16         |
| `regsPerMultiprocessor`       | registers per SM      | 65536        | 65536      |

These limits can differ from GPU to GPU; many gaming GPUs, for example, hold at most 1536 threads per SM. To run well on any GPU, a program queries these properties at run time.
