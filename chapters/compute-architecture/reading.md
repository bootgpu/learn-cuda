<!-- prettier-ignore -->
::youtube[Chapter 4 video: How a GPU Runs Your Threads]{id="vwHriwXq5tw"}

This page lists what you should be able to do after this chapter, plus the rules and formulas to look up while solving the problems. The judge runs on a T4 GPU; its parameters are in the last section.

## What You Should Be Able to Do

1. Work out how many warps a block is cut into and which warp a given thread falls in.
2. Tell whether a branch or a loop makes a warp diverge, and compute the SIMD efficiency.
3. Work out how long a phase takes up to a barrier, and how long each thread sits idle.
4. Tell whether a `__syncthreads()` inside a branch or a loop is legal; know that threads within one warp need synchronizing too.
5. From the thread count, the block count and registers, work out how many blocks fit on an SM and the occupancy.
6. Explain how occupancy relates to speed.

## Warps: Groups of 32 Threads

An SM cuts a block's threads, in index order, into groups of 32 called warps. The SM executes threads one warp at a time. On every NVIDIA GPU so far the warp size is 32.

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

The 32 threads of a warp execute the same instruction at the same time, each on its own data. This is SIMD (single instruction, multiple data).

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
- Bounds check `if (i < n)`: in 1D, only the one warp that `n` cuts through diverges, and none does when `n` is a multiple of 32. A warp entirely past the end has all 32 threads doing nothing; they take the same path, so it does not count as divergence. In 2D, warps that straddle the right or bottom edge of an image have some threads inside and some outside, so they diverge.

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

A barrier only covers its own block. Threads in different blocks can only wait for each other by waiting for the whole kernel to finish.

:::warning
Since the Volta architecture (2017), the two paths of a divergent warp can interleave, and when they merge again is up to the hardware, with no guarantee. Even within one warp, threads cannot count on running in lockstep: to make a warp's threads wait for each other at some point, use `__syncwarp()`; to make the whole block wait, use `__syncthreads()`.
:::

## Latency Hiding

Reading from device memory takes a long time. Each partition of an SM executes one warp at a time, but has many warps assigned to it; for each instruction, it picks a warp that is ready to go on and sets aside the ones waiting for data. With enough warps, other warps' work fills the waiting time and the compute units are rarely idle. This is called latency hiding.

::motion{path="learn-cuda/latency-hiding"}

## Occupancy

```
occupancy = warps actually resident on the SM / maximum warps the SM can hold
```

When the block size is a multiple of 32, you can count threads instead: threads resident on the SM / max threads per SM.

All threads of a block go to the same SM, and the block holds its resources there until it finishes. The number of blocks an SM can hold at once is the smallest of the following. A block must fit whole, so each one is rounded down:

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

- To fill the SM, the block size must be at least "max threads per SM / max blocks per SM" and must divide the max threads per SM. On the H100 that means at least 64 and a divisor of 2048; 128 and 256 are common choices.
- To fill the SM with threads, each thread can use at most "registers per SM / max threads per SM" registers, which is 32 on the H100. How many registers a thread uses is decided by the compiler.

:::tip
Compiling with `-Xptxas -v` makes nvcc print how many registers each thread uses; `-maxrregcount=N` limits each thread to at most N registers. Real hardware allocates registers in fixed-size chunks; the problems in this course use the formulas above.
:::

Higher occupancy is not always faster. Limiting registers can raise occupancy, but variables that no longer fit spill to device memory, which is slow to read and write; and once waiting is already hidden and the compute units are busy, extra warps do not help.

## Device Properties

Fields returned by `cudaGetDeviceProperties(&prop, d)`:

| Field                         | Meaning               | H100 (video) | T4 (judge) |
| ----------------------------- | --------------------- | ------------ | ---------- |
| `warpSize`                    | warp size             | 32           | 32         |
| `maxThreadsPerBlock`          | max threads per block | 1024         | 1024       |
| `maxThreadsPerMultiProcessor` | max threads per SM    | 2048         | 1024       |
| `maxBlocksPerMultiProcessor`  | max blocks per SM     | 32           | 16         |
| `regsPerMultiprocessor`       | registers per SM      | 65536        | 65536      |
