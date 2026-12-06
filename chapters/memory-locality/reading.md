This page collects the rules, formulas and code from this chapter's video, so you can look them up while solving the problems. The last section lists the parameters of the T4 GPU that runs the judge.

## Arithmetic Intensity

```
arithmetic intensity = operations / bytes read from and written to device memory
threshold            = peak compute / memory bandwidth
limit                = min(peak compute, memory bandwidth × arithmetic intensity)
```

- Below the threshold, data can't be delivered fast enough and bandwidth is the bottleneck: the kernel is **memory-bound**.
- Above the threshold, compute is the bottleneck: the kernel is **compute-bound**.
- A multiplication and an addition each count as one operation, so a multiply-add counts as two. A `float` is 4 bytes.

The H100 in the video: single-precision peak = 16896 compute units × 2 (one multiply-add) × about 1.98 GHz ≈ 66.9 trillion operations per second; memory bandwidth is 3.35 trillion bytes per second (3.35 TB/s); threshold 66.9 / 3.35 ≈ 20.

::motion{path="learn-cuda/roofline"}

| Kernel                                       | Operations / device-memory traffic                                      | Arithmetic intensity         | H100 limit (trillion ops/s) |
| -------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------- | --------------------------- |
| Vector add                                   | per element 1 addition / read 2 and write 1 `float`, 12 bytes           | 1/12 ≈ 0.083                 | 0.28                        |
| Chapter 3 matrix multiplication              | per step 1 multiply-add = 2 / read one `float` each of M and N, 8 bytes | 0.25                         | 0.84 (1.3% of peak)         |
| Matrix multiplication, each value moved once | 2n³ in total / read M and N, write P, 12n² bytes in total               | n / 6, about 341 at n = 2048 | 66.9 (compute-bound)        |

- Vector add measured on the H100 (2.6 × 10⁸ elements per array): 1.17 ms, moving 2.76 trillion bytes per second, 82% of bandwidth. Each value is used only once, so there is no traffic to save; it is already close to the limit.
- The Chapter 3 matrix multiplication is far from its limit because of repeated reads: a value of M is read from device memory separately by every thread computing the same row of P, and a value of N by every thread computing the same column of P.

## Caches

On the H100, the Chapter 3 matrix multiplication (n = 2048, 16 × 16 blocks) takes 3.18 ms, which is 5.4 trillion operations per second: more than 6 times the 0.84 limit. The limit assumes every read goes all the way to device memory; Nsight Compute shows the kernel actually reads only about 33.5 million bytes from device memory, exactly one pass over M and N. The other reads are stopped by caches.

- Each SM has an L1 cache, and the whole GPU shares an L2 cache (over 50 million bytes on the H100, enough to hold M and N).
- A cache only saves the trip to device memory; the number of reads stays the same. 5.4 trillion operations per second is just 8% of peak.
- Caches are managed by hardware: which data stays and which gets evicted is out of the code's control, so how much they help is unpredictable. A CPU core runs only one or two threads at a time, so its cache is almost its own; on a GPU, over two thousand threads on one SM compete for the same L1, so it can't be relied on.
- To guarantee that data stays on chip for reuse, use **shared memory**, which the program manages itself. L1 and shared memory are built from the same on-chip storage: part of it serves as L1, the rest as shared memory.

## CUDA Memory Spaces

::motion{path="learn-cuda/memory-spaces"}

| Memory          | Where                          | Who uses it                                            | Notes                                                                                                                  |
| --------------- | ------------------------------ | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| Registers       | on chip, next to compute units | each thread has its own                                | Fastest; instructions use them directly. Limited: 65536 per SM on the H100, so at most 32 per thread with 2048 threads |
| Shared memory   | on chip                        | one copy shared by the threads of a block              | Fast, but values must be loaded into registers before computing with them                                              |
| Global memory   | device memory                  | all threads read and write; the host copies in and out | What `cudaMalloc` allocates                                                                                            |
| Local memory    | device memory                  | each thread has its own                                | As slow as global memory. Holds arrays declared in a kernel and variables spilled when registers run out               |
| Constant memory | device memory                  | host writes, kernels only read                         | Has its own cache, so reads are fast; 64 KB in total                                                                   |

- The closer to the compute units, the faster. L1 and L2 caches are managed by hardware and can't be used directly from code, so they are not in this table.
- The H100 also has distributed shared memory: blocks in the same cluster can read and write each other's shared memory.

Where a variable lives depends on how it is declared:

| Declaration                         | Lives in               | Scope       | Lifetime                                                       |
| ----------------------------------- | ---------------------- | ----------- | -------------------------------------------------------------- |
| plain variable in a kernel          | register               | thread      | one kernel run                                                 |
| array in a kernel                   | local memory (usually) | thread      | one kernel run                                                 |
| `__shared__` in a kernel            | shared memory          | block       | one kernel run                                                 |
| `__constant__` outside any function | constant memory        | all threads | whole program                                                  |
| `__device__` outside any function   | global memory          | all threads | whole program; what one kernel writes, a later kernel can read |

Scope decides how many copies a variable has. For example, launching 4000 blocks of 256 threads: a plain variable in the kernel has 4000 × 256 = 1,024,000 copies over the whole launch, while a `__shared__` variable has only 4000. These are totals over the launch; they are not all on the SMs at the same time.

## Tiling

Each H100 SM has only 228 KB of shared memory, far too little for a whole matrix (16 MB at n = 2048). The way out is to split the dot product into segments:

```
block of P = Σ (block of M × block of N)     one term per phase
phases     = n / T                           T is the tile width; assume for now that T divides n
```

::motion{path="learn-cuda/tiled-phases"}

- Each block computes one T × T tile of P with T × T threads, one element per thread.
- In each phase, the block loads one tile of M and one tile of N into two T × T shared arrays, `tileM` and `tileN`, each thread loading one value of each. Then every thread uses the two tiles to compute one segment of its dot product and adds it to its `sum`.
- Loading T full rows and T full columns at once doesn't fit: at n = 2048 and T = 32 that is 2 × 32 × 2048 × 4 bytes = 512 KB, more than 228 KB.
- Every value loaded into a tile is used by T threads of the block. Before, each thread read it from global memory itself; now it is loaded once for T threads, so global-memory reads drop to 1 / T. This is a property of the algorithm, and it helps on CPUs too.
- Tiling only pays off when the same value is used by several threads of a block. In matrix addition each value is used once, so tiling saves no reads at all.
- At T = 32 the two tiles take 2 × 32 × 32 × 4 bytes = 8 KB. Within each phase the threads touch only a small piece of data; this is called **locality**. Locality is what lets a small, fast memory stop most of the reads to global memory.
- `sum` stays in a register and keeps accumulating across phases instead of being written back to global memory at each step; this is tiling too, called register tiling.

## The Tiled Kernel

```cpp
constexpr int T = 32;  // tile width

__global__ void tiledMatMulKernel(const float* M, const float* N, float* P, int n) {
    __shared__ float tileM[T][T];
    __shared__ float tileN[T][T];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    float sum = 0.0f;

    for (int phase = 0; phase < (n + T - 1) / T; ++phase) {
        int mCol = phase * T + tx;  // column of M to load
        if (row < n && mCol < n) tileM[ty][tx] = M[row * n + mCol];
        else tileM[ty][tx] = 0.0f;
        int nRow = phase * T + ty;  // row of N to load
        if (nRow < n && col < n) tileN[ty][tx] = N[nRow * n + col];
        else tileN[ty][tx] = 0.0f;
        __syncthreads();  // wait until every thread has loaded, then read

        for (int k = 0; k < T; ++k) {
            sum += tileM[ty][k] * tileN[k][tx];
        }
        __syncthreads();  // wait until every thread is done, then load the next tiles
    }
    if (row < n && col < n) P[row * n + col] = sum;
}

// Launch: T × T threads per block, grid rounded up
dim3 block(T, T);
dim3 grid((n + T - 1) / T, (n + T - 1) / T);
tiledMatMulKernel<<<grid, block>>>(M, N, P, n);
```

The boundary checks (the `if`s and the zero fill) are explained in the Boundaries section below.

Each phase has two `__syncthreads()` calls:

1. **Load, then read**: the values in `tileM` and `tileN` were written by other threads of the block, so the k loop must wait until every thread has finished loading.
2. **Finish, then reload**: the next phase writes new tiles into the same two arrays, so it must wait until every thread is done with the current ones.

:::warning
Whenever a loop reuses the same shared memory, the second barrier can't be dropped: a fast thread that moves on to the next phase overwrites values a slow thread has not read yet.
:::

::motion{path="learn-cuda/missing-barrier"}

Arithmetic intensity after tiling: in each phase, each thread reads 2 `float`s (8 bytes) from global memory and does T multiply-adds (2T operations).

```
arithmetic intensity = 2T / 8 = T / 4
```

At T = 32 that is 8, 32 times the original 0.25. The H100 limit becomes 3.35 × 8 = 26.8 trillion operations per second; 8 is still below the threshold of 20, so the kernel is still memory-bound.

## Measurements

H100, n = 2048:

| Version                           | Limit (trillion ops/s) | Measured (trillion ops/s)   |
| --------------------------------- | ---------------------- | --------------------------- |
| Chapter 3 version, 16 × 16 blocks | 0.84                   | 5.4 (3.18 ms)               |
| Tiled, T = 32                     | 26.8                   | 9.28 (1.85 ms), 1.7× faster |
| cuBLAS                            | —                      | 49.5                        |

- The limit grew 32×, but the measured speed only 1.7×: most of the repeated reads were already stopped by caches. Tiling cuts the read requests to global memory (to 1 / T); the bytes actually read from device memory are about 33.5 million both before and after. Caches help by an unpredictable amount, while tiling guarantees that the data stays on chip for reuse.
- 9.28 is still far from 26.8, because 26.8 only accounts for device memory. Every multiply-add also needs two load instructions to bring two values from shared memory into registers, and every phase waits at two barriers.
- cuBLAS has each thread compute several elements of P. With the same number of threads, T can be larger (T = 128 gives an arithmetic intensity of 32, past the threshold), and values loaded into registers get used several times, cutting the load overhead. Later chapters cover this.
- The choice of T matters: measured, T = 32 is 1.14× faster than T = 16.

## Boundaries

When T does not divide n:

- The phase count must round up: `(n + T - 1) / T`. Plain `n / T` skips the last phase and leaves out the last segment of the dot product.
- The block count also rounds up, so the rightmost and bottom blocks stick out of the matrix and their loads go out of range. There are two kinds:
  - **Past the end of a row**: the flattened index lands at the start of the next row. That value exists, so nothing fails, but the result is silently wrong.
  - **Past the last row**: the index runs off the end of the whole array. What gets read is undefined, and the program may crash.

::motion{path="learn-cuda/tile-boundary"}

In the figure the matrices are 5 × 5 and T = 3; the top-right block is in phase 1. The thread loading row 0, column 5 of M computes index 0 × 5 + 5 = 5, which is really row 1, column 0. The thread loading row 5, column 3 of N computes index 5 × 5 + 3 = 28, while N has only 25 values.

You can't do what Chapter 3 did and `return` at the start of the kernel from threads whose element is outside the matrix:

- Those threads have loading work too, and what they load isn't necessarily out of range. If they skip it, those cells of shared memory never get filled, and other threads in the same row compute wrong results.
- Threads whose element is inside the matrix can still load out of range; a check at the top doesn't cover them.
- A thread that returns early never reaches the `__syncthreads()` calls, breaking the Chapter 4 rule: at every barrier, either all threads of the block reach it or none do.

The right approach is to check every read and write separately, three checks for three accesses:

- Loading M: read only if both the row and column of the value being loaded are less than n; otherwise write 0 into `tileM`. Loading N works the same way.
- Writing P: write only if both `row` and `col` are less than n.
- Filling with 0 works because the extra terms multiply to 0 and don't change the dot product.

For non-square matrices, replace each n with the matching dimension.

## Shared Memory and Occupancy

Like registers, shared memory is allocated per block: once a block is on an SM, its shared memory stays reserved until the block finishes. Here is the Chapter 4 table with its last row filled in:

| Limiting resource | Blocks that fit                                                   |
| ----------------- | ----------------------------------------------------------------- |
| Threads           | ⌊ max threads per SM / threads per block ⌋                        |
| Block count       | max blocks per SM                                                 |
| Registers         | ⌊ registers per SM / (threads per block × registers per thread) ⌋ |
| Shared memory     | ⌊ shared memory per SM / shared memory per block ⌋                |

The video's examples (H100: up to 2048 threads and 228 KB of shared memory per SM):

- For 100% occupancy with 2048 threads, each thread can use at most 228 KB / 2048 ≈ 114 bytes on average.
- The tiled kernel (T = 32): a block of 1024 threads uses 8 KB, only 8 bytes per thread, so an SM holds 2 blocks: 100% occupancy.
- A block of 256 threads using 48 KB: an SM holds only 4 blocks (192 KB), i.e. 1024 threads: 50% occupancy.

Shared memory is a trade-off:

- Using more keeps more reusable data on chip and means fewer global-memory reads.
- Using too much leaves fewer warps to switch between, so waiting on device memory is harder to hide; and the more storage goes to shared memory, the less is left for the L1 cache.

:::tip
With `-Xptxas -v`, nvcc prints not only the registers per thread but also each kernel's statically declared shared memory in bytes (`smem`).
:::

## Dynamic Shared Memory

With the array size fixed by the constant `T`, changing T means editing the code and recompiling. Dynamic shared memory takes its size at launch:

```cpp
__global__ void tiledMatMulKernel(const float* M, const float* N, float* P, int n) {
    extern __shared__ float tiles[];  // no size
    int T = blockDim.x;
    float* tileM = tiles;             // first T * T floats
    float* tileN = tiles + T * T;     // next T * T floats
    // ...rest as before, with one-dimensional indices:
    //   tileM[ty * T + tx] = ...;  tileN[ty * T + tx] = ...;
    //   sum += tileM[ty * T + k] * tileN[k * T + tx];
}

size_t bytes = 2 * T * T * sizeof(float);  // 8 KB at T = 32
tiledMatMulKernel<<<grid, block, bytes>>>(M, N, P, n);
```

- The third value inside the triple angle brackets is the number of bytes of dynamic shared memory per block.
- All `extern __shared__` arrays in a kernel start at the same address, so two separate declarations overlap. Declare one array and split it yourself.
- Pointer arithmetic counts elements: `tiles + T * T` skips T × T `float`s (1024 `float`s, 4 KB, at T = 32), not T × T bytes.
- Since T is only known at run time, a two-dimensional `[T][T]` array can't be declared; flatten the indices yourself.

:::warning
Statically declared shared memory is limited to 48 KB per block. Dynamic shared memory can go beyond 48 KB, but the kernel's limit must be raised before the launch, or the launch fails.
:::

```cpp
size_t bytes = 64 * 1024;
cudaFuncSetAttribute(tiledMatMulKernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);  // raise the limit first
tiledMatMulKernel<<<grid, block, bytes>>>(M, N, P, n);
```

How high it can go is given by `sharedMemPerBlockOptin` in the next section.

## Querying Device Properties

```cpp
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
printf("shared memory per block %zu, per SM %zu, per block opt-in %zu\n",
       prop.sharedMemPerBlock, prop.sharedMemPerMultiprocessor,
       prop.sharedMemPerBlockOptin);
printf("reserved per block %zu\n", prop.reservedSharedMemPerBlock);
printf("max threads per SM %d, max blocks per SM %d\n",
       prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor);
```

| Field                         | Meaning                                                      | H100 (video)    | T4 (judge)    |
| ----------------------------- | ------------------------------------------------------------ | --------------- | ------------- |
| `sharedMemPerBlock`           | default max shared memory per block (bytes)                  | 49152 (48 KB)   | 49152 (48 KB) |
| `sharedMemPerBlockOptin`      | max per block after raising the limit (bytes)                | 232448 (227 KB) | 65536 (64 KB) |
| `sharedMemPerMultiprocessor`  | shared memory per SM (bytes)                                 | 233472 (228 KB) | 65536 (64 KB) |
| `reservedSharedMemPerBlock`   | extra shared memory reserved by the system per block (bytes) | 1024 (1 KB)     | 0             |
| `maxThreadsPerMultiProcessor` | max threads per SM                                           | 2048            | 1024          |
| `maxBlocksPerMultiProcessor`  | max blocks per SM                                            | 32              | 16            |

On the H100 the system reserves another 1 KB of shared memory for every block, so the 48 KB example above really takes 4 × 49 KB = 196 KB, and 4 blocks still fit. The T4 has no such reserve; the problems in this course use the formulas from the previous section.
