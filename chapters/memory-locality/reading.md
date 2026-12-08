<!-- prettier-ignore -->
::youtube[Chapter 5 video: Shared Memory & Tiled Matrix Multiplication]{id="80Mh-27rvZs"}

This page lists what you should be able to do after this chapter, plus the rules, formulas and code to look up while solving the problems. The judge runs on a T4 GPU; its parameters are in the last section.

## What You Should Be Able to Do

1. Count the operations and the bytes read from and written to device memory in a kernel, compute its arithmetic intensity, tell whether it is limited by bandwidth or by compute, and compute its performance limit.
2. Say which memory each variable of a kernel lives in, who can use it, and how many copies there are over one launch.
3. Tell whether a kernel can cut its global-memory reads by using shared memory.
4. Write tiled matrix multiplication: work out the number of phases, which value each thread loads in each phase, and how many times one value is read from global memory after tiling.
5. Place the two `__syncthreads()` calls correctly and say what goes wrong without each one.
6. When the matrix dimensions are not multiples of the tile width, keep every read and write in range without changing the result.
7. Work out how shared-memory use limits occupancy; with dynamic shared memory, get the byte count in the launch and the start of each array right.

## Arithmetic Intensity and the Performance Limit

```
arithmetic intensity = operations / bytes read from and written to device memory
threshold            = peak compute / memory bandwidth
limit                = min(peak compute, memory bandwidth × arithmetic intensity)
```

- A multiplication and an addition each count as one operation, so a multiply-add counts as two. A `float` is 4 bytes.
- Below the threshold, data can't be delivered fast enough and bandwidth is the bottleneck: the kernel is **memory-bound**. Above it, compute is the bottleneck: the kernel is **compute-bound**.
- The byte count assumes every read and write goes all the way to device memory. In practice the L1 and L2 caches stop some of the repeated reads, so a measurement can exceed this limit; but caches are managed by hardware, and how much they stop is unpredictable.

The H100 in the video: peak compute 66.9 trillion operations per second, memory bandwidth 3.35 trillion bytes per second, threshold 66.9 / 3.35 ≈ 20.

::motion{path="learn-cuda/roofline"}

| Kernel                                       | Operations / device-memory traffic                                      | Arithmetic intensity         | H100 limit (trillion ops/s) |
| -------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------- | --------------------------- |
| Vector add                                   | per element 1 addition / read 2 and write 1 `float`, 12 bytes           | 1/12 ≈ 0.083                 | 0.28                        |
| Chapter 3 matrix multiplication              | per step 1 multiply-add = 2 / read one `float` each of M and N, 8 bytes | 0.25                         | 0.84 (1.3% of peak)         |
| Matrix multiplication, each value moved once | 2n³ in total / read M and N, write P, 12n² bytes in total               | n / 6, about 341 at n = 2048 | 66.9 (compute-bound)        |

The Chapter 3 matrix multiplication is far from its limit because of repeated reads: a value of M is read from device memory separately by every thread computing the same row of P, and a value of N by every thread computing the same column of P.

## Memory and Variables

::motion{path="learn-cuda/memory-spaces"}

| Memory          | Where                          | Who uses it                                            | Notes                                                                                                    |
| --------------- | ------------------------------ | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------- |
| Registers       | on chip, next to compute units | each thread has its own                                | Fastest; limited, and using more lowers occupancy (Chapter 4)                                            |
| Shared memory   | on chip                        | one copy shared by the threads of a block              | Fast, but values must be loaded into registers before computing with them                                |
| Global memory   | device memory                  | all threads read and write; the host copies in and out | What `cudaMalloc` allocates                                                                              |
| Local memory    | device memory                  | each thread has its own                                | As slow as global memory. Holds arrays declared in a kernel and variables spilled when registers run out |
| Constant memory | device memory                  | host writes, kernels only read                         | Has its own cache, so reads are fast; 64 KB in total                                                     |

Where a variable lives depends on how it is declared:

| Declaration                         | Lives in               | Scope       | Lifetime                                                       |
| ----------------------------------- | ---------------------- | ----------- | -------------------------------------------------------------- |
| plain variable in a kernel          | register               | thread      | one kernel run                                                 |
| array in a kernel                   | local memory (usually) | thread      | one kernel run                                                 |
| `__shared__` in a kernel            | shared memory          | block       | one kernel run                                                 |
| `__constant__` outside any function | constant memory        | all threads | whole program                                                  |
| `__device__` outside any function   | global memory          | all threads | whole program; what one kernel writes, a later kernel can read |

Scope decides how many copies a variable has. For example, launching 4000 blocks of 256 threads: a plain variable in the kernel has 4000 × 256 = 1,024,000 copies in total, while a `__shared__` variable has only 4000. These are totals over the launch; they are not all on the SMs at the same time.

## Tiling

Shared memory can't hold a whole matrix, so the dot product is split into segments: each phase loads one tile and computes one segment.

```
tile of P = Σ (tile of M × tile of N)     one term per phase
phases    = n / T                         T is the tile width; round up when T doesn't divide n
```

::motion{path="learn-cuda/tiled-phases"}

- Each block computes one T × T tile of P with T × T threads, one element per thread.
- In each phase, the block loads one tile of M and one tile of N into two T × T shared arrays, `tileM` and `tileN`, each thread loading one value of each. Then every thread uses the two tiles to compute one segment of its dot product and adds it to its `sum`.
- Every value loaded into a tile is used by T threads of the block. Before, each thread read it from global memory itself; now it is loaded once for T threads, so global-memory reads drop to 1 / T.
- **Prerequisite**: the same value must be used by several threads of a block. If each value is used by only one thread (matrix addition, for example), loading it into shared memory saves no reads at all.

The arithmetic intensity after tiling, still assuming every read goes to device memory: in each phase, each thread reads 2 `float`s (8 bytes) from global memory and does T multiply-adds (2T operations).

```
arithmetic intensity = 2T / 8 = T / 4
```

At T = 32 that is 8, 32 times the original 0.25; but 8 is still below the H100 threshold of 20, so the kernel is still memory-bound.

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

### The Two Barriers

1. **Load, then read**: the values in `tileM` and `tileN` were written by other threads of the block, so the k loop must wait until every thread has finished loading.
2. **Finish, then reload**: the next phase writes new tiles into the same two arrays, so it must wait until every thread is done with the current ones.

::motion{path="learn-cuda/missing-barrier"}

:::warning
Whenever a loop reuses the same shared memory, the second barrier can't be dropped: a fast thread that moves on to the next phase overwrites values a slow thread has not read yet.
:::

### Boundaries

When T does not divide n, the phase count must be written `(n + T - 1) / T`; plain `n / T` skips the last phase and leaves out the last segment of the dot product. The block count also rounds up, so the rightmost and bottom blocks stick out of the matrix and their loads go out of range. There are two kinds:

- **Past the end of a row**: the flattened index lands at the start of the next row. That value exists, so nothing fails, but the result is silently wrong.
- **Past the last row**: the index runs off the end of the whole array. What gets read is undefined, and the program may crash.

::motion{path="learn-cuda/tile-boundary"}

In the figure the matrices are 5 × 5 and T = 3; the top-right block is in phase 1. The thread loading row 0, column 5 of M computes index 0 × 5 + 5 = 5, which is really row 1, column 0. The thread loading row 5, column 3 of N computes index 5 × 5 + 3 = 28, while N has only 25 values.

The right approach is to check every read and write separately:

- Loading M: read only if both the row and the column of the value being loaded are in range; otherwise write 0 into `tileM`. Loading N works the same way. The extra terms multiply to 0 and don't change the dot product.
- Writing P: write only if both `row` and `col` are in range.

:::warning
You can't do what Chapter 3 did and `return` at the start of the kernel from threads whose element is outside the matrix: those threads have loading work too, and if they leave, those cells of shared memory never get filled; they also never reach the `__syncthreads()` calls, breaking the Chapter 4 barrier rule. And threads whose element is inside the matrix can still load out of range, which a check at the top doesn't cover.
:::

When the matrices aren't square, the row count of P, the column count of P, and the dot-product length can all differ, so each n in the code becomes one of these three, depending on what it measures: check every read and write against the matrix being accessed.

## Shared Memory and Occupancy

Like registers, shared memory is allocated per block: once a block is on an SM, its shared memory stays reserved until the block finishes. Here is the Chapter 4 table with its last row filled in; take the smallest block count of the rows:

| Limiting resource | Blocks that fit                                                                 |
| ----------------- | ------------------------------------------------------------------------------- |
| Threads           | ⌊ max threads per SM / threads per block ⌋                                      |
| Block count       | max blocks per SM                                                               |
| Registers         | ⌊ registers per SM / (threads per block × registers per thread) ⌋               |
| Shared memory     | ⌊ shared memory per SM / (shared memory per block + system reserve per block) ⌋ |

The system reserve is 1 KB per block on the H100 and 0 on the T4. The video's examples (H100: up to 2048 threads and 228 KB of shared memory per SM):

- The tiled kernel (T = 32): a block of 1024 threads uses 8 KB. Shared memory fits ⌊ 228 / 9 ⌋ = 25 blocks, threads only 2; take 2, so occupancy is 100%.
- A block of 256 threads using 48 KB: shared memory fits only ⌊ 228 / 49 ⌋ = 4 blocks, i.e. 1024 threads: 50% occupancy.

## Dynamic Shared Memory

With the array size fixed by a constant, changing T means editing the code and recompiling. Dynamic shared memory takes its size at launch:

```cpp
__global__ void tiledMatMulKernel(const float* M, const float* N, float* P, int n) {
    extern __shared__ float tiles[];  // no size
    int T = blockDim.x;
    float* tileM = tiles;             // first T * T floats
    float* tileN = tiles + T * T;     // next T * T floats
    // ...rest as before, with tileM[ty][tx] rewritten as tileM[ty * T + tx], and so on
}

size_t bytes = 2 * T * T * sizeof(float);  // 8 KB at T = 32
tiledMatMulKernel<<<grid, block, bytes>>>(M, N, P, n);
```

- The third value inside the triple angle brackets is the number of **bytes** of dynamic shared memory per block.
- All `extern __shared__` arrays in a kernel start at the same address, so two separate declarations overlap. Declare one array and split it yourself.
- Pointer arithmetic counts **elements**: `tiles + T * T` skips T × T `float`s, not T × T bytes.
- Since T is only known at run time, a two-dimensional `[T][T]` array can't be declared; flatten the indices yourself.

:::warning
By default a block can use at most 48 KB of shared memory. Dynamic shared memory can go beyond 48 KB, but before the launch the kernel's limit must be raised with `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`, or the launch fails. How high it can go is given by `sharedMemPerBlockOptin` in the next section.
:::

## Device Properties

Fields returned by `cudaGetDeviceProperties`:

| Field                         | Meaning                                                      | H100 (video)    | T4 (judge)    |
| ----------------------------- | ------------------------------------------------------------ | --------------- | ------------- |
| `sharedMemPerBlock`           | default max shared memory per block (bytes)                  | 49152 (48 KB)   | 49152 (48 KB) |
| `sharedMemPerBlockOptin`      | max per block after raising the limit (bytes)                | 232448 (227 KB) | 65536 (64 KB) |
| `sharedMemPerMultiprocessor`  | shared memory per SM (bytes)                                 | 233472 (228 KB) | 65536 (64 KB) |
| `reservedSharedMemPerBlock`   | extra shared memory reserved by the system per block (bytes) | 1024 (1 KB)     | 0             |
| `maxThreadsPerMultiProcessor` | max threads per SM                                           | 2048            | 1024          |
| `maxBlocksPerMultiProcessor`  | max blocks per SM                                            | 32              | 16            |
