<!-- video placeholder: ::youtube[Chapter 6 video: Memory Coalescing & Thread Coarsening]{id="…"} — add once the video is uploaded -->

This page lists what you should be able to do after this chapter, plus the rules, formulas and code to look up while solving the problems.

## What You Should Be Able to Do

1. Work out from the indices how many segments one read or write instruction of a warp moves, and tell whether it is coalesced.
2. When the order data is stored in doesn't match the order the computation needs it in, use corner turning to keep global-memory reads coalesced.
3. Work out how many threads of a warp queue up on the same shared-memory bank, and remove bank conflicts with padding.
4. Read and write with `float4`, keep the addresses aligned, and handle a tail of fewer than four values.
5. When coarsening threads, decide which pieces each thread takes so that reads stay coalesced.
6. Tell whether a small array in a kernel lives in registers or in local memory, and control loop unrolling with `#pragma unroll`.
7. Explain how double buffering takes turns with shared memory, and what each `__syncthreads()` guards against.

## Memory Coalescing

- The 32 threads of a warp execute the same read or write instruction together. The hardware looks at the 32 addresses as a group: data moves from device memory in segments of 32 bytes, that is 8 `float`s, and it moves as many segments as the addresses fall into.
- Grouping a warp's accesses into as few segments as possible is called **memory coalescing**. Writes to global memory work the same way.
- How warps are formed (Chapter 4): a block is flattened with `threadIdx.x` changing fastest, and every 32 threads form a warp.
- Memory from `cudaMalloc` starts aligned, at the beginning of a segment.

When a warp reads 32 `float`s:

| Addresses the 32 threads read                 | Segments                                           |
| --------------------------------------------- | -------------------------------------------------- |
| 32 adjacent values (128 bytes)                | 4                                                  |
| every 2nd value                               | 8                                                  |
| every 4th value                               | 16                                                 |
| every 8th value, or farther apart             | 32 (one segment per thread, the most there can be) |
| the same value for the whole warp             | 1                                                  |
| 32 adjacent values, starting 1 value too late | 5                                                  |

::motion{path="learn-cuda/coalesced-segments"}

To check an access: take one warp, write down which variables are the same across its 32 threads and which go up by 1, fix the loop variable at one iteration, and see how far apart the indices of neighbouring threads are.

Example from the video: the Chapter 3 matrix multiplication with 32 × 32 blocks. A warp is exactly one row of the block: `row` is the same, `col` goes up by 1, and within an iteration `k` is the same.

- Reading `N[k * n + col]`: adjacent indices, 4 segments, coalesced.
- Reading `M[row * n + k]`: the whole warp reads one value, 1 segment.
- With N stored column-major, row r, column c sits at index c × (number of rows) + r, which is c × n + r for a square matrix, and reading `N[col * n + k]` puts neighbouring threads n values apart: 32 segments, each used for only 4 bytes.

When an access isn't coalesced, there are three fixes: change which thread handles which data, so that neighbouring threads access neighbouring addresses; change how the data is stored, for example convert it to row-major first; or load it into shared memory with coalesced reads, then take the values from shared memory in the order the computation needs.

## Corner Turning

The Chapter 5 tiled kernel (n × n square matrices):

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
```

The line that loads N, with `nRow` substituted in:

```cpp
tileN[ty][tx] = N[(phase * T + ty) * n + col];
```

Within a warp, `ty` is the same and `tx` goes up by 1, so the warp loads neighbouring values in one row of this tile of N. When N is row-major these values are adjacent and the read is coalesced; when N is column-major, neighbouring columns of a row are n values apart and it isn't.

**Corner turning**: swap the roles of `tx` and `ty`, so that thread (tx, ty) loads the value at row tx, column ty of the tile instead. In column-major storage the values of a column are adjacent, so a warp now loads 32 neighbouring values of one column and the read is coalesced. That value belongs at row tx, column ty, so it is written to `tileN[tx][ty]`. `tileN` ends up holding exactly the same values as before, and the dot-product line doesn't change:

```cpp
sum += tileM[ty][k] * tileN[k][tx];
```

With N column-major, the two lines that load N become (the tile's first column is `blockIdx.x * T`):

```cpp
int nRow = phase * T + tx;       // row of N to load
int nCol = blockIdx.x * T + ty;  // column of N to load
if (nRow < n && nCol < n) tileN[tx][ty] = N[nCol * n + nRow];  // column × rows + row
else tileN[tx][ty] = 0.0f;
```

::motion{path="learn-cuda/corner-turning"}

:::warning
After corner turning, a warp writes one column of `tileN`. With `tileN` declared as `[T][T]` and T = 32, the 32 values of a column all sit in the same bank, so the shared-memory writes queue up and use up the time saved on global reads. Pair it with the padding in the next section.
:::

## Shared Memory Banks and Padding

- Shared memory is on chip and isn't moved in segments the way device memory is; its rule is about banks.
- Shared memory is divided into 32 banks, and each bank can read or write one word (4 bytes) at a time. Consecutive words go into consecutive banks; after bank 31 it wraps back to bank 0.
- If the threads of a warp fall on 32 different banks, the access completes in one go.
- If several threads fall on **different addresses** in the same bank, they queue up one after another and take that many times as long. This is a **bank conflict**.
- If several threads read the **same address**, it is read once and sent to all of them. This is a broadcast, not a conflict.

```
bank = word index % 32
row r, column c of a 2D array tile[rows][W]:  word index = r × W + c
```

Example from the video: `__shared__ float tileN[32][32];`. Each step down a row adds 32 to the word index and leaves the bank unchanged, so the 32 values of a column all sit in one bank. Pad each row with one extra column and each step down adds 33, so the bank shifts by one and the 32 values of a column land on 32 different banks:

```cpp
__shared__ float tileN[T][T + 1];  // the extra column holds no data
```

::motion{path="learn-cuda/bank-padding"}

Padding only changes the declaration; every `tileN[r][c]` stays as it is. The cost is one extra word of shared memory per row.

In general, with W words per row, each step down a row shifts the bank by W % 32. When a warp reads or writes one column, step through the 32 threads by that amount and count which banks they land on.

Doing this reveals a pattern: of the 32 values in a column, each bank that gets used holds gcd(W, 32) of them, and that is the degree of the conflict (how many times the accesses queue up). W = 32 gives a 32-way conflict, W = 33 none, W = 34 2-way, W = 48 16-way. So padding should make W odd.

## float4

`float4` packs 4 adjacent `float`s into one 16-byte value, so one instruction reads or writes 4 numbers. Use the pointer as a `float4` pointer, and each step of the index moves 4 `float`s along. Vector addition from the video:

```cpp
__global__ void vecAddKernel(const float* a, const float* b, float* c, int n) {
    const float4* a4 = (const float4*)a;
    const float4* b4 = (const float4*)b;
    float4* c4 = (float4*)c;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 4) {  // n / 4 float4s in total
        float4 x = a4[i], y = b4[i];
        c4[i] = make_float4(x.x + y.x, x.y + y.y,
                            x.z + y.z, x.w + y.w);
    }
    // when n isn't a multiple of 4, the last n % 4 values are not handled here
}
```

- **Alignment**: the address of a `float4` read or write must be a multiple of 16 bytes. `cudaMalloc` returns an aligned start, so reading one `float4` after another from the start of the array is fine; starting partway in, for example 1 value later, gives an address that isn't a multiple of 16.
- **Tail**: when n isn't divisible by 4, the last 1 to 3 values can't make up a whole `float4` and must be read and written separately as plain `float`s.

::motion{path="learn-cuda/float4-tail"}

:::warning
A misaligned address stops the kernel with an error; it doesn't just run slower. Reading and writing the tail as a `float4` too goes past the end of the array.
:::

## Thread Coarsening

Having one thread do several pieces of work is called **thread coarsening**. Reads and computation that the pieces can share are done only once.

### Which Pieces Each Thread Takes

Rule: within one loop iteration, neighbouring threads still handle neighbouring elements.

- Example from the video: in vector addition each thread does 4 pieces, one per loop iteration. If each thread handles 4 consecutive elements, neighbouring threads are 4 values apart within an iteration and a warp moves 16 segments: not coalesced.
- The right arrangement: in each iteration, every thread of the grid takes one value, so together they take one contiguous stretch; to get its next piece, each thread skips ahead by the total number of threads in the grid.
- `float4` also gives each thread 4 consecutive values, but one instruction fetches all 4 at once, so a warp reads one large contiguous block and stays coalesced.

In code (the array has exactly 4 × stride elements):

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;  // global index
int stride = gridDim.x * blockDim.x;            // threads in the whole grid
for (int j = 0; j < 4; ++j)
    c[j * stride + i] = a[j * stride + i] + b[j * stride + i];  // neighbours 1 apart in an iteration: coalesced
// 4 consecutive values per thread would be a[4 * i + j]: neighbours 4 apart, 16 segments
```

For any n, the general form is the **grid-stride loop**: each thread starts at its global index and jumps ahead by `stride` each iteration until it passes n. How many pieces each thread takes depends on n, and neighbouring threads are still 1 apart within an iteration:

```cpp
for (int idx = i; idx < n; idx += stride)
    c[idx] = a[idx] + b[idx];
```

::motion{path="learn-cuda/coarsening-index"}

### Each Thread Computes a Small Tile

In tiled matrix multiplication, the part of P each block is responsible for stays the same, but each thread now computes a small tile of P. Each phase still brings in the same number of values from global memory; what it saves is fetches from shared memory.

At each step k, the thread takes the values for its own rows from column k of `tileM` and the values for its own columns from row k of `tileN` into registers; then every element of its small tile does one multiply-add.

| Each thread computes | Shared-memory values fetched per step | Multiply-adds per step | Values per multiply-add |
| -------------------- | ------------------------------------- | ---------------------- | ----------------------- |
| 1 element            | 2                                     | 1                      | 2                       |
| a 2 × 2 tile         | 4                                     | 4                      | 1                       |
| a 4 × 4 tile         | 8                                     | 16                     | 0.5                     |

::motion{path="learn-cuda/register-tile"}

- The sums of the tile's elements don't depend on each other, so a multiply-add doesn't have to wait for the previous one's result. Hiding that wait no longer relies only on switching warps, so it is easier to hide even at low occupancy.
- The cost is registers: the sums of the tile and the values fetched for the current step all live in the thread's own registers. The more registers per thread, the lower the occupancy.

## Loop Unrolling and Local Arrays

- **Unrolling**: copy the loop body several times, so that the loop variable becomes a series of constants.
- Where an array declared in a kernel lives is up to the compiler. Registers can't be picked by a variable, so the array can go into registers only if every index is a constant at compile time; otherwise it goes to **local memory**. Local memory is in device memory; it is cached, but still much slower than registers. When the index is a loop variable, that only works once the loop is unrolled.
- To check, compile with `-Xptxas -v`: if `stack frame`, `spill stores` or `spill loads` in the output is not 0 bytes, some data has landed in local memory.
- When the trip count is known at compile time, the compiler usually unrolls the loop by itself. `#pragma unroll` asks for unrolling explicitly; `#pragma unroll 1` prevents it:

```cpp
float acc[4] = {};

#pragma unroll       // unrolled: j becomes 0, 1, 2, 3, so every index of acc is a constant
for (int j = 0; j < 4; ++j) acc[j] += /* … */;

#pragma unroll 1     // not unrolled: j is a variable
for (int j = 0; j < 4; ++j) acc[j] += /* … */;
```

:::warning
An array can live in registers only if every index is a constant at compile time. For a very small array the compiler can sometimes work around a variable index, but don't count on it.
:::

## Double Buffering

The Chapter 5 tiled kernel has two `__syncthreads()` per phase:

1. **Read after write** (load, then compute): the values in `tileM` and `tileN` were loaded by other threads, so every thread must finish loading before they can be used.
2. **Write after read** (finish, then reload): the next phase writes its values into the same pair of arrays, so every thread must be done with them before they are overwritten.

**Double buffering**: shared memory holds two pairs of arrays, used in turn. This phase computes from the first pair while the next phase's values are loaded into the second; the phase after that does the opposite, computing from the second pair and loading into the first.

Why it is faster: with one pair, loading and computing in a block can only happen one after the other, and the hundreds of cycles of a global read can only be hidden by other warps. With two pairs, each phase first issues the global reads for the next tile and then computes from the current pair, so the wait is covered by that computation.

- Before the loop, load the first tile into the first pair and `__syncthreads()` once.
- The order within each phase: read the next tile from global memory into registers → compute from the current pair → write the registers into the other pair → one `__syncthreads()` at the end of the phase. Writing `tileN[other][ty][tx] = N[…]` directly would make the thread wait for the value to come back from device memory before moving on, so the computation couldn't cover the wait.
- The read-after-write barrier stays, at the end of the phase: the other pair must be fully loaded before the next phase reads it.
- The write-after-read barrier can go: the pair this phase writes is the one the previous phase read, and the barrier at the end of the previous phase already guarantees the whole block is done with it, so no thread overwrites old values another thread still needs.
- Each phase is left with one barrier; the cost is twice the shared memory, which may lower occupancy.

::motion{path="learn-cuda/double-buffer"}
