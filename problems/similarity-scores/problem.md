Write a GPU program that scores a retrieval with shared memory tiling: A holds the vectors of `m`
queries and B those of `n` candidates, each vector `d` long. A has `m` rows and `d` columns, B has `n`
rows and `d` columns, and both are stored in row-major order. The result S has `m` rows and `n` columns;
the element in row i, column j is the dot product of query i and candidate j, that is, S = A × Bᵀ:

```
S[i][j] = A[i][0] × B[j][0]
        + A[i][1] × B[j][1]
        + …
        + A[i][d - 1] × B[j][d - 1]
```

::motion{path="learn-cuda/similarity-scores"}

All numbers are 32-bit floats. The three sizes are independent of each other, and none has to be a
multiple of `TILE`.

The `solve` function is fixed (see `harness.cu`): each block has `TILE` × `TILE` threads, with `TILE`
taken from the constant defined in your `solution.cu`, and the grid is ⌈`n` / `TILE`⌉ ×
⌈`m` / `TILE`⌉. Each thread computes one element of S. The starter sets `TILE` = 32, so a warp is exactly
one row of the block (`threadIdx.y` the same, `threadIdx.x` from 0 to 31); the coalescing and bank
requirements below are analysed on that basis, so keep it at 32.

## Implementation Requirements

- External libraries are not permitted
- Implement `similarityKernel`, keeping its name and parameters
- Use shared memory tiling: phase by phase, load one tile of A and one of B into shared memory, then use
  the two tiles for one stretch of the dot product
- Load B's tile with coalesced global reads: neighbouring threads of a warp read neighbouring numbers in
  one row of B. This is the corner turning from the chapter notes: the dot products need a tile of Bᵀ,
  but B is stored by rows, so the mapping between threads and values has to change
- Give the shared memory tile of B one extra column to avoid bank conflicts: after corner turning a warp
  writes one column of the tile, and without padding all 32 threads land on the same bank
- Do not write `solve`; the judge supplies it
- The final result must be stored in `S`
- Do not modify the inputs or access memory outside the given arrays

## Example 1:

```
Input:  m = 2, n = 4, d = 3
        A = [[1.0,  2.0, 0.0],
             [0.0, -1.0, 3.0]]
        B = [[ 1.0, 0.0, 1.0],
             [ 2.0, 1.0, 0.0],
             [ 0.0, 1.0, 1.0],
             [-1.0, 2.0, 2.0]]
Output: S = [[1.0,  4.0, 2.0, 3.0],
             [3.0, -1.0, 2.0, 4.0]]
```

## Example 2:

```
Input:  m = 1, n = 3, d = 2
        A = [[0.5, 2.0]]
        B = [[ 2.0,  1.0],
             [-4.0,  0.5],
             [ 1.0, -1.0]]
Output: S = [[3.0, -1.0, -1.5]]
```

## Constraints

- 1 ≤ `m`, `n`, `d`, and `m` × `d`, `n` × `d` and `m` × `n` are each ≤ 10,000
- `A` holds `m` × `d`, `B` holds `n` × `d` and `S` holds `m` × `n` contiguous 32-bit floats, all in GPU
  memory
- -10 ≤ vector elements ≤ 10
- The judge checks only the values of S; whether the loads coalesce or hit bank conflicts is beyond it,
  but both are part of this problem
